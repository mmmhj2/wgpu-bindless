//! Dynamic vertex stream format support
//! ---
//!
//! This module provides support for determining vertex formats
//! ([`wgpu::VertexBufferLayout`]) at runtime from mesh data. It replaces the
//! `VertexLayoutKey` registry, and is the only place that owns the vertex stream
//! encoding.
//! 
//! Goals
//! ---
//! 
//!  - Remove the `VertexLayoutKey` indirection from pipeline selection. A
//!    pipeline is cached by (program, vertex streams descriptor), so a mesh's own
//!    data decides which pipeline it needs.
//!  - Keep drawing flexible. A descriptor determines what a mesh has, and the
//!    renderer must eventually accept meshes that do not have every attribute.
//!    It cannot be supported by current infrastructure, but the data model
//!    is shaped so it will not have to change when it lands.
//! 
//! Saving GPU memory is currently not under active consideration.
//! 
//! Data model
//! ---
//! 
//! A mesh (or an instance thereof) has a vertex streams descriptor, dictating
//! what vertex attributes it has. A pipeline (or a recipe thereof) has a vertex
//! input descriptor, indicating what attributes it consumes.
//! 
//! Both descriptors are currently bit sets. Bit orders are an implementation
//! detail of this module and cannot be accessed or assumed by external users.
//! 
//! Descriptors should be hashable because they are used to look up which
//! pipeline object can be used for drawing. They can further be used to bucket
//! draw calls to minimize pipeline switches.
//! 
//! Currently every mesh is packed into two buffers: the position stream, and one
//! interleaved attribute stream carrying color, normal, tangent and UV0. The
//! target is one buffer per attribute, which is what makes trimming and default
//! streams expressible at all.
//! 
//! Interaction with draw lists
//! ---
//! 
//! Currently draw lists bind vertex buffers using their order only. This needs
//! to be rewritten to accomodate dynamic vertex binding. It is planned to use
//! an explicit binding plan (one `VertexSlotBinding` per slot), which is also
//! what makes dropping individual slots possible.
//! 
//! When [`PipelineKey`] are selected and draw calls are issued, the stream
//! descriptors of meshes are hashed and looked up in the pipeline library. The
//! stream descriptor and the vertex input descriptor of the program are
//! compared, and actual pipeline objects are created on demand from the
//! registered recipe and the constructed layout. A pipeline is cached under
//! (`PipelineKey`, stream descriptor, pipeline layout key).
//! 
//! This defers pipeline creation, and may cause the infamous shader compilation
//! stutter. But that's a problem for another day.
//! 
//! Mismatches
//! ---
//! 
//!  - The mesh provides attributes the program does not consume. Under the
//!    two-buffer packing they cannot be dropped individually (losing one
//!    attribute would mean losing the whole interleaved stream), so nothing is
//!    ignored: the layout contains every stream the descriptor has, and the data
//!    is simply unused. After the migration, unconsumed streams are not bound at
//!    all.
//!  - The program requires attributes the mesh does not have. Today this cannot
//!    happen: the importer fills every attribute with its default, and animated
//!    meshes must carry the full set. When sparse descriptors are admitted,
//!    small dummy vertex buffers with a `stride` of zero will fill the vacated
//!    slots, mimicking OpenGL `glVertexAttrib()`.
//! 
//! As a very special case, animated meshes must carry every attribute. Creating
//! a deformation bind group asserts a full descriptor.
//!
//! Plan for implementation
//! ---
//! 
//! 1. (Landed.) Flesh out this module. Finalize design for VS and VI
//!    descriptors, and implement their methods.
//! 2. Replace old vertex layout. Rewrite mesh asset and pipeline library.
//!    Migrate to one buffer per attribute design, and add dummy buffer for
//!    missing attributes.
//! 3. Rewrite draw list interface. Add `ensure_pipelines` method to create
//!    pipeline objects according to vertex streams. Supersede old index-based
//!    binding with stream-based binding.
//! 
//! After stablization, consider:
//! - Reintroducing partially interleaved streams. Refer to Unity
//!   `VertexAttributeDescriptor`.
//! - Add more variety for vertex formats, such as 16-bit floats.
//! - How to integrate these changes with the animation system.

/// One vertex attribute recognized by the vertex stream encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VertexAttribute {
    /// Object-space vertex position.
    Position,
    /// Vertex color in RGBA.
    ///
    /// Defaulted vertex color is white.
    Color,
    /// Object-space vertex normal.
    ///
    /// Defaulted vertex normal is the zero vector.
    Normal,
    /// Object-space vertex tangent, with the `w` component carrying handedness.
    ///
    /// Defaulted vertex tangent is the zero vector with handedness `1.0`.
    Tangent,
    /// Texture coordinate channel 0.
    ///
    /// Defaulted UV0 is the zero vector.
    Texcoord0,
}

impl VertexAttribute {
    /// Every attribute, in the current default slot order.
    pub const ALL: [Self; Self::ATTRIBUTE_COUNT] = [
        Self::Position,
        Self::Color,
        Self::Normal,
        Self::Tangent,
        Self::Texcoord0,
    ];

    /// Number of attributes the encoding knows about.
    pub const ATTRIBUTE_COUNT: usize = 5;

    /// Bit of this attribute inside a descriptor.
    const fn bit(self) -> u8 { 1 << (self as u8) }

    /// Shader location this attribute is bound at.
    /// 
    /// TODO: make this dynamically set for each shader in
    /// [`VertexInputDescriptor`] and de-hardcode.
    pub const fn shader_location(self) -> u32 {
        match self {
            Self::Position => 0,
            Self::Color => 1,
            Self::Normal => 2,
            Self::Tangent => 3,
            Self::Texcoord0 => 4,
        }
    }

    /// Vertex format of this attribute's stream.
    /// 
    /// TODO: De-hardcode this and offer more flexible formats.
    pub const fn format(self) -> wgpu::VertexFormat {
        match self {
            Self::Position | Self::Normal => wgpu::VertexFormat::Float32x3,
            Self::Color | Self::Tangent => wgpu::VertexFormat::Float32x4,
            Self::Texcoord0 => wgpu::VertexFormat::Float32x2,
        }
    }

    /// Size of one attribute value in bytes.
    pub const fn size(self) -> u64 { self.format().size() }

    /// Default value for meshes that do not carry this attribute.
    ///
    /// Zero-stride dummy slots (see [`build_vertex_buffer_layouts`]) repeat this
    /// value for every vertex, mimicking OpenGL `glVertexAttrib()`.
    pub const fn default_value(self) -> [f32; 4] {
        match self {
            Self::Position => [0.0, 0.0, 0.0, 0.0],
            Self::Color => [1.0, 1.0, 1.0, 1.0],
            Self::Normal => [0.0, 0.0, 0.0, 0.0],
            Self::Tangent => [0.0, 0.0, 0.0, 1.0],
            Self::Texcoord0 => [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Every attribute bit set, the `FULL` descriptor masks.
const ALL_BITS: u8 = ((1 << VertexAttribute::ATTRIBUTE_COUNT) - 1) as u8;

/// One `wgpu::VertexAttribute` per slot.
const SLOT_ATTRIBUTES: [[wgpu::VertexAttribute; 1]; VertexAttribute::ATTRIBUTE_COUNT] = [
    [slot_attribute(VertexAttribute::Position)],
    [slot_attribute(VertexAttribute::Color)],
    [slot_attribute(VertexAttribute::Normal)],
    [slot_attribute(VertexAttribute::Tangent)],
    [slot_attribute(VertexAttribute::Texcoord0)],
];

/// The single attribute descriptor of one slot.
const fn slot_attribute(attribute: VertexAttribute) -> wgpu::VertexAttribute {
    wgpu::VertexAttribute {
        format: attribute.format(),
        offset: 0,
        shader_location: attribute.shader_location(),
    }
}

/// What vertex attributes a mesh (or an instance of one) carries.
/// 
/// TODO: figure out how to properly implement a bitset in Rust and avoid
/// re-inventing the wheel.
/// 
/// TODO: add more flexible formats and interleaving support (which bitsets
/// may not be sufficient).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct VertexStreamsDescriptor {
    bits: u8,
}

impl VertexStreamsDescriptor {
    /// No attribute at all.
    ///
    /// Used as the pipeline-cache key of passes that own no vertex buffers,
    /// such as the skybox.
    pub const EMPTY: Self = Self { bits: 0 };

    /// Only the position stream.
    pub const POSITION_ONLY: Self = Self {
        bits: VertexAttribute::Position.bit(),
    };

    /// Every attribute. What the importer produces for animated meshes, which
    /// must carry the full set as a workaround for current animation procedure.
    pub const FULL: Self = Self { bits: ALL_BITS };

    /// Streams that carry exactly `attributes`.
    pub fn from_attributes(attributes: impl IntoIterator<Item = VertexAttribute>) -> Self {
        attributes.into_iter().fold(Self::EMPTY, |streams, attribute| {
            streams.with(attribute)
        })
    }

    /// Streams with `attribute` added.
    #[must_use]
    pub fn with(mut self, attribute: VertexAttribute) -> Self {
        self.bits |= attribute.bit();
        self
    }

    /// Streams with `attribute` removed.
    #[must_use]
    pub fn without(mut self, attribute: VertexAttribute) -> Self {
        self.bits &= !attribute.bit();
        self
    }

    /// Whether the mesh carries `attribute`.
    pub fn contains(self, attribute: VertexAttribute) -> bool {
        self.bits & attribute.bit() != 0
    }

    /// Carried attributes, in the canonical slot order.
    pub fn iter(self) -> impl Iterator<Item = VertexAttribute> {
        VertexAttribute::ALL
            .iter()
            .copied()
            .filter(move |&attribute| self.contains(attribute))
    }

    /// Number of carried attributes.
    pub fn count(self) -> usize { self.bits.count_ones() as usize }

    /// Whether no attribute is carried at all.
    pub fn is_empty(self) -> bool { self.bits == 0 }

    /// Whether every attribute is carried.
    pub fn is_full(self) -> bool { self == Self::FULL }

    /// Whether the mesh carries every attribute `input` consumes.
    ///
    /// A non-matching pair is still drawable. The predicate is therefore
    /// advisory only, and tests, logs and capability checks use it.
    pub fn matches(self, input: &VertexInputDescriptor) -> bool {
        input.iter().all(|attribute| self.contains(attribute))
    }
}

/// What vertex attributes a pipeline (or a recipe thereof) consumes.
/// 
/// TODO: add dynamic shader location selection
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct VertexInputDescriptor {
    bits: u8,
}

impl VertexInputDescriptor {
    /// The program consumes no vertex attribute.
    pub const EMPTY: Self = Self { bits: 0 };

    /// The program consumes every attribute.
    pub const FULL: Self = Self { bits: ALL_BITS };

    /// Input that consumes exactly `attributes`.
    pub fn from_attributes(attributes: impl IntoIterator<Item = VertexAttribute>) -> Self {
        attributes.into_iter().fold(Self::EMPTY, |input, attribute| {
            Self {
                bits: input.bits | attribute.bit(),
            }
        })
    }

    /// Whether the program consumes `attribute`.
    pub fn needs(self, attribute: VertexAttribute) -> bool {
        self.bits & attribute.bit() != 0
    }

    /// Consumed attributes, in the canonical slot order.
    pub fn iter(self) -> impl Iterator<Item = VertexAttribute> {
        VertexAttribute::ALL
            .iter()
            .copied()
            .filter(move |&attribute| self.needs(attribute))
    }

    /// Number of consumed attributes.
    pub fn count(self) -> usize { self.bits.count_ones() as usize }

    /// Whether the program consumes no attribute at all.
    pub fn is_empty(self) -> bool { self.bits == 0 }
}

/// Build the vertex state of a pipeline from a program's input and a mesh's
/// streams: one buffer layout per consumed attribute, in the canonical slot
/// order.
///
///  - Attributes both sides have become regular slots.
///  - Attributes the program consumes but the mesh lacks become **dummy
///    slots**. The dummy buffer itself will be created by the mesh upload, one
///    tiny buffer per missing attribute.
///  - Attributes the mesh has but the program does not consume are not declared
///    at all, and after the migration they are not bound either. This is what
///    one-buffer-per-attribute buys over the current interleaved packing.
pub fn build_vertex_buffer_layouts(
    input: &VertexInputDescriptor,
    streams: &VertexStreamsDescriptor,
) -> Vec<wgpu::VertexBufferLayout<'static>> {
    input
        .iter()
        .map(|attribute| {
            let array_stride = if streams.contains(attribute) {
                attribute.size()
            } else {
                0
            };
            wgpu::VertexBufferLayout {
                array_stride,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SLOT_ATTRIBUTES[attribute as usize],
            }
        })
        .collect()
}
