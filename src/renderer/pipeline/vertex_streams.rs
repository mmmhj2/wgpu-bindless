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
//! 1. Flesh out this module. Finalize design for VS and VI descriptors, and
//!    implement their methods.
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

/// Stub struct for VS descriptor
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VertexStreamsDescriptor {
    /// Whether position data are included. Currently assumed to be true.
    pub has_position: bool,
    /// Whether vertex colors are included.
    /// Defaulted vertex color is white (1.0, 1.0, 1.0, 1.0).
    pub has_color: bool,
    /// Whether vertex normals are included.
    /// Defaulted vertex normal points is zero vector.
    pub has_normal: bool,
    /// Whether vertex tangents are included.
    /// Defaulted vertex tangent is (0.0, 0.0, 0.0, 1.0).
    pub has_tangent: bool,
    /// Wheter UV0 is included.
    /// Default UV0 is zero vector.
    pub has_texcoord0: bool
}

/// Stub struct for VI descriptor
#[derive(Debug, Clone)]
pub struct VertexInputDescriptor {
    pub needs_position: bool,
    pub needs_color: bool,
    pub needs_normal: bool,
    pub needs_tangent: bool,
    pub needs_texcoord0: bool
}
