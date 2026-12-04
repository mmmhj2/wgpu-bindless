use serde::{Deserialize, Serialize};

use crate::asset::asset_types::texture_asset::TextureAsset;

/// One baked track of an animation.
///
/// A baked texture plus the identity of what it drives.
/// 
/// The list stays open-ended because an animation is a set of channels over
/// different targets, so a future track kind (displacement, events) belongs here
/// rather than in a new asset kind.
#[derive(Debug, Serialize, Deserialize)]
pub enum BakedTrack {
    /// Joint matrices driving one skin.
    Joints {
        /// Skin asset this track animates.
        skin: String,
        /// Baked joint matrices.
        ///
        /// `width == joint_count * 4` and `height == frames + 1`. Each joint owns
        /// four consecutive texels holding the four *columns* of its object-space
        /// skinning matrix, so a joint matrix can be rebuilt with four
        /// `textureLoad` calls.
        texture: TextureAsset,
    },
    /// Morph weights driving one deformable mesh.
    MorphWeights {
        /// Deformable mesh asset this track animates.
        mesh: String,
        /// Morph target asset of that mesh.
        target: String,
        /// Baked weights.
        ///
        /// `width == ceil(targets / 4)` and `height == frames + 1`. Weights of up
        /// to four targets share one texel per frame.
        texture: TextureAsset,
    },
}

impl BakedTrack {
    /// The baked texture of this track.
    pub fn texture(&self) -> &TextureAsset {
        match self {
            Self::Joints { texture, .. } | Self::MorphWeights { texture, .. } => texture,
        }
    }
}

/// One baked animation.
#[derive(Debug, Serialize, Deserialize)]
pub struct AnimationAsset {
    /// Import source this clip was baked from, as `scene{scene}/anim{animation}`.
    ///
    /// This is the clip identity: it names the clip in the runtime manager and is
    /// the only identifier shared by every track of the animation.
    pub source: String,
    /// Every track the animation drives.
    ///
    /// At most one [`BakedTrack::Joints`] and any number of
    /// [`BakedTrack::MorphWeights`], one per morphing primitive.
    pub tracks: Vec<BakedTrack>,
    /// Number of unique baked frames, shared by every track.
    ///
    /// Each track texture is one row taller, repeating frame 0 so looping needs
    /// no modulo in the compute shader.
    pub frames: u32,
    /// Playback rate the frames were baked at.
    pub fps: f32,
}

impl AnimationAsset {
    /// The joint track driving `skin`, if this animation carries one.
    pub fn joint_track(&self, skin: &str) -> Option<&BakedTrack> {
        self.tracks.iter().find(|track| match track {
            BakedTrack::Joints { skin: track_skin, .. } => track_skin == skin,
            BakedTrack::MorphWeights { .. } => false,
        })
    }

    /// The weight track driving `mesh`, if this animation carries one.
    pub fn weight_track(&self, mesh: &str) -> Option<&BakedTrack> {
        self.tracks.iter().find(|track| match track {
            BakedTrack::MorphWeights { mesh: track_mesh, .. } => track_mesh == mesh,
            BakedTrack::Joints { .. } => false,
        })
    }
}

/// Upper bound on morph targets per mesh primitive.
///
/// The GPU layout reserves this many mask slots, so raising it changes the
/// layout word count.
pub const MAX_MORPH_TARGETS: usize = 8;

/// Height of every baked track texture for `frames` unique frames.
///
/// The baker appends one extra row repeating frame 0, so the shader can
/// interpolate from the last unique frame back to the start of the next loop
/// without a modulo.
pub const fn baked_texture_height(frames: u32) -> u32 {
    frames + 1
}

/// Width of a baked joint-matrix texture: four texels per joint.
///
/// Each joint owns four consecutive texels holding the four columns of its
/// object-space skinning matrix.
pub const fn joint_texture_width(joint_count: usize) -> u32 {
    (joint_count * 4) as u32
}

/// Width of a baked morph-weight texture: four weights per texel, at least one.
pub const fn weight_texture_width(channel_count: usize) -> u32 {
    let texels = channel_count.div_ceil(4);
    let texels = if texels > 1 { texels } else { 1 };
    texels as u32
}

/// One glTF morph target.
///
/// The index of a target in [`VertexMorphTargetAsset::targets`] is its index in
/// the glTF `weights` array, so every attribute delta stored here shares one
/// weight. Missing attributes are `None` and occupy no GPU space.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct MorphTarget {
    /// Per-vertex position deltas.
    pub position : Option<Vec<[f32; 3]>>,
    /// Per-vertex normal deltas. Renormalized after accumulation.
    pub normal   : Option<Vec<[f32; 3]>>,
    /// Per-vertex tangent deltas.
    /// The handedness (`w`) does not take part in morphing.
    pub tangent  : Option<Vec<[f32; 3]>>,
    /// Per-vertex UV deltas.
    /// Note: Reserved. The importer does not produce them yet.
    pub texcoord0: Option<Vec<[f32; 2]>>,
    /// Per-vertex color deltas.
    /// 
    /// A `VEC3` source yields an alpha delta of zero.
    /// Note: Reserved.  The importer does not produce them yet.
    pub color0   : Option<Vec<[f32; 4]>>,
}

impl MorphTarget {
    /// Number of attribute blocks the CPU-side validation path recognizes.
    ///
    /// This is the field order above, and is only used by
    /// [`Self::attribute_vertex_count`] and the importer's length checks. The
    /// GPU layout does **not** inherit this order.
    /// 
    /// The upload packer lays every mask bit and offset slot out in
    /// [`crate::renderer::pipeline::vertex_streams::VertexAttribute`] canonical
    /// order, which is what the morph dispatch immediates index. Growing this
    /// count is therefore a CPU-side change only.
    pub const CHANNEL_COUNT: usize = 5;

    /// Deltas of one attribute by field index, in [`Self::CHANNEL_COUNT`] order.
    /// 
    /// TODO: since gltF channels have identical size, as the importer already
    /// enforces, there is no need to pass the channel argument. Maybe two
    /// methods (one for counts, one to query whether the channel exists)
    /// are better.
    pub fn attribute_vertex_count(&self, channel: usize) -> Option<usize> {
        match channel {
            0 => self.position.as_ref().map(Vec::len),
            1 => self.normal.as_ref().map(Vec::len),
            2 => self.tangent.as_ref().map(Vec::len),
            3 => self.texcoord0.as_ref().map(Vec::len),
            4 => self.color0.as_ref().map(Vec::len),
            _ => None,
        }
    }
}

/// Asset of containing all morph targets to a single skinned mesh.
///
/// Vertex morph targets should be uploaded to GPU as storage buffers to be
/// used in compute shaders.
#[derive(Debug, Serialize, Deserialize)]
pub struct VertexMorphTargetAsset {
    /// Skinned mesh that the morph target is attached to.
    pub mesh: String,
    /// Morph targets of the mesh, indexed like the glTF `weights` array.
    ///
    /// Up to 8 targets can be specified according to glTF spec.
    pub targets: Vec<MorphTarget>,
    /// `mesh.weights` of the source mesh.
    ///
    /// Acts as the base shape when the playing clip has no weights track, i.e
    /// as the neutral input of the morphing stage. `None` or all-zero means the
    /// mesh has no static deformation.
    pub default_weights: Option<Vec<f32>>,
}

impl VertexMorphTargetAsset {
    /// Number of morph channels this target provides, if it is uploadable.
    ///
    /// `None` when the target count is outside `1..=`[`MAX_MORPH_TARGETS`]. Both
    /// the GPU upload and the rig resolver use this single check.
    pub fn channel_count(&self) -> Option<u32> {
        let count = self.targets.len();
        (1..=MAX_MORPH_TARGETS).contains(&count).then_some(count as u32)
    }

    /// The static base weights, or `None` when absent or all zero.
    pub fn effective_base_weights(&self) -> Option<&[f32]> {
        self.default_weights
            .as_deref()
            .filter(|weights| weights.iter().any(|weight| *weight != 0.0))
    }
}

