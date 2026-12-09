use std::num::NonZero;

use crate::{
    asset::asset_types::animation_asset::MAX_MORPH_TARGETS,
    renderer::{
        pipeline::vertex_streams::{VertexSlotBuffers, VertexStreamsDescriptor},
        resources::bindless_handles::SampledTextureHandle,
    },
};

/// GPU-resident geometry produced by uploading a
/// [`crate::asset::asset_types::static_mesh_asset::StaticMeshAsset`].
///
/// Every attribute slot owns one buffer containing either the mesh's real
/// stream, or a small dummy repeating the attribute's default value (see
/// [`pipeline::vertex_streams`]).
#[derive(Debug)]
pub struct GpuStaticMesh {
    /// Which slots carry real vertex data.
    pub streams: VertexStreamsDescriptor,
    /// Real-or-dummy buffer per attribute slot, in canonical attribute order.
    pub slot_buffers: VertexSlotBuffers,
    pub index_buffer: Option<wgpu::Buffer>,
    pub vertex_draw_count: u32,
}

/// GPU-resident geometry produced by uploading a
/// [`crate::asset::asset_types::deformable_mesh_asset::DeformableMeshAsset`].
///
/// The rest-pose streams are per-attribute and carry storage (UAV) and vertex
/// usages, so the skinning compute shader can read them and the rasterizer can
/// draw them.
///
/// Animated meshes must carry every attribute (the deformation stages read and
/// write each per-attribute stream), so the upload asserts a full descriptor.
#[derive(Debug)]
pub struct GpuSkinnedMesh {
    /// Always the full descriptor. Asserted at upload.
    pub streams: VertexStreamsDescriptor,
    /// Full per-attribute rest-pose streams, in canonical attribute order.
    pub restpose_slot_buffers: VertexSlotBuffers,
    /// Bone indices, one `[u32; 4]` per vertex.
    /// 
    /// Bound at binding 10 of the skinning shader.
    ///
    /// `None` for a morph-only mesh.
    pub skinning_indices_buffer: Option<wgpu::Buffer>,
    /// Bone weights, one `[f32; 4]` per vertex. 
    /// 
    /// Bound at binding 11 of the skinning shader.
    ///
    /// `None` for a morph-only mesh.
    pub skinning_weights_buffer: Option<wgpu::Buffer>,
    pub index_buffer: Option<wgpu::Buffer>,
    /// Number of vertices in the rest pose. Drives the compute dispatch size,
    /// which must not be confused with `vertex_draw_count` (an index count).
    pub vertex_count: u32,
    pub vertex_draw_count: u32,
}

/// Number of morph target channels the GPU layout reserves.
///
/// Alias of [`MAX_MORPH_TARGETS`] under the upload-side name.
pub const MAX_MORPH_CHANNELS: usize = MAX_MORPH_TARGETS;

/// GPU-resident morph targets of one primitive.
///
/// One asset produces one of these, shared by every instance of the mesh. The
/// layout and the deltas are immutable, only the weights vary per draw.
///
/// The layout is data-driven so that adding an attribute never changes the
/// bindings or the immediate encoding. Masks say which attributes a channel
/// carries, offsets say where its block starts in [`Self::deltas`].
#[derive(Debug)]
pub struct GpuMorphTargets {
    /// Buffer for attribute layouts.
    /// 
    /// Internal: See [`MorphLayout`] for exact layout of this buffer.
    pub layout: wgpu::Buffer,
    /// Attribute deltas of every channel, packed back to back.
    ///
    /// Buffer should never be zero sized.
    pub deltas: wgpu::Buffer,
    /// Attributes at least one channel of this target touches.
    ///
    /// Static asset-level information: the union of every channel's mask bits,
    /// shared by every instance. The morphing stage only dispatches (and only
    /// allocates per-instance output buffers for) these classes; everything
    /// else is aliased to the rest pose. Can be [`VertexStreamsDescriptor::EMPTY`]
    /// when no target carries any attribute at all.
    pub touched: VertexStreamsDescriptor,
    /// One-row weight texture holding the mesh's static `mesh.weights`.
    ///
    /// `None` when the base weights are absent or all zero, i.e. when the mesh
    /// has no static deformation.
    pub base_weights: Option<SampledTextureHandle>,
    /// Number of morph targets, i.e. the number of weights a clip provides.
    pub channel_count: u32,
    /// Number of weight channels [`Self::base_weights`] provides.
    ///
    /// `None` when the texture does not exist, otherwise the target count.
    pub base_channels: Option<NonZero<u32>>,
}

