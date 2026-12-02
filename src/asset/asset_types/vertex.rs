/// Object-space vertex position.
///
/// This is pure vertex data shared by the asset layer and the renderer; the
/// corresponding GPU vertex-attribute bindings live in the renderer
/// (`pipeline::vertex_streams`).
#[repr(C)]
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VertexBufferPosition {
    pub position: [f32; 3]
}

/// Vertex attributes used for animation.
/// 
/// Note: These vertex attributes are not sent to the rasterizer pipeline.
/// Instead, they should be preprocessed by a skinning compute shader to produce
/// the actual vertex buffer every frame.
///
/// The field order must stay in sync with the `Bones` struct in
/// `shaders/gpu_skinning.wgsl` (indices first, then weights).
#[repr(C)]
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VertexBufferSkinning {
    /// Index of the influencing joints, at most 4 per vertex.
    pub bone_indices: [u32; 4],
    /// Normalized weight of each influencing joint.
    pub bone_weights: [f32; 4]
}
