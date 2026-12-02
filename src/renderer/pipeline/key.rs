use crate::renderer::pipeline::vertex_streams::VertexStreamsDescriptor;

/// Identifies a render-pipeline program (shader entry points and fixed state).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineKey {
    Default,
    CookTorrancePbr,
    Skybox,
}

/// Identifies a `wgpu::PipelineLayout` (bind-group layout combination).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineLayoutKey {
    Default,
    Skybox,
}

/// Complete cache key for a rasterizer pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RenderPipelineKey {
    pub program: PipelineKey,
    /// Vertex streams of the mesh the pipeline was built for.
    pub streams: VertexStreamsDescriptor,
    pub layout: PipelineLayoutKey,
}
