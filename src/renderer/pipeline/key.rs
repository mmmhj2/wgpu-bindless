use crate::renderer::pipeline::vertex_streams::VertexStreamsDescriptor;

/// Pipelines usable in the main pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MainPassPipelineKey {
    Default,
    CookTorrancePbr
}

/// Identifies a render-pipeline program (shader entry points and fixed state).
/// 
/// TODO: mark as pub(crate) visibility and check dependency leakage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineKey {
    Default,
    CookTorrancePbr,
    Skybox,
    Shadow,
}

impl From<MainPassPipelineKey> for PipelineKey {
    fn from(v: MainPassPipelineKey) -> Self {
        match v {
            MainPassPipelineKey::Default => Self::Default,
            MainPassPipelineKey::CookTorrancePbr => Self::CookTorrancePbr,
        }
    }
}

/// Identifies a `wgpu::PipelineLayout` (bind-group layout combination).
/// 
/// TODO: mark for pub(crate) visibility and check dependency leakage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineLayoutKey {
    Default,
    Skybox,
    Shadow,
}

/// Complete cache key for a rasterizer pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RenderPipelineKey {
    pub program: PipelineKey,
    /// Vertex streams of the mesh the pipeline was built for.
    pub streams: VertexStreamsDescriptor,
    pub layout: PipelineLayoutKey,
}
