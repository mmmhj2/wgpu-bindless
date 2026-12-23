use crate::renderer::pipeline::{
    key::{PipelineKey, PipelineLayoutKey},
    rasterizer_pipeline::{RasterizerPipeline, RasterizerPipelineDescriptorBuilder},
    recipe::{PipelineRecipe, bindless_shader_module},
    vertex_streams::{VertexAttribute, VertexInputDescriptor},
};

const DEFAULT_SHADER: &str = include_str!("shaders/default_shaders.wgsl");
const COOK_TORRANCE_SHADER: &str = include_str!("shaders/cook_torrance.wgsl");
const SHADOW_DEPTH_SHADER: &str = include_str!("shaders/shadow_depth.wgsl");

fn create_forward_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    vertex_layout: &[wgpu::VertexBufferLayout<'_>],
    label: &'static str,
    shader_body: &'static str,
) -> RasterizerPipeline {
    let shader_module = bindless_shader_module(device, label, shader_body);
    let targets = [
        Some(wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ];

    let descriptor = RasterizerPipelineDescriptorBuilder::new(wgpu::VertexState {
        module: &shader_module,
        entry_point: Some("vs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        buffers: vertex_layout,
    })
    .set_fragment_state(wgpu::FragmentState {
        module: &shader_module,
        entry_point: Some("fs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        targets: &targets,
    })
    .set_depth_stencil_state(wgpu::DepthStencilState {
        format: depth_format,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: Default::default(),
        bias: Default::default(),
    })
    .build();

    RasterizerPipeline::new(device, descriptor, Some(layout))
}

/// The unlit forward program: position, color and UV0.
///
/// The reported input matches `default_shaders.wgsl`, whose `VertexInput`
/// struct only declares locations 0, 1 and 4.
pub(crate) struct DefaultRecipe;

impl PipelineRecipe for DefaultRecipe {
    fn key(&self) -> PipelineKey { PipelineKey::Default }
    fn layout_key(&self) -> PipelineLayoutKey { PipelineLayoutKey::Default }

    fn vertex_input(&self) -> VertexInputDescriptor {
        VertexInputDescriptor::EMPTY
            .with(VertexAttribute::Position, 0)
            .with(VertexAttribute::Color, 1)
            .with(VertexAttribute::Texcoord0, 4)
    }

    fn create(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        vertex_layout: &[wgpu::VertexBufferLayout<'_>],
    ) -> RasterizerPipeline {
        create_forward_pipeline(
            device,
            layout,
            color_format,
            depth_format,
            vertex_layout,
            "default pipeline",
            DEFAULT_SHADER,
        )
    }
}

/// The Cook-Torrance PBR program: every attribute at consecutive locations.
pub(crate) struct CookTorranceRecipe;

impl PipelineRecipe for CookTorranceRecipe {
    fn key(&self) -> PipelineKey { PipelineKey::CookTorrancePbr }
    fn layout_key(&self) -> PipelineLayoutKey { PipelineLayoutKey::Default }

    fn vertex_input(&self) -> VertexInputDescriptor { VertexInputDescriptor::default() }

    fn create(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        vertex_layout: &[wgpu::VertexBufferLayout<'_>],
    ) -> RasterizerPipeline {
        create_forward_pipeline(
            device,
            layout,
            color_format,
            depth_format,
            vertex_layout,
            "cook torrance pipeline",
            COOK_TORRANCE_SHADER,
        )
    }
}

/// The depth-only shadow pass.
pub(crate) struct ShadowRecipe {
    pub shadowmap_format: wgpu::TextureFormat
}

impl Default for ShadowRecipe {
    fn default() -> Self {
        Self { shadowmap_format: crate::renderer::resources::shadow::DEFAULT_SHADOW_DEPTH_FORMAT }
    }
}

impl PipelineRecipe for ShadowRecipe {
    fn key(&self) -> PipelineKey { PipelineKey::Shadow }
    fn layout_key(&self) -> PipelineLayoutKey { PipelineLayoutKey::Shadow }

    fn vertex_input(&self) -> VertexInputDescriptor {
        VertexInputDescriptor::EMPTY.with(VertexAttribute::Position, 0)
    }
    
    /// Create a pipeline from this recipe.
    /// 
    /// Depth format is specified by the recipe struct
    /// [`ShadowRecipe::shadowmap_format`] instead of the argument, and the
    /// argument `_depth_format` is ignored.
    fn create(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        _color_format: wgpu::TextureFormat,
        _depth_format: wgpu::TextureFormat,
        vertex_layout: &[wgpu::VertexBufferLayout<'_>],
    ) -> RasterizerPipeline {
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow depth pipeline"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_DEPTH_SHADER.into()),
        });

        let descriptor = RasterizerPipelineDescriptorBuilder::new(wgpu::VertexState {
            module: &shader_module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: vertex_layout,
        })
        .set_fragment_state(wgpu::FragmentState {
            module: &shader_module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        })
        .set_depth_stencil_state(wgpu::DepthStencilState {
            format: self.shadowmap_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        })
        .build();

        RasterizerPipeline::new(device, descriptor, Some(layout))
    }
}
