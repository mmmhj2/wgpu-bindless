use crate::renderer::{
    pipeline::{
        key::{PipelineKey, PipelineLayoutKey},
        library::PipelineLibrary,
        rasterizer_pipeline::{
            RasterizerPipeline, RasterizerPipelineDescriptor, RasterizerPipelineDescriptorBuilder,
            UseRasterizerPipeline,
        },
        recipe::bindless_resources_shader_module,
        vertex_streams::VertexStreamsDescriptor,
    },
    resources::{
        bindless_handles::{SampledTextureHandle, SampledTextureType, SamplerHandle},
        sampler::SamplerDescription,
    },
};

/// Immediate data consumed by the skybox shader.
///
/// Both indices refer to the global bindless table: the texture index selects a
/// slot in the cube-texture array, the sampler index a slot in the sampler
/// array. The layout mirrors `SkyboxImmediates` in `skybox_shaders.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyboxImmediates {
    texture_index: u32,
    sampler_index: u32,
}

pub struct SkyboxManager {
    /// Bindless handle of the cube map, set by [`Self::set_texture`].
    skybox_texture: Option<SampledTextureHandle>,
    /// Bindless sampler used to sample the cube map.
    skybox_sampler: SamplerHandle,
}

impl SkyboxManager {
    /// Sampler state the skybox samples its cube map with.
    pub const SAMPLER: SamplerDescription = SamplerDescription {
        address_mode: [wgpu::AddressMode::Repeat, wgpu::AddressMode::Repeat, wgpu::AddressMode::Repeat ],
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None
    };

    /// Create the skybox manager.
    ///
    /// Pipeline and its layout will be registered to [`PipelineLibrary`], and
    /// old resources sharing their keys will be replaced.
    ///
    /// `skybox_sampler` must be a handle from the bindless sampler table,
    /// typically obtained via `UploadContext::upload_sampler(SkyboxManager::SAMPLER)`.
    ///
    /// The skybox pipeline uses the global bindless table at group 0 and the
    /// camera uniform at group 1; groups 2 and 3 are unused.
    pub fn new(
        device: &wgpu::Device,
        bindless_bind_group_layout: &wgpu::BindGroupLayout,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        color_attachment_format: wgpu::TextureFormat,
        depth_attachment_format: wgpu::TextureFormat,
        pipelines: &mut PipelineLibrary,
        skybox_sampler: SamplerHandle,
    ) -> Self {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Skybox Pipeline Layout"),
            bind_group_layouts: &[
                Some(bindless_bind_group_layout),
                Some(camera_bind_group_layout),
                None,
                None,
            ],
            immediate_size: std::mem::size_of::<SkyboxImmediates>() as u32,
        });

        let shader_module = bindless_resources_shader_module(
            device,
            "Skybox shader",
            include_str!("../pipeline/shaders/skybox_shaders.wgsl"),
        );
        let targets = [Some(wgpu::ColorTargetState {
            format: color_attachment_format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL
        })];
        let rpd: RasterizerPipelineDescriptor = RasterizerPipelineDescriptorBuilder::new(wgpu::VertexState{
            module: &shader_module,
            entry_point: None,
            compilation_options: Default::default(),
            buffers: &[],
        }).set_fragment_state(wgpu::FragmentState{
            module: &shader_module,
            entry_point: None,
            compilation_options: Default::default(),
            targets: &targets,
        }).set_depth_stencil_state(wgpu::DepthStencilState{
            format: depth_attachment_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }).build();
        let pipeline = RasterizerPipeline::new(device, rpd, Some(&pipeline_layout));
        pipelines.register_layout(PipelineLayoutKey::Skybox, pipeline_layout);
        pipelines.insert_pipeline(
            PipelineKey::Skybox,
            // The skybox draws no vertex buffers at all, so its pipeline lives
            // under the empty stream descriptor.
            VertexStreamsDescriptor::EMPTY,
            PipelineLayoutKey::Skybox,
            pipeline,
        );

        Self {
            skybox_texture: None,
            skybox_sampler,
        }
    }

    /// Set the cube map sampled by the skybox.
    ///
    /// The handle must refer to the bindless cube-texture table. The texture
    /// itself is owned by the bindless table (through its `TextureView`), so the
    /// caller does not need to keep a separate `wgpu::Texture`.
    pub fn set_texture(&mut self, texture: SampledTextureHandle) {
        assert_eq!(
            texture.view_type(),
            SampledTextureType::Cube,
            "the skybox needs a bindless cube texture"
        );
        self.skybox_texture = Some(texture);
    }

    /// Draw skybox on the given render pass.
    ///
    /// The render pass has to be started with the same color and depth format
    /// specified by the constructor. Bind group 0 (bindless) and group 1
    /// (camera) must already be bound, e.g. via
    /// [`crate::renderer::scene::context::SceneContext::bind_globals`].
    pub fn draw_skybox(
        &self,
        pipelines: &PipelineLibrary,
        rp: &mut wgpu::RenderPass,
    ) {
        let pipeline = pipelines
            .get(PipelineKey::Skybox, VertexStreamsDescriptor::EMPTY, PipelineLayoutKey::Skybox)
            .expect("skybox pipeline should be registered");

        let texture = self
            .skybox_texture
            .expect("set skybox texture before drawing.");
        let immediates = SkyboxImmediates {
            texture_index: texture.index() as u32,
            sampler_index: self.skybox_sampler.index() as u32,
        };

        rp.set_rasterizer_pipeline(pipeline);
        rp.set_immediates(0, bytemuck::bytes_of(&immediates));
        rp.draw(0..36, 0..1);
    }
}
