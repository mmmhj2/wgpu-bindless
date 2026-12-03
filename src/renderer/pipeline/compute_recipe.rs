
use crate::renderer::{
    drawable::skinned_mesh::UnifiedMorphShaderImmediate,
    pipeline::recipe::bindless_resources_shader_module
};

/// One storage-buffer entry of a deformation dispatch bind group layout.
const fn storage_binding(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) trait ComputeRecipe {
    const LABEL: &'static str;
    const SHADER_STRING: &'static str;
    const ENTRY_POINT: &'static str;
    const IMMEDIATE_SIZE: u32;

    fn build_shader_module(device: &wgpu::Device) -> wgpu::ShaderModule {
        bindless_resources_shader_module(device, Self::LABEL, Self::SHADER_STRING)
    }

    fn build_pipeline_and_layout(
        &self,
        device: &wgpu::Device,
        bindless_layout: &wgpu::BindGroupLayout
    ) -> (wgpu::PipelineLayout, wgpu::ComputePipeline) {
        let mut bgl = vec![Some(bindless_layout)];
        bgl.extend_from_slice(&self.get_extra_bind_groups());
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(Self::LABEL),
            bind_group_layouts: &bgl,
            immediate_size: Self::IMMEDIATE_SIZE
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(Self::LABEL),
            layout: Some(&layout),
            module: &Self::build_shader_module(device),
            entry_point: Some(Self::ENTRY_POINT),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None
        });

        (layout, pipeline)
    }

    /// Get extra bind groups other than the bindless bind group
    /// 
    /// The bindless bind group always occupies the zeroth set. These optional
    /// bind groups are appended to the bindless group.
    fn get_extra_bind_groups<'a>(&'a self) -> Vec<Option<&'a wgpu::BindGroupLayout>>;
}

pub(super) struct GpuSkinningComputeRecipe {
    bgl: wgpu::BindGroupLayout
}

impl GpuSkinningComputeRecipe {
    /// Predetermined bind group layouts for skinning compute shader.
    ///
    /// Note: Texture with baked animation can use bindless slots (if 2D only, recommended)
    /// or go here (if is 2D array or 3D).
    const BGL_SKINNING: [wgpu::BindGroupLayoutEntry; 12] = [
        // Vertex streams in: position, color, normal, tangent, uv0.
        storage_binding(0, true),
        storage_binding(1, true),
        storage_binding(2, true),
        storage_binding(3, true),
        storage_binding(4, true),
        // Vertex streams out: position, color, normal, tangent, uv0.
        storage_binding(5, false),
        storage_binding(6, false),
        storage_binding(7, false),
        storage_binding(8, false),
        storage_binding(9, false),
        // Bone indices and weights (skinning only).
        storage_binding(10, true),
        storage_binding(11, true),
    ];

    pub fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor { 
                label: None,
                entries: &Self::BGL_SKINNING
            }
        );

        Self { bgl }
    }

    /// Layout of the per-dispatch bind group (pipeline layout group 1).
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout { &self.bgl }
}

impl ComputeRecipe for GpuSkinningComputeRecipe {
    const LABEL: &'static str = "GPU Skinning";
    const SHADER_STRING: &'static str = include_str!("shaders/gpu_skinning.wgsl");
    const ENTRY_POINT: &'static str = "cs_main";
    const IMMEDIATE_SIZE: u32 = (std::mem::size_of::<u32>() * 2) as u32;

    fn get_extra_bind_groups(&self) -> Vec<Option<&wgpu::BindGroupLayout>> {
        vec![Some(&self.bgl)]
    }
}

pub(super) struct GpuVertexMorphingRecipe {
    /// Group 1: the class-agnostic input and output vertex streams.
    ///
    /// Unlike the skinning shader, which binds ten typed streams, the unified
    /// morphing shader interprets whichever class the immediates describe.
    dispatch_bgl: wgpu::BindGroupLayout,
    /// Group 2: the morph layout table and the packed delta buffer.
    morph_bgl: wgpu::BindGroupLayout,
}

impl GpuVertexMorphingRecipe {
    /// Group 1 of the morphing pipeline: one input and one output stream.
    const BGL_MORPH_DISPATCH: [wgpu::BindGroupLayoutEntry; 2] = [
        // The attribute class this dispatch deforms.
        storage_binding(0, true),
        // The deformed attribute class.
        storage_binding(1, false),
    ];

    /// Predetermined bind group layouts for the morphing compute shader.
    const BGL_MORPHING: [wgpu::BindGroupLayoutEntry; 2] = [
        // Data-driven layout table: channel count, masks and offsets.
        storage_binding(0, true),
        // Packed attribute deltas for every channel.
        storage_binding(1, true),
    ];

    pub fn new(device: &wgpu::Device) -> Self {
        let dispatch_bgl = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GPU vertex morphing dispatch bind group"),
                entries: &Self::BGL_MORPH_DISPATCH,
            }
        );
        let morph_bgl = device.create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("GPU Vertex morphing bind group"),
                entries: &Self::BGL_MORPHING,
            }
        );

        Self { dispatch_bgl, morph_bgl }
    }

    /// Group 1 layout: the per-dispatch input and output streams.
    pub fn dispatch_bind_group_layout(&self) -> &wgpu::BindGroupLayout { &self.dispatch_bgl }

    /// Group 2 layout, owned by the morphing pipeline.
    pub fn morph_bind_group_layout(&self) -> &wgpu::BindGroupLayout { &self.morph_bgl }
}

impl ComputeRecipe for GpuVertexMorphingRecipe {
    const LABEL: &'static str = "GPU Vertex morphing";
    const SHADER_STRING: &'static str = include_str!("shaders/gpu_vertex_morph_unified.wgsl");
    const ENTRY_POINT: &'static str = "cs_main";

    const IMMEDIATE_SIZE: u32 = (std::mem::size_of::<UnifiedMorphShaderImmediate>()) as u32;

    fn get_extra_bind_groups<'a>(&'a self) -> Vec<Option<&'a wgpu::BindGroupLayout>> {
        vec![Some(&self.dispatch_bgl), Some(&self.morph_bgl)]
    }
}
