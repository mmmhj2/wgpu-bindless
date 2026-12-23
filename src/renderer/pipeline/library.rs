use std::collections::HashMap;

use crate::renderer::pipeline::{
    builtin::{CookTorranceRecipe, DefaultRecipe, ShadowRecipe},
    key::{PipelineKey, PipelineLayoutKey, RenderPipelineKey},
    rasterizer_pipeline::RasterizerPipeline,
    recipe::PipelineRecipe,
    vertex_streams::{build_vertex_buffer_layouts, VertexInputDescriptor, VertexStreamsDescriptor},
};

/// Bind-group layouts shared by the scene pipeline layouts.
pub struct SceneBindGroupLayouts<'a> {
    pub bindless: &'a wgpu::BindGroupLayout,
    pub camera: &'a wgpu::BindGroupLayout,
    pub lighting: &'a wgpu::BindGroupLayout,
    pub mesh: &'a wgpu::BindGroupLayout,
    pub shadow_pass: &'a wgpu::BindGroupLayout,
}

pub struct PipelineLibrary {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    layouts: HashMap<PipelineLayoutKey, wgpu::PipelineLayout>,
    recipes: HashMap<PipelineKey, Box<dyn PipelineRecipe>>,
    pipelines: HashMap<RenderPipelineKey, RasterizerPipeline>,
}

impl PipelineLibrary {
    /// Create the library and register the built-in scene programs.
    ///
    /// The two scene programs are pre-created for the full stream descriptor
    /// (what the importer produces for animated meshes), so the common path
    /// does not hit the first-frame pipeline compilation. Other descriptors
    /// compile on demand.
    pub fn build_default(
        device: &wgpu::Device,
        bgls: &SceneBindGroupLayouts<'_>,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let default_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Default scene pipeline layout"),
            bind_group_layouts: &[
                Some(bgls.bindless),
                Some(bgls.camera),
                Some(bgls.lighting),
                Some(bgls.mesh),
            ],
            immediate_size: (std::mem::size_of::<u32>() * 3) as u32,
        });

        let mut layouts = HashMap::new();
        layouts.insert(PipelineLayoutKey::Default, default_layout);

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow pipeline layout"),
            bind_group_layouts: &[Some(bgls.shadow_pass), Some(bgls.mesh)],
            immediate_size: std::mem::size_of::<u32>() as u32,
        });
        layouts.insert(PipelineLayoutKey::Shadow, shadow_layout);

        let mut recipes: HashMap<PipelineKey, Box<dyn PipelineRecipe>> = HashMap::new();
        let default_recipe: Box<dyn PipelineRecipe> = Box::new(DefaultRecipe);
        let pbr_recipe: Box<dyn PipelineRecipe> = Box::new(CookTorranceRecipe);
        recipes.insert(default_recipe.key(), default_recipe);
        recipes.insert(pbr_recipe.key(), pbr_recipe);
        let shadow_recipe: Box<dyn PipelineRecipe> = Box::new(ShadowRecipe::default());
        recipes.insert(shadow_recipe.key(), shadow_recipe);

        let mut library = Self {
            color_format,
            depth_format,
            layouts,
            recipes,
            pipelines: HashMap::new(),
        };

        library.get_or_create(device, PipelineKey::Default, VertexStreamsDescriptor::FULL);
        library.get_or_create(device, PipelineKey::CookTorrancePbr, VertexStreamsDescriptor::FULL);
        library
    }

    pub fn color_format(&self) -> wgpu::TextureFormat { self.color_format }
    pub fn depth_format(&self) -> wgpu::TextureFormat { self.depth_format }

    /// Register an additional pipeline layout, for example the skybox layout.
    pub fn register_layout(&mut self, key: PipelineLayoutKey, layout: wgpu::PipelineLayout) {
        self.layouts.insert(key, layout);
    }

    /// Insert an externally-built pipeline.
    ///
    /// Passes such as the skybox own a custom bind group layout and build their
    /// pipeline during setup. Registering it here keeps pipeline ownership in
    /// one place.
    pub fn insert_pipeline(
        &mut self,
        program: PipelineKey,
        streams: VertexStreamsDescriptor,
        layout: PipelineLayoutKey,
        pipeline: RasterizerPipeline,
    ) {
        if self.pipelines.insert(
            RenderPipelineKey { program, streams, layout },
            pipeline,
        ).is_some() {
            log::warn!("An externally registered pipeline overwrites another pipeline: {:?} {:?} {:?}", program, streams, layout)
        };
    }

    /// Register a recipe that allows lazy creation of a pipeline.
    ///
    /// See [`PipelineRecipe`] for customization points of the recipe.
    pub fn register_recipe(&mut self, recipe: Box<dyn PipelineRecipe>) {
        let key = recipe.key();
        if let Some(_) = self.recipes.insert(key, recipe) {
            log::warn!("A new pipeline recipe overwrites an older one: {:?}", key)
        }
    }

    /// The vertex input descriptor of a registered program.
    ///
    /// Binding plans mirror the pipeline's slot order with this input.
    ///
    /// Panic
    /// ---
    /// If the given program has not been associated with a recipe, the method
    /// panicks.
    pub fn vertex_input(&self, program: PipelineKey) -> VertexInputDescriptor {
        self.recipes
            .get(&program)
            .unwrap_or_else(|| panic!("pipeline program {:?} is not registered", program))
            .vertex_input()
    }

    /// Get a pipeline, creating it on demand from its recipe and the mesh's
    /// vertex streams.
    ///
    /// Panic
    /// ---
    /// If the given program has not been associated with a recipe, the method
    /// panicks.
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        program: PipelineKey,
        streams: VertexStreamsDescriptor,
    ) -> &RasterizerPipeline {
        let recipe = self
            .recipes
            .get(&program)
            .unwrap_or_else(|| panic!("pipeline program {:?} is not registered", program));
        let key = RenderPipelineKey {
            program,
            streams,
            layout: recipe.layout_key(),
        };

        if !self.pipelines.contains_key(&key) {
            let layout = self
                .layouts
                .get(&key.layout)
                .unwrap_or_else(|| panic!("pipeline layout {:?} is not registered", key.layout));
            let vertex = build_vertex_buffer_layouts(&recipe.vertex_input(), &streams);
            let attributes: Vec<wgpu::VertexAttribute> =
                vertex.iter().map(|row| row.as_vertex_attribute()).collect();
            let buffers: Vec<wgpu::VertexBufferLayout<'_>> = vertex
                .iter()
                .enumerate()
                .map(|(slot, row)| row.as_vertex_buffer_layout(&attributes[slot..slot + 1]))
                .collect();
            let pipeline = recipe.create(
                device,
                layout,
                self.color_format,
                self.depth_format,
                &buffers,
            );
            self.pipelines.insert(key, pipeline);
        }

        self.pipelines.get(&key).expect("pipeline was just inserted")
    }

    /// Query an already-created pipeline without triggering compilation.
    pub fn get(
        &self,
        program: PipelineKey,
        streams: VertexStreamsDescriptor,
        layout: PipelineLayoutKey,
    ) -> Option<&RasterizerPipeline> {
        self.pipelines.get(&RenderPipelineKey { program, streams, layout })
    }

    pub fn layout(&self, key: PipelineLayoutKey) -> Option<&wgpu::PipelineLayout> {
        self.layouts.get(&key)
    }
}
