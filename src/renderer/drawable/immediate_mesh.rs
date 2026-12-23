use std::collections::HashMap;

use crate::{
    renderer::{
        drawable::{
            drawable_mesh_traits::{DrawableMesh, ImmediateDrawableMesh, Mesh, ensure_binding_plan},
        },
        pipeline::{
            key::PipelineKey,
            library::PipelineLibrary,
            pbr_material::PBRMaterial,
            vertex_streams::{
                VertexSlotBuffers, VertexAttribute, VertexBindingPlan, VertexStreamsDescriptor,
            },
        },
        resources::{
            bindless::BindlessResources,
            mesh_layout::ModelMatrixBindingSource,
        },
        upload::buffer::upload_buffer,
    }
};

use crate::asset::importer::vertex_reconditioner::{TangentRecalculator, VertexReconditionable};

/// Immediate-mode mesh builder.
pub struct ImmediateMeshBuilder {
    position    : Vec<[f32; 3]>,
    // Always parallel to `position`; whether a column is part of the mesh is
    // decided by the `used_*` flags below.
    color       : Vec<[f32; 4]>,
    normal      : Vec<[f32; 3]>,
    tangent     : Vec<[f32; 4]>,
    uv0         : Vec<[f32; 2]>,
    used_color  : bool,
    used_normal : bool,
    used_tangent: bool,
    used_uv0    : bool,
    // Current per-vertex state pushed into each column by `vertex*`.
    state_color  : [f32; 4],
    state_normal : [f32; 3],
    state_tangent: [f32; 4],
    state_uv0    : [f32; 2],
    material    : PBRMaterial
}

pub struct ImmediateMesh {
    vertex_count  : u32,
    streams       : VertexStreamsDescriptor,
    slot_buffers  : VertexSlotBuffers,
    material      : PBRMaterial,
    bind_group    : wgpu::BindGroup,
    /// Draw state per program, materialized by `ensure_pipelines`.
    binding_plans : HashMap<PipelineKey, VertexBindingPlan>,
}

impl ImmediateMesh {
    fn new(
        vertex_count: u32,
        streams: VertexStreamsDescriptor,
        slot_buffers: VertexSlotBuffers,
        material: PBRMaterial,
        bind_group: wgpu::BindGroup,
    ) -> Self {
        Self {
            vertex_count,
            streams,
            slot_buffers,
            material,
            bind_group,
            binding_plans: HashMap::new(),
        }
    }
}

impl ImmediateMeshBuilder {
    pub fn new(device: &wgpu::Device, mgr: &mut BindlessResources, material: Option<PBRMaterial>) -> Self {
        let material = if let Some(m) = material {
            m
        } else {
            PBRMaterial::create_from_views(
                device,
                mgr,
                None,
                None,
                None
            ).expect("Failed to create material for immediate mesh")
        };
        Self::new_with_material(material)
    }

    /// Create a builder from a material that was prepared elsewhere.
    ///
    /// Unlike [`Self::new`] this does not need mutable access to the bindless
    /// tables, which lets setup code build a mesh while only holding shared
    /// references to the renderer resources.
    pub fn new_with_material(material: PBRMaterial) -> Self {
        Self {
            position: Vec::new(),
            color: Vec::new(),
            normal: Vec::new(),
            tangent: Vec::new(),
            uv0: Vec::new(),
            used_color: false,
            used_normal: false,
            used_tangent: false,
            used_uv0: false,
            state_color: [0.0; 4],
            state_normal: [0.0; 3],
            state_tangent: [0.0, 0.0, 0.0, 1.0],
            state_uv0: [0.0; 2],
            material
        }
    }

    pub fn color3f(&mut self, c: [f32; 3]) {
        self.color4f([c[0], c[1], c[2], 1.0]);
    }

    pub fn color4f(&mut self, c: [f32; 4]) {
        self.used_color = true;
        self.state_color = c;
    }

    pub fn tangent3f(&mut self, t: [f32; 3]) {
        self.tangent4f([t[0], t[1], t[2], 1.0]);
    }

    pub fn tangent4f(&mut self, t: [f32; 4]) {
        self.used_tangent = true;
        self.state_tangent = t;
    }

    pub fn normal3f(&mut self, n: [f32; 3]) {
        self.used_normal = true;
        self.state_normal = n;
    }

    pub fn texcoord2f(&mut self, t: [f32; 2]) {
        self.used_uv0 = true;
        self.state_uv0 = t;
    }

    pub fn vertex2f(&mut self, v: [f32; 2]) {
        self.vertex3f([v[0], v[1], 0.0])
    }

    pub fn vertex3f(&mut self, v: [f32; 3]) {
        self.position.push(v);
        self.color.push(self.state_color);
        self.normal.push(self.state_normal);
        self.tangent.push(self.state_tangent);
        self.uv0.push(self.state_uv0);
    }

    /// Streams derived from which setters were used at least once.
    fn streams(&self) -> VertexStreamsDescriptor {
        let mut streams = VertexStreamsDescriptor::from_attributes([VertexAttribute::Position]);
        if self.used_color { streams = streams.with(VertexAttribute::Color); }
        if self.used_normal { streams = streams.with(VertexAttribute::Normal); }
        if self.used_tangent { streams = streams.with(VertexAttribute::Tangent); }
        if self.used_uv0 { streams = streams.with(VertexAttribute::Texcoord0); }
        streams
    }

    /// Commit
    pub fn commit(self, device: &wgpu::Device, queue: &wgpu::Queue, bindings: &dyn ModelMatrixBindingSource) -> ImmediateMesh {
        let streams = self.streams();

        let slot_buffers: VertexSlotBuffers = std::array::from_fn(|slot| {
            let attribute = VertexAttribute::ALL[slot];
            let used = match attribute {
                VertexAttribute::Position => true,
                VertexAttribute::Color => self.used_color,
                VertexAttribute::Normal => self.used_normal,
                VertexAttribute::Tangent => self.used_tangent,
                VertexAttribute::Texcoord0 => self.used_uv0,
            };
            if used {
                let column: &[f32] = match attribute {
                    VertexAttribute::Position => bytemuck::cast_slice(&self.position),
                    VertexAttribute::Color => bytemuck::cast_slice(&self.color),
                    VertexAttribute::Normal => bytemuck::cast_slice(&self.normal),
                    VertexAttribute::Tangent => bytemuck::cast_slice(&self.tangent),
                    VertexAttribute::Texcoord0 => bytemuck::cast_slice(&self.uv0),
                };
                upload_buffer(
                    device,
                    queue,
                    &format!("immediate mesh {attribute:?}"),
                    wgpu::BufferUsages::VERTEX,
                    column,
                )
                .expect("failed to upload the immediate mesh vertex buffer")
            } else {
                let default_value = [attribute.default_value()];
                upload_buffer(
                    device,
                    queue,
                    &format!("immediate mesh {attribute:?} default"),
                    wgpu::BufferUsages::VERTEX,
                    default_value.as_slice(),
                )
                .expect("failed to upload the immediate mesh dummy buffer")
            }
        });

        let bg = self.build_immediate_model_matrix(device, queue, bindings);

        ImmediateMesh::new(self.position.len() as u32, streams, slot_buffers, self.material, bg)
    }
}

impl Mesh for ImmediateMesh {
    fn vertex_streams(&self) -> VertexStreamsDescriptor { self.streams }
    fn slot_buffers(&self) -> &[wgpu::Buffer] { &self.slot_buffers }
    fn get_index_buffer(&self) -> Option<&wgpu::Buffer> { None }
    fn get_vertex_draw_count(&self) -> u32 { self.vertex_count }
}

impl DrawableMesh for ImmediateMesh {
    fn get_model_matrix_bind_group(&self) -> &wgpu::BindGroup { &self.bind_group }
    fn get_material(&self) -> &PBRMaterial { &self.material }
    fn get_instance_range(&self) -> std::ops::Range<u32> { 0..1 }

    fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        library: &mut PipelineLibrary,
        program: PipelineKey,
    ) {
        if !self.binding_plans.contains_key(&program) {
            let plan = ensure_binding_plan(self, device, library, program);
            self.binding_plans.insert(program, plan);
        }
    }

    fn binding_plan(&self, program: PipelineKey) -> &VertexBindingPlan {
        self.binding_plans.get(&program).unwrap_or_else(|| {
            panic!(
                "binding plan for program {program:?} is not initialized: \
                 call `ensure_pipelines` before drawing"
            )
        })
    }
}

impl ImmediateDrawableMesh for ImmediateMeshBuilder {
    fn get_model_matrix(&self) -> &[[f32; 4]; 4] {
        // Wanted to use nalgebra::Matrix4::identity() but it is not const.
        &[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    }
}

impl VertexReconditionable for ImmediateMeshBuilder {
    fn get_position_buffer(&self) -> &Vec<[f32; 3]> { &self.position }
    fn get_index_buffer(&self) -> Option<&Vec<u32>> { None }
}

impl TangentRecalculator for ImmediateMeshBuilder {
    fn get_normal_buffer(&self) -> &Vec<[f32; 3]> { &self.normal }
    fn get_uv0_buffer(&self) -> Option<&Vec<[f32; 2]>> {
        // Without any `texcoord2f` call the uvs are all zero, and the tangent
        // solver would produce garbage from them. Behave like an asset without
        // a UV column instead, so `recalculate_tangents` skips itself.
        self.used_uv0.then_some(&self.uv0)
    }
    fn get_tangent_buffer_mut(&mut self) -> &mut Vec<[f32; 4]> { &mut self.tangent }
}
