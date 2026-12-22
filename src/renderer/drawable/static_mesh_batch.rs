use std::{collections::HashMap, sync::Arc};

use crate::renderer::{
    drawable::{
        drawable_mesh_traits::{DrawableMesh, Mesh, ensure_binding_plan},
        static_mesh::StaticMesh,
    },
    pipeline::{
        key::PipelineKey,
        library::PipelineLibrary,
        pbr_material::PBRMaterial,
        vertex_streams::{VertexBindingPlan, VertexStreamsDescriptor},
    },
    resources::mesh_layout::ModelMatrixBindingSource,
    upload::{buffer::upload_buffer, error::UploadError},
};

/// Size of one column-major `mat4x4<f32>` entry in the model-matrix buffer.
const MODEL_MATRIX_SIZE: u64 = std::mem::size_of::<[[f32; 4]; 4]>() as u64;

/// A single draw call covering one or more instances of the same static-mesh
/// primitive.
///
/// All instances share the geometry and material baked into the primitive's
/// [`StaticMesh`] asset. Their model matrices live in one read-only storage
/// buffer and are indexed by `@builtin(instance_index)`.
///
/// Creation of the group-3 bind group that exposes that buffer is deferred to
/// [`crate::renderer::drawable::draw_list::DrawList::ensure_bound`], and the
/// binding plan to [`crate::renderer::drawable::draw_list::DrawList::ensure_pipelines`].
///
/// Only opaque and alpha-mask primitives may use this type. Alpha-blended
/// transparent instances must not be grouped into a batch and must be sorted
/// independently.
#[derive(Debug, Clone)]
pub struct StaticMeshBatch {
    mesh: Arc<StaticMesh>,
    // Owned explicitly so the buffer outlives its bind group. The bind group
    // also keeps the resource alive, but keeping the handle makes ownership
    // and future per-frame updates straightforward.
    model_matrix_buffer: wgpu::Buffer,
    model_matrix_bind_group: Option<wgpu::BindGroup>,
    /// Draw state per program, materialized by `DrawList::ensure_pipelines`.
    binding_plans: HashMap<PipelineKey, VertexBindingPlan>,
    instance_count: u32,
}

impl StaticMeshBatch {
    /// Create a batch from an already-uploaded mesh and explicit world matrices.
    ///
    /// Matrices are column-major, matching both `nalgebra` and WGSL. They must
    /// not be empty. 
    /// 
    /// TODO: figure out how to handle alpha-blended instances, which must use a
    /// separate transparent path.
    ///
    /// Errors
    /// ---
    ///
    /// [`UploadError::EmptyBuffer`] for an empty instance list,
    /// [`UploadError::StorageBindingTooLarge`] when the model-matrix buffer would
    /// exceed `max_storage_buffer_binding_size`, and [`UploadError::BufferTooLarge`]
    /// for the corresponding device-wide limit.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: Arc<StaticMesh>,
        world_matrices: &[[[f32; 4]; 4]],
    ) -> Result<Self, UploadError> {
        let instance_count = u32::try_from(world_matrices.len())
            .map_err(|_| UploadError::TooManyInstances { count: world_matrices.len() })?;
        let buffer_size = MODEL_MATRIX_SIZE * world_matrices.len() as u64;
        let max_binding_size = device.limits().max_storage_buffer_binding_size;
        if buffer_size > max_binding_size {
            return Err(UploadError::StorageBindingTooLarge {
                label: "model matrix batch buffer".to_string(),
                needed: buffer_size,
                limit: max_binding_size,
            });
        }

        let model_matrix_buffer = upload_buffer(
            device,
            queue,
            "model matrix batch buffer",
            wgpu::BufferUsages::STORAGE,
            world_matrices,
        )?;

        Ok(Self {
            mesh,
            model_matrix_buffer,
            model_matrix_bind_group: None,
            binding_plans: HashMap::new(),
            instance_count,
        })
    }

    /// Materialize this batch's group-3 bind group on first use.
    ///
    /// Idempotent. Must run before the batch is drawn.
    /// 
    /// [`crate::renderer::drawable::draw_list::DrawList::ensure_bound`] is the
    /// normal entry point.
    pub(crate) fn ensure_bound(
        &mut self,
        device: &wgpu::Device,
        bindings: &impl ModelMatrixBindingSource,
    ) {
        if self.model_matrix_bind_group.is_some() {
            return;
        }
        self.model_matrix_bind_group = Some(bindings.create_model_matrix_bind_group(
            device,
            "model matrix batch bind group",
            &self.model_matrix_buffer,
        ));
    }

    /// Number of instances covered by this batch. Always at least one.
    pub fn instance_count(&self) -> u32 {
        self.instance_count
    }
}

impl Mesh for StaticMeshBatch {
    fn vertex_streams(&self) -> VertexStreamsDescriptor { self.mesh.vertex_streams() }
    fn slot_buffers(&self) -> &[wgpu::Buffer] { self.mesh.slot_buffers() }
    fn get_vertex_draw_count(&self) -> u32 {
        self.mesh.get_vertex_draw_count()
    }
    fn get_index_buffer(&self) -> Option<&wgpu::Buffer> {
        self.mesh.get_index_buffer()
    }
}

impl DrawableMesh for StaticMeshBatch {
    fn get_material(&self) -> &PBRMaterial {
        self.mesh.get_material()
    }
    fn get_model_matrix_bind_group(&self) -> &wgpu::BindGroup {
        self.model_matrix_bind_group.as_ref().expect(
            "model matrix bind group is not initialized: call `DrawList::ensure_bound` before drawing",
        )
    }
    fn get_instance_range(&self) -> std::ops::Range<u32> {
        0..self.instance_count
    }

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
                 call `DrawList::ensure_pipelines` for this program before drawing"
            )
        })
    }
}
