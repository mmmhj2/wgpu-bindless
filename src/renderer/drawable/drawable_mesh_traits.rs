use std::ops::Range;

use crate::renderer::{
    pipeline::{
        key::PipelineKey,
        library::PipelineLibrary,
        pbr_material::PBRMaterial,
        rasterizer_pipeline::UseRasterizerPipeline,
        vertex_streams::{build_binding_slots, VertexBindingPlan, VertexStreamsDescriptor},
    },
    resources::mesh_layout::ModelMatrixBindingSource,
    upload::buffer::upload_buffer,
};

/// Read-only geometry view of a drawable.
pub trait Mesh {
    /// Which vertex attributes this mesh carries.
    ///
    /// The descriptor decides which pipeline the mesh needs; see
    /// [`crate::renderer::pipeline::vertex_streams`].
    fn vertex_streams(&self) -> VertexStreamsDescriptor;

    /// Complete per-attribute slot buffers, in canonical attribute order.
    ///
    /// Slots the mesh does not carry hold a small dummy buffer repeating the
    /// attribute's default value, so the array is always complete. Binding
    /// plans select from it, mirroring the pipeline's slot order.
    fn slot_buffers(&self) -> &[wgpu::Buffer];

    /// Query how many vertices should be drawn for the mesh.
    /// 
    /// If the mesh is indexed, it should be equal to the index count.
    /// If it is not indexed, it should be equal to the vertex count.
    fn get_vertex_draw_count(&self) -> u32;

    /// Get the index buffer of the mesh.
    /// 
    /// For non-indexed meshes, None is returned.
    /// In which case the draw call should not be indexed either.
    fn get_index_buffer(&self) -> Option<&wgpu::Buffer>;
}

pub(crate) fn ensure_binding_plan(
    mesh: &impl Mesh,
    device: &wgpu::Device,
    library: &mut PipelineLibrary,
    program: PipelineKey,
) -> VertexBindingPlan {
    let input = library.vertex_input(program);
    let pipeline = library
        .get_or_create(device, program, mesh.vertex_streams())
        .clone();
    VertexBindingPlan {
        program,
        pipeline,
        slots: build_binding_slots(&input, mesh.slot_buffers()),
    }
}

pub trait DrawableMesh : Mesh {
    /// Get the bind group that contains the storage buffer for model matrices.
    /// 
    /// Note that both cgmath and WGSL uses *column-major* matrices.
    /// While Rust has enforces row-major order, so long as you don't manipulate
    /// the matrix directly with Rust array, it will be fine.
    fn get_model_matrix_bind_group(&self) -> &wgpu::BindGroup;

    /// Range of instances passed to the draw call.
    ///
    /// The range start is the first instance index, and each draw's
    /// `@builtin(instance_index)` indexes the bound model-matrix storage
    /// buffer. A single-instance mesh returns `0..1`; a batch of N instances
    /// returns `0..N`.
    fn get_instance_range(&self) -> Range<u32>;

    /// Get the material description of the mesh.
    fn get_material(&self) -> &PBRMaterial;

    /// Materialize (or re-select) the binding plan for `program`.
    ///
    /// Idempotent per program, and re-ensuring the same program is a no-op.
    /// 
    /// Must run before [`Self::draw`], like the bind-group ensure steps.
    /// The normal entry point is
    /// [`crate::renderer::drawable::draw_list::DrawList::ensure_pipelines`].
    fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        library: &mut PipelineLibrary,
        program: PipelineKey,
    );

    /// The materialized binding plan.
    ///
    /// Panic
    /// ---
    /// Panics if [`Self::ensure_pipelines`] has not run yet.
    fn binding_plan(&self) -> &VertexBindingPlan;

    /// Record draw calls into the given render pass.
    /// 
    /// The plan carries the pipeline selected for this mesh's vertex streams
    /// and one buffer binding per pipeline slot, which supersedes the old
    /// index-based binding. Per-object bind groups and immediates are set up
    /// here as well.
    fn draw(&self, rp: &mut wgpu::RenderPass) -> () {
        let plan = self.binding_plan();

        rp.set_rasterizer_pipeline(&plan.pipeline);
        rp.set_bind_group(3, Some(self.get_model_matrix_bind_group()), &[]);
        rp.set_immediates(0, &self.get_material().as_u8_arr());

        for (slot, binding) in plan.slots.iter().enumerate() {
            rp.set_vertex_buffer(slot as u32, binding.slice(..));
        }

        if let Some(ib) = self.get_index_buffer() {
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.get_vertex_draw_count(), 0, self.get_instance_range());
        } else {
            rp.draw(0..self.get_vertex_draw_count(), self.get_instance_range());
        }
    }
} 

pub trait ImmediateDrawableMesh {
    /// Get the model matrix of the mesh.
    fn get_model_matrix(&self) -> &[[f32; 4]; 4];

    /// Build the model-matrix bind group of an immediate mesh.
    fn build_immediate_model_matrix(&self, device: &wgpu::Device, queue: &wgpu::Queue, bindings: &dyn ModelMatrixBindingSource) -> wgpu::BindGroup {
        let immediate_buffer = upload_buffer(
            device,
            queue,
            "immediate mesh model matrix buffer",
            wgpu::BufferUsages::STORAGE,
            self.get_model_matrix().as_slice(),
        )
        .expect("failed to create the immediate mesh model matrix buffer");

        bindings.create_model_matrix_bind_group(
            device,
            "immediate mesh bind group",
            &immediate_buffer,
        )
    }
}
