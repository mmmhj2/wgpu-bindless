use crate::{
    renderer::{
        drawable::drawable_mesh_traits::Mesh,
        pipeline::{pbr_material::PBRMaterial, vertex_streams::VertexStreamsDescriptor},
        upload::gpu_mesh::GpuStaticMesh,
    }
};

/// Actual instanced mesh, whose data have already been pushed onto GPU.
#[derive(Debug)]
pub(crate) struct StaticMesh {
    geometry: GpuStaticMesh,
    material: PBRMaterial
}

impl StaticMesh {
    pub(crate) fn new(geometry: GpuStaticMesh, material: PBRMaterial) -> Self {
        Self { geometry, material }
    }

    pub fn get_material(&self) -> &PBRMaterial { &self.material }
}

impl Mesh for StaticMesh {
    fn vertex_streams(&self) -> VertexStreamsDescriptor { self.geometry.streams }
    fn slot_buffers(&self) -> &[wgpu::Buffer] { &self.geometry.slot_buffers }
    fn get_vertex_draw_count(&self) -> u32 { self.geometry.vertex_draw_count }
    fn get_index_buffer(&self) -> Option<&wgpu::Buffer> { self.geometry.index_buffer.as_ref() }
}
