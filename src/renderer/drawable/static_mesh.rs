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

#[cfg(test)]
mod test {
    use crate::asset::importer::gltf_importer::GltfImporter;

    #[test]
    fn test_buffer_import() {
        let (document, buffers, _) = gltf::import("resource/test_two_cubes.glb").expect("Failed to import GLB file.");

        let mesh = document.meshes()
            .find(|x| x.name().unwrap_or_default() == "cube_textured")
            .expect("Cannot find cube_textured.");

        let primitive = mesh.primitives().next().expect("cube_textured has not primitives.");
        assert_eq!(primitive.mode(), gltf::mesh::Mode::Triangles);

        let mut importer = GltfImporter::new("resource/test_two_cubes.glb");
        let asset = GltfImporter::import_from_gltf_primitive(&mut importer, &primitive, &buffers).expect("primitive import should succeed");

        // Four vertices for each face.
        assert_eq!(asset.position.len(), 4 * 6);
        // Every present column carries one entry per position.
        for (label, column) in [
            ("color", asset.color.as_ref().map(Vec::len)),
            ("normal", asset.normal.as_ref().map(Vec::len)),
            ("tangent", asset.tangent.as_ref().map(Vec::len)),
            ("uv0", asset.uv0.as_ref().map(Vec::len)),
        ] {
            if let Some(len) = column {
                assert_eq!(len, asset.position.len(), "the {label} column must match the position count");
            }
        }
        // Every face has two triangles and therefore six vertices.
        assert_eq!(asset.vi.as_ref().expect("Cannot find index buffer.").len(), 2 * 6 * 3);
        println!("Vertex positions: {:?}", &asset.position);
        println!("Vertex colors: {:?}", &asset.color);
        println!("Vertex normals: {:?}", &asset.normal);
        println!("Vertex tangents: {:?}", &asset.tangent);
        println!("UV0: {:?}", &asset.uv0);
        println!("Indices: {:?}", &asset.vi);
    }
}
