use serde::{Deserialize, Serialize};

use crate::asset::{asset_types::ConcreteAssetType, importer::vertex_reconditioner::{NormalRecalculator, TangentRecalculator, VertexColorApplyScale, VertexReconditionable}};

#[derive(Serialize, Deserialize, Debug)]
pub struct StaticMeshMaterial {
    pub diffuse_texture_name: Option<String>,
    pub normal_texture_name: Option<String>,
    pub mrao_texture_name: Option<String>
}

/// Geometry and material of one static (or rest-pose) mesh primitive.
///
/// Attributes are stored one column per attribute, as plain arrays: `position`
/// plus one optional `Vec` per attribute. Which columns exist decides the
/// mesh's vertex streams descriptor, which the renderer derives at upload time
/// (`renderer::pipeline::vertex_streams`); absent columns are filled with
/// zero-stride dummy buffers carrying their default values at draw time.
#[derive(Serialize, Deserialize, Debug)]
pub struct StaticMeshAsset {
    /// Object-space vertex positions. Always present.
    pub position : Vec<[f32; 3]>,
    /// RGBA vertex color, one entry per position.
    /// `None` keeps the column absent; drawing defaults to white.
    pub color    : Option<Vec<[f32; 4]>>,
    /// Object-space normal, one entry per position.
    /// `None` keeps the column absent; drawing defaults to the zero vector.
    pub normal   : Option<Vec<[f32; 3]>>,
    /// Object-space tangent with handedness in `w`, one entry per position.
    /// `None` keeps the column absent; drawing defaults to handedness one.
    pub tangent  : Option<Vec<[f32; 4]>>,
    /// Texture coordinate channel 0, one entry per position.
    /// `None` keeps the column absent; drawing defaults to the zero vector.
    pub uv0      : Option<Vec<[f32; 2]>>,
    pub vi  : Option<Vec<u32>>,
    pub material : StaticMeshMaterial,
    pub vertex_draw_count : u32,
    pub vertex_color_scale: [f32; 4]
}

impl ConcreteAssetType for StaticMeshAsset {
    /// 2: one column per attribute replaces the interleaved `vp`/`va` pair.
    /// 3: remove the `VertexBufferPosition` wrapper struct.
    const SCHEMA_VERSION: u32 = 3;
}

impl StaticMeshAsset {
    /// Recondition the vertex data in place so that it is ready for a
    /// zero-copy GPU upload.
    ///
    /// Importers are expected to call this once before the asset is saved.
    /// Tangent recalculation is performed separately by the importer when the
    /// source lacked tangents (see `GltfImporter`); this applies the configured
    /// vertex color scale, which is a no-op on a mesh without a color column.
    pub fn recondition(&mut self) {
        self.rescale_vertex_color(self.vertex_color_scale);
    }

    /// Fill every absent attribute column with its default value.
    ///
    /// Animated meshes must carry every attribute, because the deformation
    /// compute stages read and write each per-attribute stream (see
    /// `renderer::pipeline::vertex_streams`). The deformable import path
    /// therefore calls this on the rest pose after the normal static import,
    /// which preserves source sparsity.
    pub fn materialize_default_attributes(&mut self) {
        let count = self.position.len();
        if self.color.is_none() {
            self.color = Some(vec![[1.0, 1.0, 1.0, 1.0]; count]);
        }
        if self.normal.is_none() {
            self.normal = Some(vec![[0.0; 3]; count]);
        }
        if self.tangent.is_none() {
            self.tangent = Some(vec![[0.0, 0.0, 0.0, 1.0]; count]);
        }
        if self.uv0.is_none() {
            self.uv0 = Some(vec![[0.0; 2]; count]);
        }
    }
}

impl VertexReconditionable for StaticMeshAsset {
    fn get_position_buffer(&self) -> &Vec<[f32; 3]> { &self.position }
    fn get_index_buffer(&self) -> Option<&Vec<u32>> { self.vi.as_ref() }
}
impl TangentRecalculator for StaticMeshAsset {
    fn get_normal_buffer(&self) -> &Vec<[f32; 3]> {
        self.normal.as_ref().expect("tangent recalculation requires the normal column to exist")
    }
    fn get_uv0_buffer(&self) -> Option<&Vec<[f32; 2]>> { self.uv0.as_ref() }
    fn get_tangent_buffer_mut(&mut self) -> &mut Vec<[f32; 4]> {
        self.tangent.as_mut().expect("tangent recalculation requires the tangent column to exist")
    }
}
impl NormalRecalculator for StaticMeshAsset {
    fn get_normal_buffer_mut(&mut self) -> &mut Vec<[f32; 3]> {
        self.normal.as_mut().expect("normal recalculation requires the normal column to exist")
    }
}
impl VertexColorApplyScale for StaticMeshAsset {
    fn get_color_buffer_mut(&mut self) -> Option<&mut Vec<[f32; 4]>> { self.color.as_mut() }
}
