//! Primitive execution: geometry streams, skinning attributes and material slots.
//!
//! Every decision (which variants exist, which textures a material binds, how
//! many morph targets are imported) is made by [`super::plan::ImportPlan`]. This
//! module only reads the glTF data and builds the assets the plan asks for.

use crate::asset::asset_types::{
    animation_asset::{MorphTarget, VertexMorphTargetAsset},
    deformable_mesh_asset::DeformableMeshAsset,
    static_mesh_asset::{StaticMeshAsset, StaticMeshMaterial},
};
use crate::asset::importer::vertex_reconditioner::{NormalRecalculator, TangentRecalculator};

use super::common::GltfImportError;
use super::plan::{PlannedMaterial, PlannedMorphTarget, SkinAttributes};

/// glTF attribute names of the morph target slots, in layout order.
const MORPH_ATTRIBUTE_NAMES: [&str; MorphTarget::CHANNEL_COUNT] =
    ["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "COLOR_0"];

/// Attribute columns imported from one primitive.
///
/// Missing columns stay `None` (the mesh's streams descriptor reflects that).
///
/// Normals and tangents are not taken from the source as-is: absent ones are
/// recalculated by the caller, normals first (`needs_*` marks which).
struct ImportedAttributes {
    color: Option<Vec<[f32; 4]>>,
    normal: Option<Vec<[f32; 3]>>,
    tangent: Option<Vec<[f32; 4]>>,
    uv0: Option<Vec<[f32; 2]>>,
    /// The source lacks normals, and they are recalculated from winding.
    needs_normals: bool,
    /// The source lacks tangents, and they are recalculated from UVs.
    needs_tangents: bool,
}

fn construct_position_buffer(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
) -> Vec<[f32; 3]> {
    let mut position_buffer: Vec<[f32; 3]> = Vec::new();

    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    if let Some(iter) = reader.read_positions() {
        for vertex_position in iter {
            position_buffer.push(vertex_position);
        }
    }

    position_buffer
}

/// Read the per-attribute columns of one primitive.
///
/// See [`ImportedAttributes`]: a column that the source does not provide stays
/// absent instead of being filled with a default, so a static mesh keeps the
/// sparsity of its source and only the draw stage supplies fallbacks.
fn construct_attribute_streams(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
) -> ImportedAttributes {
    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

    let color = reader.read_colors(0).map(|colors| colors.into_rgba_f32().collect::<Vec<[f32; 4]>>());
    if color.is_none() {
        log::warn!("Imported mesh does not have vertex color, or the vertex color is not located at set 0. The color column stays absent and defaults to white at draw time.")
    }

    let (normal, needs_normals) = match reader.read_normals() {
        Some(iter) => (Some(iter.collect::<Vec<[f32; 3]>>()), false),
        None => {
            log::warn!("Imported mesh does not have vertex normal. It will be recalculated from the triangle winding.");
            (None, true)
        }
    };

    let uv0 = reader.read_tex_coords(0).map(|texcoords| texcoords.into_f32().collect::<Vec<[f32; 2]>>());
    if uv0.is_none() {
        log::warn!("Imported mesh does not have texture coordinate, or the texcoord is not located at set 0. The uv0 column stays absent and defaults to the zero vector at draw time.")
    }

    let (tangent, needs_tangents) = match reader.read_tangents() {
        Some(iter) => (Some(iter.collect::<Vec<[f32; 4]>>()), false),
        None => {
            log::info!("Imported mesh does not have vertex tangent. It will be automatically calculated from the texture coordinates.");
            (None, true)
        }
    };

    ImportedAttributes { color, normal, tangent, uv0, needs_normals, needs_tangents }
}

fn construct_index_buffer(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
) -> Option<Vec<u32>> {
    let mut indices = Vec::new();

    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    let iter = reader.read_indices()?;
    for i in iter.into_u32() {
        indices.push(i);
    }

    Some(indices)
}

/// Import a primitive as a [`StaticMeshAsset`].
///
/// The material slots come from the plan; this function never inspects the glTF
/// material.
pub(super) fn build_static_primitive(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    material: &PlannedMaterial,
) -> Result<StaticMeshAsset, GltfImportError> {
    let position_buffer = construct_position_buffer(primitive, buffers);
    let attributes = construct_attribute_streams(primitive, buffers);
    let index_buffer = construct_index_buffer(primitive, buffers);
    let vertex_draw_count = match index_buffer.as_ref() {
        Some(b) => b.len(),
        None => position_buffer.len(),
    } as u32;

    let mut ret = StaticMeshAsset {
        position: position_buffer,
        color: attributes.color,
        normal: attributes.normal,
        tangent: attributes.tangent,
        uv0: attributes.uv0,
        vi: index_buffer,
        material: StaticMeshMaterial {
            diffuse_texture_name: material.diffuse.as_ref().map(|asset| asset.name.clone()),
            normal_texture_name: material.normal.as_ref().map(|asset| asset.name.clone()),
            mrao_texture_name: material.mrao.as_ref().map(|asset| asset.name.clone()),
        },
        vertex_draw_count,
        vertex_color_scale: [1.0; 4],
    };

    // Normals must exist before tangents: the tangent solver orthogonalizes
    // against the vertex normal.
    if attributes.needs_normals {
        ret.normal = Some(vec![[0.0; 3]; ret.position.len()]);
        ret.recalculate_normals()?;
    }
    if attributes.needs_tangents {
        if ret.uv0.is_some() {
            ret.tangent = Some(vec![[0.0, 0.0, 0.0, 1.0]; ret.position.len()]);
            ret.recalculate_tangents()?;
        } else {
            log::info!("Imported mesh has neither tangents nor texture coordinates. The tangent column stays absent and defaults at draw time.");
        }
    }

    // Finalize vertex data (e.g. vertex color scaling) for zero-copy upload.
    ret.recondition();

    Ok(ret)
}

/// Import the morph targets of one primitive as a [`VertexMorphTargetAsset`].
///
/// `mesh_name` is the name of the [`DeformableMeshAsset`] the targets belong to;
/// the target count and the padded base weights come from the plan.
pub(super) fn build_morph_targets(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    mesh_name: &str,
    planned: &PlannedMorphTarget,
) -> Result<VertexMorphTargetAsset, GltfImportError> {
    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    let vertex_count = reader.read_positions().map_or(0, Iterator::count);

    let mut targets = Vec::with_capacity(planned.target_count);
    for (index, (positions, normals, tangents)) in reader
        .read_morph_targets()
        .enumerate()
        .take(planned.target_count)
    {
        let target = MorphTarget {
            position: positions.map(Iterator::collect),
            normal: normals.map(Iterator::collect),
            tangent: tangents.map(Iterator::collect),
            // TODO: support more morph targets
            texcoord0: None,
            color0: None,
        };

        for (channel, attribute) in MORPH_ATTRIBUTE_NAMES.iter().enumerate() {
            let Some(actual) = target.attribute_vertex_count(channel) else { continue };
            if actual != vertex_count {
                return Err(GltfImportError::MorphTargetCountMismatch {
                    mesh: mesh_name.to_string(),
                    target: index,
                    attribute,
                    expected: vertex_count,
                    actual,
                });
            }
        }

        targets.push(target);
    }

    Ok(VertexMorphTargetAsset {
        mesh: mesh_name.to_string(),
        targets,
        default_weights: planned.base_weights.clone(),
    })
}

/// Import a primitive as a [`DeformableMeshAsset`].
///
/// The rest pose is built once by the caller and reused by the static variant
/// when both are planned. `skin` / `morph_target` are the planned subasset names.
///
/// The rest pose leaves this function with every attribute column materialized:
/// animated meshes must carry the full descriptor, because the deformation
/// stages read and write each per-attribute stream (see
/// [`renderer::pipeline::vertex_streams`]). The static variant, built from the
/// same primitive, keeps the source's sparsity.
///
/// A primitive with morph targets but no `JOINTS_0` / `WEIGHTS_0` produces
/// `skinning: None`. Such a mesh is only ever driven by the morph stage, so it
/// does not carry a skinning stream at all.
pub(super) fn build_deformable_primitive(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    skin: Option<&str>,
    morph_target: Option<&str>,
    attributes: SkinAttributes,
    mut restpose: StaticMeshAsset,
) -> Result<DeformableMeshAsset, GltfImportError> {
    restpose.materialize_default_attributes();

    let skinning = match attributes {
        SkinAttributes::Complete => {
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
            let joints = reader.read_joints(0)
                .map(|joints| joints.into_u16().collect::<Vec<[u16; 4]>>())
                .ok_or(GltfImportError::MissingSkinningAttributes)?;
            let weights = reader.read_weights(0)
                .map(|weights| weights.into_f32().collect::<Vec<[f32; 4]>>())
                .ok_or(GltfImportError::MissingSkinningAttributes)?;

            if joints.len() != weights.len() || joints.len() != restpose.position.len() {
                return Err(GltfImportError::SkinningCountMismatch {
                    expected: restpose.position.len(),
                    actual: joints.len(),
                });
            }

            let mut bone_indices: Vec<[u32; 4]> = Vec::with_capacity(joints.len());
            let mut bone_weights: Vec<[f32; 4]> = Vec::with_capacity(weights.len());
            for (indices, weights) in joints.iter().zip(weights.iter()) {
                let (indices, weights) = normalize_skinning_weights(indices, weights);
                bone_indices.push(indices);
                bone_weights.push(weights);
            }

            Some((bone_indices, bone_weights))
        }
        // Morph-only primitive: it has nothing that could skin it.
        SkinAttributes::None => None,
        // One of JOINTS_0 / WEIGHTS_0 without the other cannot be skinned.
        SkinAttributes::Partial => return Err(GltfImportError::MissingSkinningAttributes),
    };

    Ok(DeformableMeshAsset {
        skin: skin.map(str::to_string),
        morph_target: morph_target.map(str::to_string),
        restpose,
        skinning,
    })
}

/// Keep the four strongest influences and renormalize their weights.
///
/// glTF allows more than four influences per vertex, but the compute shader
/// only reads four. Renormalizing after the cut keeps the deformation from
/// shrinking the mesh. Returns the normalized `(bone indices, bone weights)`
/// pair.
fn normalize_skinning_weights(indices: &[u16; 4], weights: &[f32; 4]) -> ([u32; 4], [f32; 4]) {
    let mut influences: [(u32, f32); 4] = [
        (indices[0] as u32, weights[0].max(0.0)),
        (indices[1] as u32, weights[1].max(0.0)),
        (indices[2] as u32, weights[2].max(0.0)),
        (indices[3] as u32, weights[3].max(0.0)),
    ];
    influences.sort_by(|a, b| b.1.total_cmp(&a.1));

    let sum: f32 = influences.iter().map(|(_, weight)| weight).sum();
    if sum <= f32::EPSILON {
        // Degenerate input: bind the vertex to the first joint instead of
        // letting it collapse to the origin.
        return ([0; 4], [1.0, 0.0, 0.0, 0.0]);
    }

    let mut bone_indices = [0u32; 4];
    let mut bone_weights = [0f32; 4];
    for (slot, (index, weight)) in influences.iter().enumerate() {
        bone_indices[slot] = *index;
        bone_weights[slot] = weight / sum;
    }
    (bone_indices, bone_weights)
}

#[cfg(test)]
mod test {
    use super::*;

    /// A plan that binds no textures, so the primitive's material slots are all
    /// empty.
    fn untextured_material() -> PlannedMaterial { PlannedMaterial::default() }

    #[test]
    fn test_buffer_import() {
        let (document, buffers, _) = gltf::import("resource/test_two_cubes.glb")
            .expect("Failed to import GLB file.");

        let mesh = document.meshes()
            .find(|x| x.name().unwrap_or_default() == "cube_textured")
            .expect("Cannot find cube_textured.");

        let primitive = mesh.primitives().next().expect("cube_textured has not primitives.");
        assert_eq!(primitive.mode(), gltf::mesh::Mode::Triangles);

        let asset = build_static_primitive(&primitive, &buffers, &untextured_material())
            .expect("primitive import should succeed");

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
    }
}
