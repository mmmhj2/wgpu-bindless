//! Primitive execution: geometry streams, skinning attributes and material slots.
//!
//! Every decision (which variants exist, which textures a material binds, how
//! many morph targets are imported) is made by [`super::plan::ImportPlan`]. This
//! module only reads the glTF data and builds the assets the plan asks for.

use crate::asset::asset_types::{
    animation_asset::{MorphTarget, VertexMorphTargetAsset},
    deformable_mesh_asset::DeformableMeshAsset,
    static_mesh_asset::{StaticMeshAsset, StaticMeshMaterial},
    vertex::{VertexBufferOthers, VertexBufferPosition, VertexBufferSkinning},
};
use crate::asset::importer::vertex_reconditioner::{NormalRecalculator, TangentRecalculator};

use super::common::GltfImportError;
use super::plan::{PlannedMaterial, PlannedMorphTarget, SkinAttributes};

/// glTF attribute names of the morph target slots, in layout order.
const MORPH_ATTRIBUTE_NAMES: [&str; MorphTarget::CHANNEL_COUNT] =
    ["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "COLOR_0"];

fn construct_position_buffer(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
) -> Vec<VertexBufferPosition> {
    let mut position_buffer: Vec<VertexBufferPosition> = Vec::new();

    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    if let Some(iter) = reader.read_positions() {
        for vertex_position in iter {
            position_buffer.push(VertexBufferPosition { position: vertex_position });
        }
    }

    position_buffer
}

/// Build the non-position vertex stream.
///
/// Returns `(attributes, needs_normals, needs_tangents)`: missing normals and
/// tangents are recomputed by the importer afterwards, normals first.
fn construct_attribute_buffer(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    vertices: usize,
) -> (Vec<VertexBufferOthers>, bool, bool) {
    let mut attribute_buffer = Vec::new();
    attribute_buffer.resize(
        vertices,
        VertexBufferOthers { color: [1.0, 1.0, 1.0, 1.0], normal: [0.0, 0.0, 0.0], tangent: [0.0, 0.0, 0.0, 1.0], uv0: [0.0, 0.0] }
    );

    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    if let Some(iter) = reader.read_colors(0) {
        for (i, c) in iter.into_rgba_f32().enumerate() {
            attribute_buffer[i].color = c;
        }
    } else {
        log::warn!("Imported mesh does not have vertex color, or the vertex color is not located at set 0.")
    }

    let needs_normals = match reader.read_normals() {
        Some(iter) => {
            for (i, n) in iter.enumerate() {
                attribute_buffer[i].normal = n;
            }
            false
        }
        None => {
            log::warn!("Imported mesh does not have vertex normal. It will be recalculated from the triangle winding.");
            true
        }
    };

    if let Some(iter) = reader.read_tex_coords(0) {
        for (i, uv) in iter.into_f32().enumerate() {
            attribute_buffer[i].uv0 = uv;
        }
    } else {
        log::warn!("Imported mesh does not have texture coordinate, or the texcoord is not located at set 0.")
    }

    let needs_tangents = match reader.read_tangents() {
        Some(iter) => {
            for (i, n) in iter.enumerate() {
                attribute_buffer[i].tangent = n;
            }
            false
        }
        None => {
            log::info!("Imported mesh does not vertex have tangent. It will be automatically calculated on upload.");
            true
        }
    };

    (attribute_buffer, needs_normals, needs_tangents)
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
    let (attribute_buffer, calculate_normal, calculate_tangent) =
        construct_attribute_buffer(primitive, buffers, position_buffer.len());
    let index_buffer = construct_index_buffer(primitive, buffers);
    let vertex_draw_count = match index_buffer.as_ref() {
        Some(b) => b.len(),
        None => position_buffer.len(),
    } as u32;

    let mut ret = StaticMeshAsset {
        vp: position_buffer,
        va: attribute_buffer,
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
    if calculate_normal {
        ret.recalculate_normals()?;
    }
    if calculate_tangent {
        ret.recalculate_tangents()?;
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
/// A primitive with morph targets but no `JOINTS_0` / `WEIGHTS_0` produces
/// `skinning: None`. Such a mesh is only ever driven by the morph stage, so it
/// does not carry a skinning stream at all.
pub(super) fn build_deformable_primitive(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    skin: Option<&str>,
    morph_target: Option<&str>,
    attributes: SkinAttributes,
    restpose: StaticMeshAsset,
) -> Result<DeformableMeshAsset, GltfImportError> {
    let skinning = match attributes {
        SkinAttributes::Complete => {
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
            let joints = reader.read_joints(0)
                .map(|joints| joints.into_u16().collect::<Vec<[u16; 4]>>())
                .ok_or(GltfImportError::MissingSkinningAttributes)?;
            let weights = reader.read_weights(0)
                .map(|weights| weights.into_f32().collect::<Vec<[f32; 4]>>())
                .ok_or(GltfImportError::MissingSkinningAttributes)?;

            if joints.len() != weights.len() || joints.len() != restpose.vp.len() {
                return Err(GltfImportError::SkinningCountMismatch {
                    expected: restpose.vp.len(),
                    actual: joints.len(),
                });
            }

            Some(
                joints
                    .iter()
                    .zip(weights.iter())
                    .map(|(indices, weights)| normalize_skinning_weights(indices, weights))
                    .collect(),
            )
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
/// shrinking the mesh.
fn normalize_skinning_weights(indices: &[u16; 4], weights: &[f32; 4]) -> VertexBufferSkinning {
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
        return VertexBufferSkinning {
            bone_indices: [0; 4],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        };
    }

    let mut skinning = VertexBufferSkinning {
        bone_indices: [0; 4],
        bone_weights: [0.0; 4],
    };
    for (slot, (index, weight)) in influences.iter().enumerate() {
        skinning.bone_indices[slot] = *index;
        skinning.bone_weights[slot] = weight / sum;
    }
    skinning
}
