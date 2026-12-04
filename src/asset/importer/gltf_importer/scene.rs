//! Scene and skin execution.
//!
//! A glTF scene becomes a node arena with *local* transforms; the renderer
//! derives world transforms at runtime. The arena order, the primitive names and
//! the joint arena indices are decided by [`super::plan`], so this module only
//! fills in the document data.

use crate::asset::asset_types::{
    scene_asset::{SceneAsset, SceneNodeAsset},
    skin_asset::{SkinAsset, SkinJoint},
};

use super::common::GltfImportError;
use super::plan::{PlannedScene, PlannedSkin};

/// Column-major identity matrix, used when a skin omits its inverse bind
/// matrices.
const IDENTITY_MATRIX: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Import a planned scene as a hierarchy of nodes with local transforms.
///
/// Every node keeps its glTF local matrix and children; no world matrix is baked
/// here. Primitive subasset names come from the plan, so the scene can never
/// disagree with the assets that were actually imported.
pub(super) fn build_scene_asset(
    document: &gltf::Document,
    planned: &PlannedScene,
) -> Result<SceneAsset, GltfImportError> {
    let mut nodes = Vec::with_capacity(planned.nodes.len());

    for node in &planned.nodes {
        let gltf_node = document.nodes().nth(node.gltf_index)
            .ok_or(GltfImportError::IndexOutOfRange(node.gltf_index))?;

        nodes.push(SceneNodeAsset {
            name: gltf_node.name().map(str::to_owned),
            local_matrix: gltf_node.transform().matrix(),
            mesh_subasset_names: node.primitive_refs.clone(),
            children: node.children.clone(),
        });
    }

    Ok(SceneAsset { nodes, roots: planned.roots.clone() })
}

/// Read every inverse bind matrix of a skin, defaulting to the identity matrix
/// when the accessor is absent (which glTF allows).
pub(super) fn read_inverse_bind_matrices(
    skin: &gltf::Skin,
    buffers: &[gltf::buffer::Data],
) -> Result<Vec<[[f32; 4]; 4]>, GltfImportError> {
    let joint_count = skin.joints().len();

    let matrices: Vec<[[f32; 4]; 4]> =
        match skin.reader(|buffer| Some(&buffers[buffer.index()])).read_inverse_bind_matrices() {
            Some(iter) => iter.collect(),
            None => vec![IDENTITY_MATRIX; joint_count],
        };

    if matrices.len() != joint_count {
        return Err(GltfImportError::SkinJointCountMismatch {
            joints: joint_count,
            matrices: matrices.len(),
        });
    }

    Ok(matrices)
}

/// Import a planned skin as a [`SkinAsset`].
///
/// Joints are expressed as indices into the owning scene's node arena, which the
/// plan already resolved. The inverse bind matrices are the only data still read
/// here.
pub(super) fn build_skin_asset(
    skin: &gltf::Skin,
    planned: &PlannedSkin,
    scene_name: &str,
    buffers: &[gltf::buffer::Data],
) -> Result<SkinAsset, GltfImportError> {
    let inverse_bind_matrices = read_inverse_bind_matrices(skin, buffers)?;

    if planned.joints.len() != inverse_bind_matrices.len() {
        return Err(GltfImportError::SkinJointCountMismatch {
            joints: planned.joints.len(),
            matrices: inverse_bind_matrices.len(),
        });
    }

    let joints = planned.joints.iter()
        .zip(inverse_bind_matrices)
        .map(|(&scene_node, inverse_bind_matrix)| SkinJoint {
            scene_node: scene_node as usize,
            inverse_bind_matrix,
        })
        .collect();

    Ok(SkinAsset { scene: scene_name.to_string(), joints })
}
