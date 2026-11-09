//! Test-only builders for the pure planning layer.
//!
//! These produce a real [`AssetDatabase`](crate::asset::asset_database::AssetDatabase)
//! with hand-built assets, so the planners can be tested without a GPU, a
//! window, or a temporary directory.
//! 
//! TODO: Including a test fixture in module implementation is just bad. Move
//! these to util or something else.

use std::{num::NonZero, sync::Arc};

use crate::asset::{
    asset_database::AssetDatabase,
    asset_types::{
        Asset, AssetMetadata, ConcreteAssetType,
        animation_asset::{
            AnimationAsset, BakedTrack, MorphTarget, VertexMorphTargetAsset,
            baked_texture_height, joint_texture_width, weight_texture_width,
        },
        deformable_mesh_asset::DeformableMeshAsset,
        scene_asset::{SceneAsset, SceneNodeAsset},
        skin_asset::{SkinAsset, SkinJoint},
        static_mesh_asset::{StaticMeshAsset, StaticMeshMaterial},
        texture_asset::{Sampler, TexelData, TextureDimension, TextureFormat, TextureAsset},
        vertex::VertexBufferSkinning,
    },
};

/// An empty asset database.
pub(crate) fn database() -> AssetDatabase { AssetDatabase::default() }

/// Register `payload` under `name`.
pub(crate) fn insert<T: ConcreteAssetType>(database: &mut AssetDatabase, name: &str, payload: T) {
    let asset = Asset::new(AssetMetadata::new(name.to_string(), None), payload);
    database.insert(Arc::new(asset));
}

/// An `Rgba16Float` texture of the given size, filled with zeroes.
pub(crate) fn texture(width: u32, height: u32) -> TextureAsset {
    let texels = vec![0u8; width as usize * height as usize * 8];
    TextureAsset {
        format: TextureFormat::Rgba16Float,
        dimension: TextureDimension::D2,
        width: NonZero::new(width).expect("a test texture needs a width"),
        height: NonZero::new(height),
        depth_or_array_slice: None,
        sampler: Sampler::default(),
        texels: TexelData::Plain(texels.into_boxed_slice()),
    }
}

pub(crate) fn joint_texture(joints: usize, frames: u32) -> TextureAsset {
    texture(joint_texture_width(joints), baked_texture_height(frames))
}
pub(crate) fn weight_texture(channels: usize, frames: u32) -> TextureAsset {
    texture(weight_texture_width(channels), baked_texture_height(frames))
}
pub(crate) fn static_mesh() -> StaticMeshAsset {
    StaticMeshAsset {
        vp: Vec::new(),
        va: Vec::new(),
        vi: None,
        material: StaticMeshMaterial {
            diffuse_texture_name: None,
            normal_texture_name: None,
            mrao_texture_name: None,
        },
        vertex_draw_count: 0,
        vertex_color_scale: [1.0; 4],
    }
}
pub(crate) fn deformable(
    skin: Option<&str>,
    target: Option<&str>,
    skinning: bool,
) -> DeformableMeshAsset {
    DeformableMeshAsset {
        skin: skin.map(str::to_string),
        morph_target: target.map(str::to_string),
        restpose: static_mesh(),
        skinning: skinning.then(|| {
            vec![VertexBufferSkinning {
                bone_indices: [0; 4],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            }]
        }),
    }
}
pub(crate) fn skin_asset(joints: usize) -> SkinAsset {
    SkinAsset {
        scene: "rig.scene".into(),
        joints: (0..joints)
            .map(|scene_node| SkinJoint {
                scene_node,
                inverse_bind_matrix: identity(),
            })
            .collect(),
    }
}
pub(crate) fn morph_target(
    channels: usize,
    base_weights: Option<Vec<f32>>,
) -> VertexMorphTargetAsset {
    VertexMorphTargetAsset {
        mesh: "rig.skpr".into(),
        targets: (0..channels)
            .map(|_| MorphTarget {
                position: Some(vec![[0.0; 3]]),
                ..Default::default()
            })
            .collect(),
        default_weights: base_weights,
    }
}
pub(crate) fn animation(
    source: &str,
    frames: u32,
    fps: f32,
    tracks: Vec<BakedTrack>,
) -> AnimationAsset {
    AnimationAsset { source: source.into(), tracks, frames, fps }
}
pub(crate) fn joint_track(skin: &str, joints: usize, frames: u32) -> BakedTrack {
    BakedTrack::Joints {
        skin: skin.into(),
        texture: joint_texture(joints, frames),
    }
}
pub(crate) fn joint_track_texture(skin: &str, texture: TextureAsset) -> BakedTrack {
    BakedTrack::Joints { skin: skin.into(), texture }
}
pub(crate) fn weight_track(
    mesh: &str,
    target: &str,
    channels: usize,
    frames: u32,
) -> BakedTrack {
    BakedTrack::MorphWeights {
        mesh: mesh.into(),
        target: target.into(),
        texture: weight_texture(channels, frames),
    }
}
pub(crate) fn weight_track_texture(
    mesh: &str,
    target: &str,
    texture: TextureAsset,
) -> BakedTrack {
    BakedTrack::MorphWeights { mesh: mesh.into(), target: target.into(), texture }
}
pub(crate) const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
pub(crate) fn translation(x: f32, y: f32, z: f32) -> [[f32; 4]; 4] {
    let mut matrix = IDENTITY;
    matrix[3] = [x, y, z, 1.0];
    matrix
}
pub(crate) fn scene(meshes: &[(&str, [[f32; 4]; 4])]) -> SceneAsset {
    SceneAsset {
        nodes: meshes
            .iter()
            .enumerate()
            .map(|(index, (mesh, matrix))| SceneNodeAsset {
                name: Some(format!("node{index}")),
                local_matrix: *matrix,
                mesh_subasset_names: vec![(*mesh).to_string()],
                children: Vec::new(),
            })
            .collect(),
        roots: (0..meshes.len() as u32).collect(),
    }
}
pub(crate) fn instances(mesh: &str, count: usize) -> SceneAsset {
    SceneAsset {
        nodes: (0..count)
            .map(|index| SceneNodeAsset {
                name: Some(format!("instance{index}")),
                local_matrix: translation(index as f32, 0.0, 0.0),
                mesh_subasset_names: vec![mesh.to_string()],
                children: Vec::new(),
            })
            .collect(),
        roots: (0..count as u32).collect(),
    }
}

fn identity() -> [[f32; 4]; 4] { IDENTITY }
