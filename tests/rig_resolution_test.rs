//! Headless tests for the pure scene / rig planning layer.
//!
//! These import real glTF fixtures but never create a device, a window or a
//! surface: they assert what the planner decides about stages, clips and
//! degradations before any GPU work happens.

use std::{fs, path::{Path, PathBuf}};

use rust_renderer::{
    asset::{
        asset_loader::AssetLoader,
        asset_types::scene_asset::SceneAsset,
        importer::gltf_importer::GltfImporter,
    },
    renderer::{
        resources::{
            rig_resolution::{FinalBuffer, RigStages},
            scene_plan::{DrawUnitPlan, PrepareReport, ScenePlanner},
        },
        scene::graph::SceneGraph,
    },
};

/// Copy one fixture into an isolated temp workspace, because importers persist
/// generated assets next to their source.
fn temp_workspace(name: &str, source: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rust_renderer_rig_resolution_{name}"));
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap_or_else(|error| {
            panic!("failed to clear '{}': {error}", dir.display())
        });
    }
    fs::create_dir_all(&dir).expect("failed to create the fixture directory");

    let file = Path::new(source)
        .file_name()
        .expect("the fixture source has a file name");
    fs::copy(source, dir.join(file))
        .unwrap_or_else(|error| panic!("failed to copy '{source}': {error}"));
    dir
}

fn import(dir: &Path, file: &str) -> (AssetLoader, PathBuf) {
    let glb = dir.join(file);
    let mut assets = AssetLoader::new();
    assets
        .import(GltfImporter::new(&glb))
        .unwrap_or_else(|error| panic!("'{file}' should import: {error}"));
    (assets, glb)
}

fn scene_asset(assets: &AssetLoader, glb: &Path) -> SceneAsset {
    let scene_name = GltfImporter::scene_subasset_name(glb, 0)
        .expect("the scene subasset name should resolve");
    let scene = assets
        .get::<SceneAsset>(&scene_name)
        .expect("the scene asset should be loaded");
    // `AssetRef` derefs to the payload; copy it out so it outlives the handle.
    SceneAsset {
        nodes: scene.nodes.clone(),
        roots: scene.roots.clone(),
    }
}

#[test]
fn fox_plans_one_skinned_rig_with_three_clips() {
    let dir = temp_workspace("fox", "resource/Fox.glb");
    let (assets, glb) = import(&dir, "Fox.glb");
    let scene = scene_asset(&assets, &glb);
    let graph = SceneGraph::from_asset(&scene);

    let plan = ScenePlanner::new(&assets)
        .plan(&graph)
        .expect("the Fox scene should plan");
    let report = PrepareReport::from_plan(&plan);

    assert_eq!(plan.rigs.len(), 1, "Fox has one deformable primitive");
    let rig = &plan.rigs[0];
    assert_eq!(rig.stages, RigStages::Skin);
    assert_eq!(rig.stages.final_buffer(), FinalBuffer::SkinOut);
    assert!(rig.skin.is_some(), "the skin asset should resolve");
    assert!(rig.morph.is_none(), "Fox has no morph targets");
    assert_eq!(rig.clips.len(), 3, "Fox has three baked animations");
    assert!(
        rig.clips
            .iter()
            .all(|clip| clip.joint_track.is_some() && clip.weight_track.is_none()),
        "every Fox clip is a skeletal track: {:?}",
        rig.clips
    );
    assert!(rig.notes.is_empty(), "a clean Fox import degrades nothing: {:?}", rig.notes);

    let names: Vec<&str> = rig.clips.iter().map(|clip| clip.name.as_ref()).collect();
    assert!(
        names.windows(2).all(|pair| pair[0] < pair[1]),
        "clips are sorted by identity: {names:?}"
    );
    assert!(names.iter().all(|name| name.starts_with("scene0/anim")), "{names:?}");

    assert_eq!(plan.units.len(), 1, "one primitive is one instance");
    assert!(
        matches!(&plan.units[0], DrawUnitPlan::Deformable(unit) if unit.rig == 0),
        "the unit must reference the resolved rig: {:?}",
        plan.units
    );
    assert_eq!(report.static_batches, 0);
    assert_eq!(report.static_instances, 0);
    assert_eq!(report.skinned_instances, 1);
    assert_eq!(report.clips, 3);
    assert_eq!(report.notes().count(), 0);
}

#[test]
fn the_morph_cube_plans_a_weight_only_rig() {
    let dir = temp_workspace("morph", "resource/AnimatedMorphCube.glb");
    let (assets, glb) = import(&dir, "AnimatedMorphCube.glb");
    let scene = scene_asset(&assets, &glb);
    let graph = SceneGraph::from_asset(&scene);

    let plan = ScenePlanner::new(&assets)
        .plan(&graph)
        .expect("the morph cube scene should plan");
    let rig = &plan.rigs[0];

    assert_eq!(plan.rigs.len(), 1);
    assert_eq!(rig.stages, RigStages::Morph);
    assert_eq!(rig.stages.final_buffer(), FinalBuffer::MorphOut);
    assert!(rig.skin.is_none(), "the cube has no skeleton");
    assert!(rig.morph.is_some(), "the cube has morph targets");
    assert_eq!(rig.clips.len(), 1);
    assert!(rig.clips[0].weight_track.is_some());
    assert!(rig.clips[0].joint_track.is_none());
    assert!(rig.notes.is_empty(), "a clean cube import degrades nothing: {:?}", rig.notes);
}
