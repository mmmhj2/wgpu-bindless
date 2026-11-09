//! Pure assembly plan for one scene.
//!
//! The planner turns a validated [`SceneGraph`] plus the asset database into a
//! [`ScenePlan`]: every deformable mesh becomes one [`RigResolution`] (no matter
//! how many instances reference it), every static mesh becomes one
//! [`StaticBatchPlan`], and every mesh instance becomes exactly one
//! [`DrawUnitPlan`].
//!
//! Nothing here needs a GPU. [`GpuAssetStore::execute`] is the execution side
//! and only creates the resources the plan describes.
//!
//! [`GpuAssetStore::execute`]: crate::renderer::resources::gpu_asset_store::GpuAssetStore::execute

use std::fmt;

use crate::{
    asset::{
        asset_database::AssetDatabase,
        asset_types::AssetKind,
        error::AssetError,
    },
    renderer::{
        animation::RigId,
        resources::rig_resolution::{
            RigError, RigResolution, RigResolver, RigStages,
        },
        scene::graph::SceneGraph,
    },
};

/// One draw unit of a scene, in first-seen order.
#[derive(Debug, Clone, PartialEq)]
pub enum DrawUnitPlan {
    /// One instanced draw over a static mesh primitive.
    Static(StaticBatchPlan),
    /// One deformable mesh instance. Deformable meshes are never instanced.
    Deformable(DeformableUnitPlan),
}

/// One static mesh primitive plus the world matrices of all its instances.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticBatchPlan {
    /// Static mesh subasset name.
    pub mesh: String,
    /// Column-major world matrices, in extraction order.
    pub world_matrices: Vec<[[f32; 4]; 4]>,
}

/// One instance of a deformable rig.
#[derive(Debug, Clone, PartialEq)]
pub struct DeformableUnitPlan {
    /// Index into [`ScenePlan::rigs`].
    pub rig: usize,
    /// Column-major world matrix of the instance.
    pub world_matrix: [[f32; 4]; 4],
}

/// Everything that has to be created for one scene.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenePlan {
    /// Resolved rigs, in first-seen order.
    pub rigs: Vec<RigResolution>,
    /// Draw units, in first-seen order.
    pub units: Vec<DrawUnitPlan>,
    /// Number of mesh instances the graph references.
    pub mesh_instances: usize,
}

impl ScenePlan {
    /// Borrow the rig a skinned unit belongs to.
    pub fn rig(&self, unit: &DeformableUnitPlan) -> &RigResolution {
        self.rigs.get(unit.rig).unwrap_or_else(|| {
            panic!(
                "skinned unit references rig index {}, but the plan has {} rig(s)",
                unit.rig,
                self.rigs.len()
            )
        })
    }
}

/// Errors that make a scene unplannable.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlanError {
    /// Reading a mesh asset failed (missing, or an I/O/import error).
    #[error(transparent)]
    Asset(#[from] AssetError),

    /// A node references an asset that is not a static or deformable mesh.
    #[error("scene references mesh '{name}', which holds {actual:?} instead of a mesh")]
    NotAMesh { name: String, actual: AssetKind },
}

/// Builds [`ScenePlan`]s from one asset database.
///
/// The animation catalog is built in [`Self::new`], so planning several scenes
/// of one database scans the animation assets once per planner, not per rig or
/// per instance.
pub struct ScenePlanner<'a> {
    assets: &'a AssetDatabase,
    resolver: RigResolver<'a>,
}

impl<'a> ScenePlanner<'a> {
    pub fn new(assets: &'a AssetDatabase) -> Self {
        Self { assets, resolver: RigResolver::new(assets) }
    }

    /// Plan every draw unit of `graph`.
    ///
    /// World transfroms should be calculated by `SceneGraph::from_asset`.
    /// This only classifies meshes and resolves rigs.
    ///
    /// Errors
    /// ---
    /// Fails when a mesh asset is missing or is neither a static nor a deformable
    /// mesh. Optional rig resources never fail but degrade and are reported in
    /// [`RigResolution::notes`].
    pub fn plan(&self, graph: &SceneGraph) -> Result<ScenePlan, PlanError> {
        let mut rigs = Vec::new();
        let mut units = Vec::new();

        for group in graph.plan_mesh_batches() {
            let mesh = group.mesh_subasset_name;

            match self.assets.kind(mesh)? {
                AssetKind::StaticMesh => {
                    units.push(DrawUnitPlan::Static(StaticBatchPlan {
                        mesh: mesh.into(),
                        world_matrices: group.world_matrices,
                    }));
                },
                AssetKind::DeformableMesh => {
                    let rig_index = rigs.len();
                    rigs.push(self.resolver.resolve(mesh)?);
                    for world_matrix in group.world_matrices {
                        units.push(DrawUnitPlan::Deformable(DeformableUnitPlan {
                            rig: rig_index,
                            world_matrix,
                        }));
                    }
                },
                actual => {
                    return Err(PlanError::NotAMesh {
                        name: mesh.to_string(),
                        actual,
                    });
                },
            }
        }

        Ok(ScenePlan {
            rigs,
            units,
            mesh_instances: graph.mesh_instance_count(),
        })
    }
}

/// Summary of one prepared scene.
#[derive(Debug, Clone)]
pub struct PrepareReport {
    /// Mesh instances the scene graph referenced.
    pub mesh_instances: usize,
    /// Number of instanced static draws.
    pub static_batches: usize,
    /// Number of static mesh instances covered by those draws.
    pub static_instances: usize,
    /// Number of deformable mesh instances.
    pub skinned_instances: usize,
    /// Number of animation clips registered for all rigs.
    pub clips: usize,
    /// Per-rig summary, in plan order.
    pub rigs: Vec<RigReport>,
}

/// Summary of one rig of a prepared scene.
#[derive(Debug, Clone, PartialEq)]
pub struct RigReport {
    pub rig: RigId,
    pub stages: RigStages,
    /// Number of clips registered for the rig.
    pub clips: usize,
    /// Every degradation applied while resolving the rig.
    pub notes: Vec<RigError>,
}

impl PrepareReport {
    /// Summarize a plan.
    ///
    /// The execution phase is strict: a GPU failure aborts preparation, so every
    /// count here is fully determined by the plan.
    pub fn from_plan(plan: &ScenePlan) -> Self {
        let mut static_batches = 0;
        let mut static_instances = 0;
        let mut skinned_instances = 0;
        for unit in &plan.units {
            match unit {
                DrawUnitPlan::Static(batch) => {
                    static_batches += 1;
                    static_instances += batch.world_matrices.len();
                },
                DrawUnitPlan::Deformable(_) => skinned_instances += 1,
            }
        }

        let rigs: Vec<RigReport> = plan
            .rigs
            .iter()
            .map(|rig| RigReport {
                rig: rig.rig.clone(),
                stages: rig.stages,
                clips: rig.clips.len(),
                notes: rig.notes.clone(),
            })
            .collect();
        let clips = rigs.iter().map(|rig| rig.clips).sum();

        Self {
            mesh_instances: plan.mesh_instances,
            static_batches,
            static_instances,
            skinned_instances,
            clips,
            rigs,
        }
    }

    /// Every note of every rig, paired with the rig it belongs to.
    pub fn notes(&self) -> impl Iterator<Item = (&RigId, &RigError)> + '_ {
        self.rigs
            .iter()
            .flat_map(|rig| rig.notes.iter().map(move |note| (&rig.rig, note)))
    }

    /// Log the summary at `info` and every note at its own level.
    pub fn log(&self) {
        log::info!(
            "Prepared {} static batch(es) ({} instance(s)), {} skinned instance(s) of {} rig(s), {} clip(s) from {} mesh instance(s).",
            self.static_batches,
            self.static_instances,
            self.skinned_instances,
            self.rigs.len(),
            self.clips,
            self.mesh_instances,
        );

        for (rig, note) in self.notes() {
            log::log!(
                target: "rust_renderer::prepare",
                note.level(),
                "Rig '{}': {note}",
                rig.as_str(),
            );
        }
    }
}

impl fmt::Display for PrepareReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} static batch(es) / {} static + {} skinned instance(s), {} rig(s), {} clip(s), {} note(s)",
            self.static_batches,
            self.static_instances,
            self.skinned_instances,
            self.rigs.len(),
            self.clips,
            self.notes().count(),
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::renderer::resources::{
        plan_fixture::*,
        rig_resolution::{ClipError, TrackKind},
    };

    fn resolver_database(with_clips: bool) -> AssetDatabase {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        insert(&mut assets, "cube.mesh", static_mesh());
        if with_clips {
            insert(
                &mut assets,
                "rig.anim_0_0",
                animation("scene0/anim0", 30, 30.0, vec![joint_track("rig.skin", 2, 30)]),
            );
        }
        assets
    }

    #[test]
    fn classifies_static_and_deformable_meshes() {
        let assets = resolver_database(true);
        let graph = SceneGraph::from_asset(&scene(&[
            ("cube.mesh", IDENTITY),
            ("rig.skpr", translation(1.0, 0.0, 0.0)),
        ]));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("the scene should plan");

        assert_eq!(plan.rigs.len(), 1, "one deformable mesh is one rig");
        assert_eq!(plan.rigs[0].stages, RigStages::Skin);
        assert!(plan.rigs[0].notes.is_empty());
        assert_eq!(plan.units.len(), 2);
        assert!(matches!(plan.units[0], DrawUnitPlan::Static(_)));
        match &plan.units[1] {
            DrawUnitPlan::Deformable(unit) => {
                assert_eq!(unit.rig, 0);
                assert_eq!(unit.world_matrix, translation(1.0, 0.0, 0.0));
            },
            other => panic!("expected a skinned unit, got {other:?}"),
        }
        assert_eq!(plan.mesh_instances, 2);
    }

    #[test]
    fn a_shared_rig_is_resolved_once_per_instance_count() {
        let assets = resolver_database(true);
        let graph = SceneGraph::from_asset(&instances("rig.skpr", 3));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("the scene should plan");

        assert_eq!(plan.rigs.len(), 1, "three instances resolve one rig");
        assert_eq!(plan.units.len(), 3);
        assert!(
            plan.units.iter().all(|unit| {
                matches!(unit, DrawUnitPlan::Deformable(unit) if unit.rig == 0)
            }),
            "every instance points at the same rig"
        );
        assert_eq!(plan.rigs[0].clips.len(), 1, "clips are resolved once, not per instance");
    }

    #[test]
    fn static_instances_keep_extraction_order() {
        let assets = resolver_database(false);
        let graph = SceneGraph::from_asset(&scene(&[
            ("cube.mesh", translation(1.0, 0.0, 0.0)),
            ("cube.mesh", translation(2.0, 0.0, 0.0)),
        ]));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("the scene should plan");

        assert_eq!(plan.units.len(), 1, "one primitive is one batch");
        match &plan.units[0] {
            DrawUnitPlan::Static(batch) => {
                assert_eq!(batch.mesh, "cube.mesh");
                assert_eq!(
                    batch.world_matrices,
                    [translation(1.0, 0.0, 0.0), translation(2.0, 0.0, 0.0)]
                );
            },
            other => panic!("expected a static batch, got {other:?}"),
        }
    }

    #[test]
    fn a_non_mesh_asset_is_rejected() {
        let mut assets = resolver_database(false);
        insert(&mut assets, "not.a.mesh", texture(1, 1));
        let graph = SceneGraph::from_asset(&scene(&[("not.a.mesh", IDENTITY)]));

        match ScenePlanner::new(&assets).plan(&graph) {
            Err(PlanError::NotAMesh { name, actual }) => {
                assert_eq!(name, "not.a.mesh");
                assert_eq!(actual, AssetKind::Texture);
            },
            other => panic!("expected NotAMesh, got {other:?}"),
        }
    }

    #[test]
    fn a_missing_mesh_asset_is_an_asset_error() {
        let assets = resolver_database(false);
        let graph = SceneGraph::from_asset(&scene(&[("missing.mesh", IDENTITY)]));

        match ScenePlanner::new(&assets).plan(&graph) {
            Err(PlanError::Asset(AssetError::Missing(name))) => {
                assert_eq!(name, "missing.mesh");
            },
            other => panic!("expected Asset(Missing), got {other:?}"),
        }
    }

    #[test]
    fn an_empty_scene_plans_nothing() {
        let assets = resolver_database(false);
        let graph = SceneGraph::from_asset(&scene(&[]));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("an empty scene should plan");
        assert!(plan.rigs.is_empty() && plan.units.is_empty());
        assert_eq!(plan.mesh_instances, 0);
    }

    #[test]
    fn planning_is_deterministic() {
        let assets = resolver_database(true);
        let graph = SceneGraph::from_asset(&scene(&[
            ("rig.skpr", IDENTITY),
            ("cube.mesh", IDENTITY),
            ("rig.skpr", translation(1.0, 0.0, 0.0)),
        ]));
        let planner = ScenePlanner::new(&assets);

        assert_eq!(
            planner.plan(&graph).expect("the scene should plan"),
            planner.plan(&graph).expect("the scene should plan again"),
        );
    }

    #[test]
    fn the_report_summarizes_the_plan() {
        let assets = resolver_database(true);
        let graph = SceneGraph::from_asset(&scene(&[
            ("rig.skpr", IDENTITY),
            ("rig.skpr", translation(1.0, 0.0, 0.0)),
            ("cube.mesh", IDENTITY),
            ("cube.mesh", translation(2.0, 0.0, 0.0)),
        ]));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("the scene should plan");
        let report = PrepareReport::from_plan(&plan);

        assert_eq!(report.mesh_instances, 4);
        assert_eq!(report.static_batches, 1);
        assert_eq!(report.static_instances, 2);
        assert_eq!(report.skinned_instances, 2);
        assert_eq!(report.rigs.len(), 1);
        assert_eq!(report.clips, 1);
        assert_eq!(report.notes().count(), 0);
        assert_eq!(report.to_string(), "1 static batch(es) / 2 static + 2 skinned instance(s), 1 rig(s), 1 clip(s), 0 note(s)");
    }

    #[test]
    fn rig_notes_reach_the_report() {
        let mut assets = database();
        insert(&mut assets, "rig.skpr", deformable(Some("missing.skin"), None, true));
        let graph = SceneGraph::from_asset(&scene(&[("rig.skpr", IDENTITY)]));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("the scene should plan");
        let report = PrepareReport::from_plan(&plan);

        let notes: Vec<&RigError> = report.notes().map(|(_, note)| note).collect();
        assert!(notes.iter().any(|note| matches!(note, RigError::SkinUnavailable { .. })));
        assert!(notes.iter().any(|note| matches!(note, RigError::NoClips)));
        assert_eq!(report.rigs[0].notes, plan.rigs[0].notes);
    }

    #[test]
    fn a_dropped_track_is_reported_through_the_report() {
        let mut assets = database();
        insert(&mut assets, "rig.skpr", deformable(None, Some("rig.morphtgt"), false));
        // Eight channels need two texels per row; the baked track only has one.
        insert(&mut assets, "rig.morphtgt", morph_target(8, None));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation(
                "scene0/anim0",
                30,
                30.0,
                vec![weight_track_texture("rig.skpr", "rig.morphtgt", texture(1, 31))],
            ),
        );
        let graph = SceneGraph::from_asset(&scene(&[("rig.skpr", IDENTITY)]));

        let plan = ScenePlanner::new(&assets).plan(&graph).expect("the scene should plan");
        let report = PrepareReport::from_plan(&plan);

        let notes: Vec<&RigError> = report.notes().map(|(_, note)| note).collect();
        assert!(notes.iter().any(|note| matches!(
            note,
            RigError::TrackDropped {
                track: TrackKind::Weights,
                issue: ClipError::WeightTextureWidth { expected: 2, actual: 1 },
                ..
            }
        )));
    }
}
