//! Upload cache between the asset database and the drawables.


use std::{collections::HashMap, sync::Arc};

use crate::{
    asset::{
        asset_database::AssetDatabase,
        asset_types::{
            animation_asset::{AnimationAsset, BakedTrack, VertexMorphTargetAsset},
            deformable_mesh_asset::DeformableMeshAsset,
            static_mesh_asset::{StaticMeshAsset, StaticMeshMaterial},
            texture_asset::TextureAsset,
        },
    },
    renderer::{
        animation::{AnimationClip, AnimationClipId, AnimationManager, RigId},
        drawable::{
            draw_list::DrawList,
            skinned_mesh::AnimatedMesh,
            static_mesh::StaticMesh,
            static_mesh_batch::StaticMeshBatch,
        },
        pipeline::pbr_material::PBRMaterial,
        resources::{
            bindless_handles::SampledTextureHandle,
            rig_resolution::{RigResolution, RigStages},
            scene_plan::{DrawUnitPlan, PlanError, PrepareReport, ScenePlan},
        },
        upload::{
            context::UploadContext,
            error::UploadError,
            gpu_mesh::{GpuMorphTargets, GpuSkinnedMesh},
            gpu_type::GpuAssetType,
            texture::TextureBinding,
        },
    },
};

/// A scene that has been uploaded and is ready to draw.
pub struct PreparedScene {
    /// Every draw unit of the scene, bound lazily.
    pub draw_list: DrawList,
    /// What preparation planned, including every degradation.
    pub report: PrepareReport,
}

/// Errors that make a scene unpreparable.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PrepareError {
    #[error(transparent)]
    Plan(#[from] PlanError),

    #[error(transparent)]
    Upload(#[from] UploadError),
}

/// Owns every GPU-resident resource uploaded from the asset database.
///
/// This is the single cache between the asset database and the drawables. An
/// asset is uploaded at most once per name, and the result is shared with every
/// instance that references it. Uploads only happen through [`Self::execute`]
/// (or the individual accessors), which needs an explicit [`SceneUploadContext`]
/// and should be unreachable from the frame loop.
///
/// TODO: every map here is keyed by `String`, forcing clones on each lookup.
/// Interning asset names into ids may improve performance.
pub struct GpuAssetStore {
    /// Texture asset name -> uploaded texture + its bindless slots.
    textures: HashMap<String, TextureBinding>,
    /// Static mesh subasset name -> uploaded, material-resolved mesh.
    static_meshes: HashMap<String, Arc<StaticMesh>>,
    /// Skinned mesh subasset name -> uploaded rest pose + skinning attributes.
    ///
    /// Shared across instances: only the deformed vertex buffers are
    /// per-instance, the rest pose geometry is immutable.
    skinned_geometry: HashMap<String, Arc<GpuSkinnedMesh>>,
    /// `(animation asset name, track index)` -> baked joint-matrix texture.
    ///
    /// Keyed per track, so a clip shared by several skinned instances occupies
    /// one bindless slot per track instead of one per instance.
    joint_textures: HashMap<(String, usize), SampledTextureHandle>,
    /// Morph target subasset name -> uploaded layout + deltas + base weights.
    ///
    /// Shared across instances, like the rest pose: only the weights vary.
    morph_targets: HashMap<String, Arc<GpuMorphTargets>>,
    /// `(animation asset name, track index)` -> baked morph weight texture.
    weight_textures: HashMap<(String, usize), SampledTextureHandle>,
}

/// GPU resources shared by every instance of one resolved rig.
struct RigGpu {
    geometry: Arc<GpuSkinnedMesh>,
    material: PBRMaterial,
    /// Present iff the rig runs the morph stage.
    morph: Option<Arc<GpuMorphTargets>>,
    stages: RigStages,
    /// First clip in resolution order, the default of every player.
    default_clip: Option<AnimationClipId>,
}

impl GpuAssetStore {
    pub fn new() -> Self {
        Self {
            textures: HashMap::new(),
            static_meshes: HashMap::new(),
            skinned_geometry: HashMap::new(),
            joint_textures: HashMap::new(),
            morph_targets: HashMap::new(),
            weight_textures: HashMap::new(),
        }
    }

    pub fn texture_count(&self) -> usize { self.textures.len() }
    pub fn static_mesh_count(&self) -> usize { self.static_meshes.len() }
    pub fn skinned_mesh_count(&self) -> usize { self.skinned_geometry.len() }
    pub fn animation_count(&self) -> usize { self.joint_textures.len() }
    pub fn morph_target_count(&self) -> usize { self.morph_targets.len() }
    pub fn morph_animation_count(&self) -> usize { self.weight_textures.len() }

    /// Uploaded morph targets of `name`, if they were uploaded.
    pub fn morph_target(&self, name: &str) -> Option<&Arc<GpuMorphTargets>> {
        self.morph_targets.get(name)
    }

    /// Turn a plan into a draw list, uploading everything it references.
    ///
    /// Every rig is executed once and every instance reuses its rig's geometry,
    /// material and morph target. Clip textures are cached per
    /// `(animation asset, track index)`.
    ///
    /// Errors
    /// ---
    /// Any [`UploadError`] the individual assets produce is forwarded.
    ///
    /// Panic
    /// ---
    /// Panics if the plan was built from a different asset database than `ctx`
    /// (e.g. a track index no longer addresses the expected track).
    pub fn execute(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        plan: &ScenePlan,
    ) -> Result<PreparedScene, UploadError> {
        let report = PrepareReport::from_plan(plan);
        let mut animations = AnimationManager::new();

        // One rig resolution, one upload: shared by every instance.
        let mut rigs = Vec::with_capacity(plan.rigs.len());
        for rig in &plan.rigs {
            rigs.push(self.execute_rig(ctx, rig, &mut animations)?);
        }

        // Draw units, in plan order.
        let mut static_batches = Vec::new();
        let mut skinned = Vec::new();
        for unit in &plan.units {
            match unit {
                DrawUnitPlan::Static(batch) => static_batches.push(self.static_batch(
                    ctx,
                    &batch.mesh,
                    &batch.world_matrices,
                )?),
                DrawUnitPlan::Deformable(unit) => {
                    let rig = plan.rig(unit);
                    let gpu = &rigs[unit.rig];

                    // One player per instance, all sharing the rig's clips.
                    let player = animations.add_player(
                        RigId::new(rig.rig.as_str()),
                        gpu.default_clip,
                    );

                    skinned.push(AnimatedMesh::new(
                        ctx.upload.device(),
                        ctx.upload.queue(),
                        gpu.geometry.clone(),
                        gpu.material.clone(),
                        unit.world_matrix,
                        player,
                        gpu.stages,
                        gpu.morph.clone(),
                    )?);
                },
            }
        }

        let draw_list = DrawList::new(static_batches, skinned, animations);
        report.log();

        Ok(PreparedScene { draw_list, report })
    }

    /// Upload one rig and register its clips, once per rig.
    fn execute_rig(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        rig: &RigResolution,
        animations: &mut AnimationManager,
    ) -> Result<RigGpu, UploadError> {
        let mesh = ctx.assets.get::<DeformableMeshAsset>(rig.rig.as_str())?;

        let geometry = self.skinned_mesh(ctx, rig.rig.as_str())?;
        let material = self.material(ctx, &mesh.restpose.material)?;

        // Only upload the target when the morph stage actually runs.
        let morph = match &rig.morph {
            Some(morph) if rig.stages.morphs() => {
                Some(self.upload_morph_target(ctx, &morph.target)?)
            },
            _ => None,
        };

        let rig_id = RigId::new(rig.rig.as_str());
        let mut default_clip = None;
        for clip in &rig.clips {
            let animation = ctx.assets.get::<AnimationAsset>(&clip.asset)?;

            let joints = match clip.joint_track {
                Some(index) => {
                    let texture = track_texture(&animation, &clip.asset, index, true);
                    Some(Self::upload_track_texture(
                        &mut self.joint_textures,
                        ctx,
                        &clip.asset,
                        index,
                        "joints",
                        texture,
                    )?)
                },
                None => None,
            };
            let weights = match clip.weight_track {
                Some(index) => {
                    let texture = track_texture(&animation, &clip.asset, index, false);
                    Some(Self::upload_track_texture(
                        &mut self.weight_textures,
                        ctx,
                        &clip.asset,
                        index,
                        "weights",
                        texture,
                    )?)
                },
                None => None,
            };

            let clip_id = animations.register_clip(AnimationClip::new(
                clip.name.to_string(),
                rig_id.clone(),
                joints,
                weights,
                clip.frames,
                clip.fps,
            ));
            default_clip.get_or_insert(clip_id);
        }

        Ok(RigGpu {
            geometry,
            material,
            morph,
            stages: rig.stages,
            default_clip,
        })
    }

    /// Resolve a texture asset to its uploaded binding, uploading it at most once.
    pub(crate) fn texture<'s>(
        &'s mut self,
        ctx: &mut SceneUploadContext<'_>,
        name: &str,
    ) -> Result<&'s TextureBinding, UploadError> {
        if !self.textures.contains_key(name) {
            let texture = ctx.assets.get::<TextureAsset>(name)?;
            let binding = ctx.upload.upload_texture(name, &texture)?;
            self.textures.insert(name.to_string(), binding);
        }

        Ok(self.textures.get(name).expect("texture was just inserted"))
    }

    /// Build a `PBRMaterial` from a mesh's material description.
    ///
    /// Missing texture slots fall back to the bindless placeholders, so an asset
    /// with an incomplete material still renders.
    fn material(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        material: &StaticMeshMaterial,
    ) -> Result<PBRMaterial, UploadError> {
        let default_sampler = ctx.upload.bindless().get_default_sampler();

        let (diffuse_tx, diffuse_sp) = match &material.diffuse_texture_name {
            Some(name) => {
                let binding = self.texture(ctx, name)?;
                (binding.handle, binding.sampler)
            },
            None => (ctx.upload.bindless().get_white_texture(), default_sampler),
        };

        let (normal_tx, normal_sp) = match &material.normal_texture_name {
            Some(name) => {
                let binding = self.texture(ctx, name)?;
                (binding.handle, binding.sampler)
            },
            None => (ctx.upload.bindless().get_default_bump_texture(), default_sampler),
        };

        let (mrao_tx, mrao_sp) = match &material.mrao_texture_name {
            Some(name) => {
                let binding = self.texture(ctx, name)?;
                (binding.handle, binding.sampler)
            },
            None => (ctx.upload.bindless().get_default_mrao_texture(), default_sampler),
        };

        Ok(PBRMaterial::new(
            diffuse_tx,
            normal_tx,
            mrao_tx,
            diffuse_sp,
            normal_sp,
            mrao_sp,
        ))
    }

    /// Upload a static mesh asset, resolving its material. Cached by name.
    fn static_mesh(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        name: &str,
    ) -> Result<Arc<StaticMesh>, UploadError> {
        if let Some(cached) = self.static_meshes.get(name) {
            return Ok(cached.clone());
        }

        let mesh = ctx.assets.get::<StaticMeshAsset>(name)?;
        let geometry = mesh.upload(name, &mut ctx.upload)?;
        let material = self.material(ctx, &mesh.material)?;
        let uploaded = Arc::new(StaticMesh::new(geometry, material));
        self.static_meshes.insert(name.to_string(), uploaded.clone());
        Ok(uploaded)
    }

    /// Upload a skinned mesh's rest pose and skinning attributes. Cached by name.
    fn skinned_mesh(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        name: &str,
    ) -> Result<Arc<GpuSkinnedMesh>, UploadError> {
        if let Some(cached) = self.skinned_geometry.get(name) {
            return Ok(cached.clone());
        }

        let mesh = ctx.assets.get::<DeformableMeshAsset>(name)?;
        let uploaded = Arc::new(mesh.upload(name, &mut ctx.upload)?);
        self.skinned_geometry.insert(name.to_string(), uploaded.clone());
        Ok(uploaded)
    }

    /// Upload one baked track texture, cached by `(asset, track index)`.
    fn upload_track_texture(
        cache: &mut HashMap<(String, usize), SampledTextureHandle>,
        ctx: &mut SceneUploadContext<'_>,
        asset_name: &str,
        index: usize,
        kind: &str,
        texture: &TextureAsset,
    ) -> Result<SampledTextureHandle, UploadError> {
        let key = (asset_name.to_string(), index);
        if let Some(cached) = cache.get(&key) {
            return Ok(*cached);
        }

        let label = format!("{asset_name}.{kind}{index}");
        let handle = ctx.upload.upload_texture(&label, texture)?.handle;
        cache.insert(key, handle);
        Ok(handle)
    }

    /// Upload a morph target asset's layout, deltas and base weights.
    ///
    /// Cached by asset name: a target shared by several instances of the same
    /// mesh is uploaded once.
    fn upload_morph_target(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        name: &str,
    ) -> Result<Arc<GpuMorphTargets>, UploadError> {
        if let Some(cached) = self.morph_targets.get(name) {
            return Ok(cached.clone());
        }

        let target = ctx.assets.get::<VertexMorphTargetAsset>(name)?;
        let uploaded = Arc::new(target.upload(name, &mut ctx.upload)?);
        self.morph_targets.insert(name.to_string(), uploaded.clone());
        Ok(uploaded)
    }

    /// Create one instanced draw covering `world_matrices` of a static mesh.
    fn static_batch(
        &mut self,
        ctx: &mut SceneUploadContext<'_>,
        name: &str,
        world_matrices: &[[[f32; 4]; 4]],
    ) -> Result<StaticMeshBatch, UploadError> {
        let mesh = self.static_mesh(ctx, name)?;
        StaticMeshBatch::new(
            ctx.upload.device(),
            ctx.upload.queue(),
            mesh,
            world_matrices,
        )
    }
}

impl Default for GpuAssetStore {
    fn default() -> Self { Self::new() }
}

/// Borrow the texture of one planned track.
///
/// `joints` selects the expected track kind; a mismatch is a plan/database
/// mismatch (a caller bug), not asset data, because the planner validated it.
fn track_texture<'a>(
    animation: &'a AnimationAsset,
    asset_name: &str,
    index: usize,
    joints: bool,
) -> &'a TextureAsset {
    let track = animation.tracks.get(index).unwrap_or_else(|| {
        panic!(
            "animation asset '{asset_name}' has no track {index}; the plan must be executed against the database it was planned from"
        )
    });

    if joints {
        assert!(
            matches!(track, BakedTrack::Joints { .. }),
            "track {index} of animation asset '{asset_name}' is not a joint track"
        );
    } else {
        assert!(
            matches!(track, BakedTrack::MorphWeights { .. }),
            "track {index} of animation asset '{asset_name}' is not a weight track"
        );
    }

    track.texture()
}

/// Everything the upload phase needs besides the asset data itself.
///
/// Note: Bind groups are renderer resources, and are not created in asset
/// upload procedures.
pub struct SceneUploadContext<'a> {
    pub upload: UploadContext<'a>,
    pub assets: &'a AssetDatabase,
}

impl<'a> SceneUploadContext<'a> {
    pub fn new(
        upload: UploadContext<'a>,
        assets: &'a AssetDatabase,
    ) -> Self {
        Self {
            upload,
            assets,
        }
    }
}
