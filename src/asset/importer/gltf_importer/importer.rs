//! glTF import entry point and executor.
//!
//! Decisions live in [`super::plan::ImportPlan`]: which subassets exist, what
//! they are called, and which skin / material / track each one binds. This
//! module loads the document once, asks for the plan, and then turns the plan
//! into queued assets without making any decision of its own.
//!
//! The importer is split by responsibility:
//! - [`super::plan`]: every import decision (pure),
//! - [`super::naming`]: subasset identity,
//! - [`super::primitive`]: geometry streams and material slots,
//! - [`super::scene`]: scenes, skins and their node arenas,
//! - [`super::texture`]: textures, samplers and MRAO,
//! - [`super::animation`]: baking animation curves into joint-matrix textures.

use std::path::Path;

use crate::asset::{
    asset_types::{animation_asset::AnimationAsset, Asset, AssetMetadata, ConcreteAssetType},
    error::ImportError,
    importer::{AssetImporter, ImporterContext, gltf_importer::{
        animation::{animation_duration, bake_joint_track, bake_weight_track, clip_frame_count, BAKE_FPS},
        common::GltfImportError,
        naming::SubAssetRef,
        plan::ImportPlan,
        primitive, scene, texture,
    }},
};

/// glTF importer class.
pub struct GltfImporter {
    /// The glTF file this importer reads from.
    path: Box<Path>,
}

/// The glTF document together with the decoded buffers and images.
///
/// Loading is the only part of an import that touches the file; the plan is
/// built from `document` alone, execution reads `buffers` / `images`.
pub(super) struct GltfSource {
    pub document: gltf::Document,
    pub buffers: Vec<gltf::buffer::Data>,
    pub images: Vec<gltf::image::Data>,
}

impl GltfSource {
    fn load(path: &Path) -> Result<Self, GltfImportError> {
        let (document, buffers, images) = gltf::import(path)
            .map_err(|source| GltfImportError::Read { path: path.to_path_buf(), source })?;
        Ok(Self { document, buffers, images })
    }

    /// Decoded format of every image, in document order.
    ///
    /// The planner needs this because a texture's color space is only meaningful
    /// for 8-bit RGBA sources; it never reads the pixels.
    fn image_formats(&self) -> Vec<gltf::image::Format> {
        self.images.iter().map(|image| image.format).collect()
    }
}

impl AssetImporter for GltfImporter {
    const IMPORTER_ID: &'static str = "gltf";
    /// 4: imports skins, skinned primitives and baked animations.
    /// 5: recomputes missing vertex normals from the triangle winding.
    /// 6: wrapping around for animation texture
    /// 7: morph target assets, and a clip `source` shared by both tracks.
    /// 8: `DeformableMeshAsset.skinning` is optional. Morph-only meshes store
    ///    `None` instead of an empty sentinel stream.
    /// 9: one glTF animation bakes into one `AnimationAsset` holding every
    ///    track it drives, replacing the split skeletal / morph-weight assets.
    /// 10: import decisions moved to `ImportPlan`; textures are keyed by color
    ///    space (`.tex_{i}` sRGB, `.texl_{i}` linear).
    /// 11: (vertex-attribute line) one column per attribute, and the vertex
    ///    wrapper structs are removed.
    /// 12: merge of both lines: the plan-based import now produces columnar
    ///    `StaticMeshAsset`s.
    const IMPORTER_VERSION: u32 = 12;

    fn import(self, context: &mut ImporterContext) -> Result<(), ImportError> {
        if !self.path.is_file() {
            return Err(Box::new(GltfImportError::SourceNotAFile(self.path.to_path_buf())));
        }
        context.record_source(&self.path);

        let source = GltfSource::load(&self.path)?;
        let plan = ImportPlan::from_document(
            &source.document,
            &self.path,
            &source.image_formats(),
        )?;
        plan.log();
        execute(&plan, &source, context)?;
        Ok(())
    }
}

impl GltfImporter {
    pub fn new(path: impl AsRef<std::path::Path>) -> Self {
        Self { path: path.as_ref().into() }
    }
}

/// Turn a plan into queued assets.
///
/// Every stage is strict and performs no graceful degradation as all
/// degradation decisions were made by the plan, so an error here is a real
/// asset or data error.
pub(super) fn execute(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    import_meshes(plan, source, context)?;
    import_textures(plan, source, context)?;
    import_mraos(plan, source, context)?;
    import_scenes(plan, source, context)?;
    import_skins(plan, source, context)?;
    import_animations(plan, source, context)?;
    Ok(())
}

fn import_meshes(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    let document = &source.document;

    for planned_mesh in &plan.meshes {
        let mesh = document.meshes().nth(planned_mesh.index)
            .ok_or(GltfImportError::IndexOutOfRange(planned_mesh.index))?;

        for planned in &planned_mesh.primitives {
            let primitive = mesh.primitives().nth(planned.primitive)
                .ok_or(GltfImportError::IndexOutOfRange(planned.primitive))?;

            // The rest pose is the static variant and/or the deformable mesh's
            // geometry, so it is built once and shared when both are planned.
            let restpose = primitive::build_static_primitive(&primitive, &source.buffers, &planned.material)?;

            if let (Some(static_asset), false) = (&planned.static_variant, planned.deformable.is_some()) {
                queue_asset(context, static_asset, restpose);
                continue;
            }
            if let Some(static_asset) = &planned.static_variant {
                queue_asset(context, static_asset, restpose.clone());
            }

            let Some(deformable) = &planned.deformable else { continue };
            if let Some(morph) = &deformable.morph {
                let targets = primitive::build_morph_targets(
                    &primitive,
                    &source.buffers,
                    &deformable.asset.name,
                    morph,
                )?;
                queue_asset(context, &morph.asset, targets);
            }

            let mesh_asset = primitive::build_deformable_primitive(
                &primitive,
                &source.buffers,
                deformable.skin.as_ref().map(|skin| skin.name.as_str()),
                deformable.morph.as_ref().map(|morph| morph.asset.name.as_str()),
                planned.skin_attributes,
                restpose,
            )?;
            queue_asset(context, &deformable.asset, mesh_asset);
        }
    }

    Ok(())
}

fn import_textures(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    for planned in &plan.textures {
        let texture = source.document.textures().nth(planned.index)
            .ok_or(GltfImportError::IndexOutOfRange(planned.index))?;
        let asset = texture::build_texture(&texture, &source.images, planned.color_space)?;
        queue_asset(context, &planned.asset, asset);
    }

    Ok(())
}

fn import_mraos(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    for planned in &plan.mraos {
        let asset = texture::build_mrao_texture(&source.document, &source.images, planned.key)?;
        queue_asset(context, &planned.asset, asset);
    }

    Ok(())
}

fn import_scenes(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    for planned in &plan.scenes {
        let asset = scene::build_scene_asset(&source.document, planned)?;
        queue_asset(context, &planned.asset, asset);
    }

    Ok(())
}

fn import_skins(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    let document = &source.document;

    for planned in &plan.skins {
        let skin = document.skins().nth(planned.index)
            .ok_or(GltfImportError::IndexOutOfRange(planned.index))?;
        let planned_scene = plan.scenes.iter()
            .find(|scene| scene.index == planned.scene)
            .ok_or(GltfImportError::IndexOutOfRange(planned.scene))?;

        let asset = scene::build_skin_asset(&skin, planned, &planned_scene.asset.name, &source.buffers)?;
        queue_asset(context, &planned.asset, asset);
    }

    Ok(())
}

fn import_animations(
    plan: &ImportPlan,
    source: &GltfSource,
    context: &mut ImporterContext,
) -> Result<(), GltfImportError> {
    let document = &source.document;

    for planned in &plan.animations {
        let animation = document.animations().nth(planned.index)
            .ok_or(GltfImportError::IndexOutOfRange(planned.index))?;

        // Every track of this clip is baked from the same duration, so they all
        // produce the same frame count.
        let duration = animation_duration(&animation, &source.buffers);
        let mut tracks = Vec::new();

        if let Some(joint) = &planned.joint {
            let skin = document.skins().nth(joint.skin_index)
                .ok_or(GltfImportError::IndexOutOfRange(joint.skin_index))?;
            let inverse_bind_matrices = scene::read_inverse_bind_matrices(&skin, &source.buffers)?;

            tracks.push(bake_joint_track(
                document,
                &source.buffers,
                &animation,
                &skin,
                &inverse_bind_matrices,
                joint.mesh_node,
                joint.skin.name.clone(),
                duration,
                BAKE_FPS,
            )?);
        }

        for weight in &planned.weights {
            let channel = animation.channels().nth(weight.channel)
                .ok_or(GltfImportError::IndexOutOfRange(weight.channel))?;

            tracks.push(bake_weight_track(
                &channel,
                &source.buffers,
                weight.target_count,
                duration,
                BAKE_FPS,
                weight.mesh_asset.name.clone(),
                weight.target_asset.name.clone(),
            )?);
        }

        queue_asset(context, &planned.asset, AnimationAsset {
            source: planned.source.clone(),
            tracks,
            frames: clip_frame_count(duration),
            fps: BAKE_FPS,
        });
    }

    Ok(())
}

/// Register a produced asset into the importer's batch.
fn queue_asset<T: ConcreteAssetType>(
    context: &mut ImporterContext,
    subasset: &SubAssetRef,
    payload: T,
) {
    context.queue(Asset::new(
        AssetMetadata::new(
            subasset.name.clone(),
            Some(subasset.path.clone().into_boxed_path()),
        ),
        payload,
    ));
}
