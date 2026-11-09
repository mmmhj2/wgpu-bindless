//! Pure import decisions for one glTF document.
//!
//! [`ImportPlan`] answers every question the glTF importer has to decide about
//! its output, before a single asset is built:
//!
//! - which subassets exist (static primitive, deformable primitive, morph
//!   target, skin, scene, texture, MRAO, animation),
//! - what each one is called and where its container goes,
//! - which skin a deformable mesh is bound to,
//! - which material slots a primitive references,
//! - which baked tracks an animation carries,
//! - and every degradation applied along the way ([`ImportNote`]).
//!
//! The module is deliberately independent of pixel data, of the importer
//! context, and of the filesystem: it reads the glTF document structure, the
//! decoded *format* of each image, and the source path. Execution lives in
//! [`super::importer::execute`] and only turns the plan into queued assets.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::asset::importer::ColorSpace;
use crate::asset::importer::gltf_importer::common::ImportDegradationError;
use crate::asset::importer::gltf_importer::plan_builder::PlanBuilder;

use super::common::{GltfImportError};
use super::naming::{MraoKey, SubAssetRef};

/// Everything one glTF import is going to produce, decided up front.
///
/// The name-bearing fields are owned so the plan can outlive the borrow of the
/// document and be asserted in tests without touching the filesystem.
#[derive(Debug, PartialEq)]
pub(super) struct ImportPlan {
    /// Source glTF file the plan was built from.
    pub source: PathBuf,
    /// One entry per glTF mesh, in document order.
    pub meshes: Vec<PlannedMesh>,
    /// Renderer textures to import, first-seen order.
    pub textures: Vec<PlannedTexture>,
    /// Combined MRAO textures to build, first-seen order.
    pub mraos: Vec<PlannedMrao>,
    /// Scenes to preserve as node arenas, in document order.
    pub scenes: Vec<PlannedScene>,
    /// Skins to import, ascending skin index.
    pub skins: Vec<PlannedSkin>,
    /// Animations to bake, in document order. Animations that drive nothing are
    /// absent here and reported as a note.
    pub animations: Vec<PlannedAnimation>,
    /// Every degradation applied while planning.
    pub notes: Vec<ImportDegradationError>,
}

impl ImportPlan {
    /// Build the full plan for `document`.
    ///
    /// Fails only on malformed input that cannot be expressed as assets
    /// (external resources, invalid indices, a scene-less skin joint, an invalid
    /// source file name). Data-level problems that only degrade the result are
    /// recorded in [`ImportPlan::notes`].
    ///
    /// `image_formats` is the decoded format of every glTF image, in document
    /// order. Only the format is read: the color space of a texture asset is
    /// normalized through it, because 8-bit RGBA is the only source that can be
    /// stored as sRGB.
    pub(super) fn from_document(
        document: &gltf::Document,
        source: &Path,
        image_formats: &[gltf::image::Format],
    ) -> Result<Self, GltfImportError> {
        reject_external_resources(document)?;

        let arenas = scene_arenas(document)?;
        let mut placement = Placement::resolve(document, &arenas)?;
        let mut builder = PlanBuilder {
            document,
            source,
            image_formats,
            notes: std::mem::take(&mut placement.notes),
            textures: Vec::new(),
            mraos: Vec::new(),
            warned_materials: HashSet::new(),
        };

        let meshes = builder.plan_meshes(&placement)?;
        let scenes = builder.plan_scenes(&meshes, &arenas)?;
        let skins = builder.plan_skins(&placement, &arenas)?;
        let animations = builder.plan_animations(&placement, &meshes, &skins)?;

        let plan = ImportPlan {
            source: source.to_path_buf(),
            meshes,
            textures: builder.textures,
            mraos: builder.mraos,
            scenes,
            skins,
            animations,
            notes: builder.notes,
        };
        debug_assert_unique_names(&plan);
        Ok(plan)
    }

    /// Log the plan summary and every note.
    ///
    /// Notes are warnings: each one means the produced assets deviate from the
    /// source document in a documented way.
    pub(super) fn log(&self) {
        log::info!(
            "glTF '{}': {} mesh(es), {} texture(s), {} MRAO texture(s), {} scene(s), {} skin(s), {} animation(s), {} note(s)",
            self.source.display(),
            self.meshes.len(),
            self.textures.len(),
            self.mraos.len(),
            self.scenes.len(),
            self.skins.len(),
            self.animations.len(),
            self.notes.len(),
        );
        for note in &self.notes {
            log::warn!("{note}");
        }
    }
}

/// One glTF mesh and the variants planned for its primitives.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedMesh {
    pub index: usize,
    /// Skin this mesh's deformable variants bind to, if any.
    ///
    /// `Some` does not mean every primitive uses it: a primitive without
    /// `JOINTS_0` / `WEIGHTS_0` stays static.
    pub bound_skin: Option<usize>,
    /// Whether the mesh is also placed on at least one skinless node, which
    /// requires a static variant in addition to the deformable one.
    pub has_skinless_placement: bool,
    pub primitives: Vec<PlannedPrimitive>,
}

/// The skinning attributes of one glTF primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SkinAttributes {
    /// Neither `JOINTS_0` nor `WEIGHTS_0` is present.
    None,
    /// Both are present, so the primitive can be skinned.
    Complete,
    /// Only one of them is present. Such a primitive cannot be skinned and is
    /// reported as an error if it is reached through a deformable asset.
    Partial,
}

impl SkinAttributes {
    pub(super) fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }
}

/// One glTF primitive and the renderer assets planned for it.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedPrimitive {
    pub mesh: usize,
    pub primitive: usize,
    pub skin_attributes: SkinAttributes,
    pub material: PlannedMaterial,
    /// Static variant (`.prim_{mesh}_{prim}`), present when the primitive is
    /// referenced as a static mesh.
    pub static_variant: Option<SubAssetRef>,
    /// Deformable variant (`.skpr_{mesh}_{prim}`), present when the primitive is
    /// driven by a skin and/or morph targets.
    pub deformable: Option<PlannedDeformable>,
}

impl PlannedPrimitive {
    /// The asset a scene node references for this primitive.
    ///
    /// A node carrying a skin uses the deformable variant when the primitive has
    /// complete skinning attributes; a primitive with morph targets is always
    /// deformable. Everything else references the static variant.
    pub(super) fn variant_for(&self, node_has_skin: bool) -> &SubAssetRef {
        if let Some(deformable) = &self.deformable {
            if deformable.morph.is_some()
                || (node_has_skin && self.skin_attributes.is_complete())
            {
                return &deformable.asset;
            }
        }
        self.static_variant
            .as_ref()
            .expect("plan invariant: every primitive has a variant")
    }
}

/// A deformable primitive, with the skin and morph target it consumes.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedDeformable {
    pub asset: SubAssetRef,
    /// Skin this mesh is bound to. `None` for a morph-only primitive.
    pub skin: Option<SubAssetRef>,
    pub morph: Option<PlannedMorphTarget>,
}

/// One primitive's morph target asset.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedMorphTarget {
    pub asset: SubAssetRef,
    /// Number of targets that will be imported (`min(declared, MAX_MORPH_TARGETS)`).
    pub target_count: usize,
    /// `mesh.weights` of the source, already truncated and zero-padded to
    /// [`PlannedMorphTarget::target_count`].
    pub base_weights: Option<Vec<f32>>,
}

/// The material slots a primitive binds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct PlannedMaterial {
    pub diffuse: Option<SubAssetRef>,
    pub normal: Option<SubAssetRef>,
    pub mrao: Option<SubAssetRef>,
}

/// One glTF texture imported in one color space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PlannedTexture {
    pub index: usize,
    pub color_space: ColorSpace,
    pub asset: SubAssetRef,
}

/// One combined MRAO texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PlannedMrao {
    pub key: MraoKey,
    pub asset: SubAssetRef,
}

/// One glTF scene preserved as a node arena.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedScene {
    pub index: usize,
    pub asset: SubAssetRef,
    /// Nodes in arena order (BFS from the scene roots).
    pub nodes: Vec<PlannedSceneNode>,
    /// Arena indices of the scene roots.
    pub roots: Vec<u32>,
}

/// One node of a planned scene arena.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedSceneNode {
    /// Index of the node in the glTF document.
    pub gltf_index: usize,
    /// Subasset name of every primitive of the node's mesh, in primitive order.
    pub primitive_refs: Vec<String>,
    /// Child arena indices.
    pub children: Vec<u32>,
}

/// One glTF skin import.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedSkin {
    pub index: usize,
    /// Scene that owns this skin's node arena.
    pub scene: usize,
    /// Node carrying the skinned mesh; baked joint matrices are relative to its
    /// rest world transform.
    pub node: usize,
    pub asset: SubAssetRef,
    /// Arena index of every joint in the owning scene, in glTF joint order.
    pub joints: Vec<u32>,
}

/// One glTF animation baked into one asset.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedAnimation {
    pub index: usize,
    /// Scene the clip `source` is scoped to.
    pub scene: usize,
    pub asset: SubAssetRef,
    /// Clip identity, `scene{scene}/anim{animation}`.
    pub source: String,
    /// Joint track, when the animation drives a skin that is actually imported.
    pub joint: Option<PlannedJointTrack>,
    /// One weight track per morphing primitive of every animated mesh.
    pub weights: Vec<PlannedWeightTrack>,
}

/// The joint track of one animation.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedJointTrack {
    pub skin: SubAssetRef,
    pub skin_index: usize,
    /// Node whose rest world transform is removed from every joint matrix.
    pub mesh_node: usize,
}

/// One morph-weight track of one animation.
#[derive(Debug, PartialEq)]
pub(super) struct PlannedWeightTrack {
    /// Index of the weights channel in `animation.channels()`.
    pub channel: usize,
    pub mesh: usize,
    pub primitive: usize,
    /// Deformable mesh asset the track drives.
    pub mesh_asset: SubAssetRef,
    /// Morph target asset of that mesh.
    pub target_asset: SubAssetRef,
    /// Channel count the track is baked for.
    pub target_count: usize,
}

/// Reject glTF files whose buffers or images live outside the file.
///
/// The importer only accepts self-contained sources, so this is checked before
/// any asset is planned.
fn reject_external_resources(document: &gltf::Document) -> Result<(), GltfImportError> {
    for buffer in document.buffers() {
        if let gltf::buffer::Source::Uri(uri) = buffer.source() {
            // Allow embedded Base64 data in URI
            if !uri.starts_with("data") {
                return Err(GltfImportError::UnsupportedFeature("external resource"));
            }
        }
    }
    for image in document.images() {
        if let gltf::image::Source::Uri { uri, mime_type: _ } = image.source() {
            if !uri.starts_with("data") {
                return Err(GltfImportError::UnsupportedFeature("external resource"));
            }
        }
    }
    Ok(())
}

/// Whether a primitive has any morph target.
pub(super) fn has_morph_targets(primitive: &gltf::Primitive) -> bool {
    primitive.morph_targets().len() > 0
}

/// One scene node that carries a skin.
#[derive(Debug, Clone, Copy)]
pub(super) struct SkinUsage {
    pub skin: usize,
    pub scene: usize,
    pub node: usize,
    pub mesh: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MeshPlacement {
    pub bound_skin: Option<usize>,
    pub has_skinless_placement: bool,
}

/// Deterministic answer to "where is this skin / mesh used?".
///
/// Traversal order is scene index, then node BFS order within the scene, so every
/// choice below (first usage, lowest bound skin) is independent of hash order.
#[derive(Debug, Default)]
pub(super) struct Placement {
    pub usages: Vec<SkinUsage>,
    /// Skin index -> indices into [`Placement::usages`].
    pub usages_by_skin: Vec<Vec<usize>>,
    pub meshes: Vec<MeshPlacement>,
    /// glTF node -> first scene that reaches it.
    pub scene_of_node: HashMap<usize, usize>,
    pub notes: Vec<ImportDegradationError>,
}

impl Placement {
    pub(super) fn resolve(document: &gltf::Document, arenas: &[SceneArena]) -> Result<Self, GltfImportError> {
        let mut placement = Placement {
            usages_by_skin: vec![Vec::new(); document.skins().len()],
            meshes: vec![MeshPlacement::default(); document.meshes().len()],
            ..Self::default()
        };

        for arena in arenas {
            for &node_index in &arena.order {
                placement.scene_of_node.entry(node_index).or_insert(arena.index);
                let node = document.nodes().nth(node_index)
                    .ok_or(GltfImportError::IndexOutOfRange(node_index))?;
                let Some(mesh) = node.mesh() else { continue };

                match node.skin() {
                    Some(skin) => {
                        let usage = SkinUsage {
                            skin: skin.index(),
                            scene: arena.index,
                            node: node_index,
                            mesh: mesh.index(),
                        };
                        placement.usages_by_skin[skin.index()].push(placement.usages.len());
                        placement.usages.push(usage);
                    }
                    None => {
                        if let Some(entry) = placement.meshes.get_mut(mesh.index()) {
                            entry.has_skinless_placement = true;
                        }
                    }
                }
            }
        }

        for usage in &placement.usages {
            let entry = &mut placement.meshes[usage.mesh];
            entry.bound_skin = Some(entry.bound_skin.map_or(usage.skin, |bound| bound.min(usage.skin)));
        }

        placement.collect_notes(document);
        Ok(placement)
    }

    pub(super) fn mesh(&self, index: usize) -> MeshPlacement {
        self.meshes.get(index).copied().unwrap_or_default()
    }

    pub(super) fn first_usage(&self, skin: usize) -> Option<SkinUsage> {
        self.usages_by_skin
            .get(skin)
            .and_then(|indices| indices.first())
            .map(|index| self.usages[*index])
    }

    pub(super) fn scene_of_node(&self, node: usize) -> Option<usize> {
        self.scene_of_node.get(&node).copied()
    }

    pub(super) fn collect_notes(&mut self, document: &gltf::Document) {
        // A mesh bound to more than one skin keeps the lowest skin index.
        for (mesh_index, placement) in self.meshes.iter().enumerate() {
            let Some(bound) = placement.bound_skin else { continue };
            let mut skins: Vec<usize> = self.usages.iter()
                .filter(|usage| usage.mesh == mesh_index)
                .map(|usage| usage.skin)
                .collect();
            skins.sort_unstable();
            skins.dedup();
            if skins.len() > 1 {
                let ignored = skins.into_iter().filter(|skin| *skin != bound).collect();
                self.notes.push(ImportDegradationError::MultipleSkinsForMesh { mesh: mesh_index, bound, ignored });
            }
        }

        // A skin used more than once cannot express both placements in one bake.
        for (skin_index, usage_indices) in self.usages_by_skin.iter().enumerate() {
            let Some(first_index) = usage_indices.first() else { continue };
            let first = self.usages[*first_index];
            let nodes: HashSet<usize> = usage_indices.iter().map(|index| self.usages[*index].node).collect();
            let scenes: HashSet<usize> = usage_indices.iter().map(|index| self.usages[*index].scene).collect();
            if nodes.len() > 1 {
                self.notes.push(ImportDegradationError::SkinUsedByMultipleNodes { skin: skin_index, node: first.node });
            }
            if scenes.len() > 1 {
                self.notes.push(ImportDegradationError::SkinUsedAcrossScenes { skin: skin_index, scene: first.scene });
            }
        }

        // A morph mesh placed both skinned and skinless reuses the skinned asset.
        for (mesh_index, placement) in self.meshes.iter().enumerate() {
            if placement.bound_skin.is_none() || !placement.has_skinless_placement {
                continue;
            }
            let Some(mesh) = document.meshes().nth(mesh_index) else { continue };
            if mesh.primitives().any(|primitive| has_morph_targets(&primitive)) {
                self.notes.push(ImportDegradationError::SkinlessPlacementFollowsSkin { mesh: mesh_index });
            }
        }

        // Node-level morph weights cannot be expressed per instance.
        for mesh in document.meshes() {
            if !mesh.primitives().any(|primitive| has_morph_targets(&primitive)) {
                continue;
            }
            let mesh_weights = mesh.weights();
            for node in document.nodes() {
                let (Some(node_weights), Some(node_mesh)) = (node.weights(), node.mesh()) else { continue };
                if node_mesh.index() != mesh.index() {
                    continue;
                }
                if mesh_weights != Some(node_weights) {
                    self.notes.push(ImportDegradationError::NodeWeightOverride { mesh: mesh.index(), node: node.index() });
                }
            }
        }
    }
}

/// The node arena of one scene.
#[derive(Debug)]
pub(super) struct SceneArena {
    pub index: usize,
    /// glTF node indices in arena order (BFS, roots first).
    pub order: Vec<usize>,
    /// glTF node -> arena index.
    pub index_of: HashMap<usize, u32>,
    /// Arena indices of the scene roots.
    pub roots: Vec<u32>,
}

/// Assign an arena index to every node reachable from each scene's roots.
///
/// BFS keeps the order deterministic and roots first. The scene importer emits
/// nodes in this order and skins address joints through it.
fn scene_arenas(document: &gltf::Document) -> Result<Vec<SceneArena>, GltfImportError> {
    let mut arenas = Vec::with_capacity(document.scenes().len());

    for scene in document.scenes() {
        let mut order = Vec::<usize>::new();
        let mut index_of = HashMap::<usize, u32>::new();
        let mut queue: std::collections::VecDeque<usize> =
            scene.nodes().map(|node| node.index()).collect();

        while let Some(node_index) = queue.pop_front() {
            if index_of.contains_key(&node_index) {
                continue;
            }
            let node = document.nodes().nth(node_index)
                .ok_or(GltfImportError::IndexOutOfRange(node_index))?;
            index_of.insert(node_index, order.len() as u32);
            order.push(node_index);
            queue.extend(node.children().map(|child| child.index()));
        }

        let roots = scene.nodes()
            .map(|node| index_of.get(&node.index()).copied()
                .ok_or(GltfImportError::IndexOutOfRange(node.index())))
            .collect::<Result<Vec<_>, _>>()?;

        arenas.push(SceneArena { index: scene.index(), order, index_of, roots });
    }

    Ok(arenas)
}

/// What one animation drives, before any track is planned.
#[derive(Debug, Default)]
pub(super) struct AnimationClassification {
    /// Skins whose joints the transform channels animate, ascending index.
    pub skins: Vec<usize>,
    pub weight_channels: Vec<WeightChannel>,
    /// First scene that can reach a node carrying a morph weights channel.
    pub weight_scene: Option<usize>,
}

/// One morph-weights channel of an animation.
#[derive(Debug)]
pub(super) struct WeightChannel {
    /// Index in `animation.channels()`.
    pub channel: usize,
    pub mesh: usize,
    pub node: usize,
}

/// Every produced subasset name must be unique.
fn debug_assert_unique_names(plan: &ImportPlan) {
    let mut names = HashSet::new();
    let mut push = |name: &str| {
        debug_assert!(names.insert(name.to_string()), "duplicate subasset name '{name}'");
    };

    for mesh in &plan.meshes {
        for primitive in &mesh.primitives {
            if let Some(asset) = &primitive.static_variant {
                push(&asset.name);
            }
            if let Some(deformable) = &primitive.deformable {
                push(&deformable.asset.name);
                if let Some(morph) = &deformable.morph {
                    push(&morph.asset.name);
                }
            }
        }
    }
    for texture in &plan.textures {
        push(&texture.asset.name);
    }
    for mrao in &plan.mraos {
        push(&mrao.asset.name);
    }
    for scene in &plan.scenes {
        push(&scene.asset.name);
    }
    for skin in &plan.skins {
        push(&skin.asset.name);
    }
    for animation in &plan.animations {
        push(&animation.asset.name);
    }
}
