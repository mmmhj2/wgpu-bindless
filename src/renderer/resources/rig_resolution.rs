//! Pure resolution of one deformable rig.
//!
//! This module decides everything about a rig that can be decided from the
//! asset database alone: which vertex-deformation stages run, which morph
//! target and skin it consumes, which baked tracks of which animation assets
//! form its clips, and every degradation along the way. It never touches `wgpu`
//! and needs no device.
//!
//! [`GpuAssetStore::execute`] is the only consumer of a [`RigResolution`] and
//! only turns the decisions into GPU resources.
//!
//! [`GpuAssetStore::execute`]: crate::renderer::resources::gpu_asset_store::GpuAssetStore::execute

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use crate::{
    asset::{
        asset_database::AssetDatabase,
        asset_types::{
            AssetKind,
            animation_asset::{
                AnimationAsset, BakedTrack, VertexMorphTargetAsset,
                baked_texture_height, joint_texture_width, weight_texture_width,
            },
            deformable_mesh_asset::DeformableMeshAsset,
            skin_asset::SkinAsset,
        },
        error::AssetError,
    },
    renderer::animation::RigId,
};

/// One vertex-deformation stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigStage {
    /// Reads the rest pose (or the skipped stage's output) and applies morph
    /// target deltas.
    Morph,
    /// Reads the rest pose or the morph output and applies joint matrices.
    Skin,
}

/// Buffer holding the vertex stream the rasterizer reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalBuffer {
    /// Shared rest pose, no per-instance buffers at all.
    Restpose,
    /// Per-instance morph output.
    MorphOut,
    /// Per-instance skin output.
    SkinOut,
}

/// The stage set of one rig, in dispatch order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigStages {
    None,
    Morph,
    Skin,
    MorphThenSkin,
}

impl RigStages {
    /// Stages in dispatch order.
    ///
    /// Morph always runs before skin: when both stages are enabled, the skinning
    /// stage reads the morph output.
    ///
    /// # Examples
    ///
    /// ```
    /// use rust_renderer::renderer::resources::rig_resolution::{RigStage, RigStages};
    ///
    /// assert!(RigStages::None.as_slice().is_empty());
    /// assert_eq!(RigStages::Morph.as_slice(), &[RigStage::Morph]);
    /// assert_eq!(RigStages::Skin.as_slice(), &[RigStage::Skin]);
    /// assert_eq!(
    ///     RigStages::MorphThenSkin.as_slice(),
    ///     &[RigStage::Morph, RigStage::Skin],
    ///     "morph feeds skin, never the other way around",
    /// );
    /// ```
    pub fn as_slice(self) -> &'static [RigStage] {
        match self {
            Self::None => &[],
            Self::Morph => &[RigStage::Morph],
            Self::Skin => &[RigStage::Skin],
            Self::MorphThenSkin => &[RigStage::Morph, RigStage::Skin],
        }
    }

    /// Buffer holding the vertex stream the rasterizer reads.
    pub fn final_buffer(self) -> FinalBuffer {
        match self {
            Self::None => FinalBuffer::Restpose,
            Self::Morph => FinalBuffer::MorphOut,
            Self::Skin | Self::MorphThenSkin => FinalBuffer::SkinOut,
        }
    }

    pub fn contains(self, stage: RigStage) -> bool { self.as_slice().contains(&stage) }

    /// Whether any stage runs at all.
    pub fn is_empty(self) -> bool { matches!(self, Self::None) }

    /// Whether the rig runs the skinning stage.
    pub fn skins(self) -> bool { self.contains(RigStage::Skin) }

    /// Whether the rig runs the morphing stage.
    pub fn morphs(self) -> bool { self.contains(RigStage::Morph) }

    /// Maps the three typed rig facts to the stage set.
    ///
    /// First, the capacity of the asset is determinined:
    /// - `skin.is_some()` means the mesh names a skin asset that exists **and**
    ///   carries per-vertex skinning attributes.
    /// - `morph.is_some()` means the mesh names a morph target that exists and
    ///   has a legal channel count.
    /// - `clip.joint_track` / `clip.weight_track` mean the selected clip
    ///   actually carries a usable track of that kind.
    ///
    /// Then, a rig is attached to the asset with stages determined:
    /// - A rig with both a usable skin and a joint track runs the skin stage.
    /// - A rig with a usable target and a weight track (or non-zero base
    ///   weights) runs the morph stage.
    /// - A rig satisfying both runs both, morph first.
    pub(crate) fn from_inputs(inputs: StageInputs<'_>) -> Self {
        let skin = inputs.skin.is_some()
            && inputs.clips.iter().any(|clip| clip.joint_track.is_some());
        let morph = inputs.morph.is_some()
            && (inputs.morph.is_some_and(|morph| morph.has_base_weights)
                || inputs.clips.iter().any(|clip| clip.weight_track.is_some()));

        match (morph, skin) {
            (false, false) => Self::None,
            (true, false) => Self::Morph,
            (false, true) => Self::Skin,
            (true, true) => Self::MorphThenSkin,
        }
    }
}

/// Inputs of the stage gate.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StageInputs<'a> {
    pub skin: Option<&'a RigSkin>,
    pub morph: Option<&'a RigMorph>,
    pub clips: &'a [ResolvedClip],
}

/// The skin a rig can actually use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigSkin {
    /// Skin asset name.
    pub name: String,
    /// Number of joints, used to validate baked joint-matrix textures.
    pub joints: usize,
}

/// The morph target a rig can actually use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigMorph {
    /// Morph target asset name.
    pub target: String,
    /// Number of morph channels, in `1..=`[`MAX_MORPH_TARGETS`]
    ///
    /// [`MAX_MORPH_TARGETS`]: crate::asset::asset_types::animation_asset::MAX_MORPH_TARGETS
    pub channels: u32,
    /// Whether the target carries static `mesh.weights` that are not all zero.
    pub has_base_weights: bool,
}

/// One clip of a rig, with the exact baked tracks it consumes.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedClip {
    /// Animation asset holding the tracks.
    pub asset: String,
    /// Clip identity, the animation's `source` (e.g. `scene0/anim1`).
    pub name: String,
    /// Unique baked frames, excluding the wrap row.
    pub frames: u32,
    /// Playback rate the frames were baked at.
    pub fps: f32,
    /// Index of the selected joint track in the animation's `tracks`.
    pub joint_track: Option<usize>,
    /// Index of the selected weight track in the animation's `tracks`.
    pub weight_track: Option<usize>,
}

/// Everything the runtime needs to know about one rig.
#[derive(Debug, Clone, PartialEq)]
pub struct RigResolution {
    /// Rig identity: the deformable mesh asset name.
    pub rig: RigId,
    /// Stage set, decided once and immutable at runtime.
    pub stages: RigStages,
    /// Skin the rig can use, if any. 
    /// 
    /// Present does not mean used (see [`RigStages::skins`]).
    pub skin: Option<RigSkin>,
    /// Morph target the rig can use, if any.
    /// 
    /// Present does not mean used (see [`RigStages::morphs`]).
    pub morph: Option<RigMorph>,
    /// Clips of this rig, sorted by `(name, asset)`. The first is the default.
    pub clips: Vec<ResolvedClip>,
    /// Every degradation applied while resolving this rig.
    pub notes: Vec<RigError>,
}

/// One error applied to a rig.
/// 
/// These errors always leads to graceful degradation. But you can panic if you
/// want to be exact.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RigError {
    #[error("the mesh names a skin asset {skin} that is missing or holds another kind")]
    SkinUnavailable {
        skin: String,
        actual: Option<AssetKind>,
    },
    #[error("the mesh names a skin '{skin}' but carries no per-vertex skinning attributes")]
    SkinWithoutSkinningData { skin: String },
    #[error("the mesh names a morph target asset '{target}' that is missing or holds another kind")]
    MorphTargetUnavailable {
        target: String,
        actual: Option<AssetKind>,
    },
    #[error("morph target '{target}' exists but its channel count ({channels}) is out of range")]
    InvalidMorphTarget { target: String, channels: usize },
    #[error("an animation clip '{clip}' cannot be consumed by this rig at all: {issue}")]
    ClipDropped { clip: String, issue: ClipError },
    #[error("one track of an animation clip '{clip}' was dropped: {issue}")]
    TrackDropped {
        clip: String,
        track: TrackKind,
        issue: ClipError,
    },
    #[error("multiple animation assets share one clip identity {clip}, and {dropped_asset} is ignored")]
    DuplicateClip { clip: String, dropped_asset: String },
    #[error("rig ends up with no playable clip and renders its rest pose")]
    NoClips,
}

impl RigError {
    /// Log level the note should be reported at.
    pub fn level(&self) -> log::Level {
        match self {
            Self::DuplicateClip { .. } | Self::NoClips => log::Level::Warn,
            _ => log::Level::Error,
        }
    }
}

/// Which half of a clip a note is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackKind {
    Joints,
    Weights,
}

impl fmt::Display for TrackKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Joints => f.write_str("joints"),
            Self::Weights => f.write_str("weights"),
        }
    }
}

/// Why one clip or track cannot be consumed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ClipError {
    #[error("the baked timeline has no frames")]
    NoFrames,
    #[error("The baked timeline has invalid frame rate {fps}")]
    InvalidFps { fps: f32 },
    #[error("mismatched joint texture width, expected {expected}, got {actual}")]
    JointTextureWidth { expected: u32, actual: u32 },
    #[error("mismatched joint texture height, expected {expected}, got {actual:?}")]
    JointTextureHeight { expected: u32, actual: Option<u32> },
    #[error("mismatched weight texture width, expected {expected}, got {actual}")]
    WeightTextureWidth { expected: u32, actual: u32 },
    #[error("mismatched weight texture height, expected {expected}, got {actual:?}")]
    WeightTextureHeight { expected: u32, actual: Option<u32> },
    #[error("mismatched weight target, expected {expected}, got {actual}")]
    WeightTargetMismatch { expected: String, actual: String },
}

/// One animation asset, indexed for rig matching.
struct CatalogEntry {
    asset: String,
    source: String,
    frames: u32,
    fps: f32,
    joints: Option<JointTrackEntry>,
    weights: Vec<WeightTrackEntry>,
}

struct JointTrackEntry {
    /// Index of the track in the animation's `tracks`.
    index: usize,
    skin: String,
    width: u32,
    height: Option<u32>,
}

struct WeightTrackEntry {
    /// Index of the track in the animation's `tracks`.
    index: usize,
    mesh: String,
    target: String,
    width: u32,
    height: Option<u32>,
}

/// Every animation asset of the database, indexed by what it drives.
///
/// Built once per [`RigResolver`]: the database is immutable, so a later
/// [`RigResolver::resolve`] never rescans it.
struct AnimationCatalog {
    entries: Vec<CatalogEntry>,
    /// Skin name -> entry indices carrying a joint track for it.
    by_skin: HashMap<String, Vec<usize>>,
    /// Mesh asset name -> entry indices carrying a weight track for it.
    by_mesh: HashMap<String, Vec<usize>>,
}

impl AnimationCatalog {
    fn new(assets: &AssetDatabase) -> Self {
        let mut entries = Vec::new();

        for animation in assets.iter::<AnimationAsset>() {
            let mut joints = None;
            let mut weights = Vec::new();
            for (index, track) in animation.tracks.iter().enumerate() {
                match track {
                    BakedTrack::Joints { skin, texture } => {
                        if joints.is_none() {
                            joints = Some(JointTrackEntry {
                                index,
                                skin: skin.as_str().into(),
                                width: texture.dimension.width().get(),
                                height: texture.dimension.height().map(|height| height.get()),
                            });
                        }
                    },
                    BakedTrack::MorphWeights { mesh, target, texture } => {
                        weights.push(WeightTrackEntry {
                            index,
                            mesh: mesh.as_str().into(),
                            target: target.as_str().into(),
                            width: texture.dimension.width().get(),
                            height: texture.dimension.height().map(|height| height.get()),
                        });
                    },
                }
            }

            entries.push(CatalogEntry {
                asset: animation.name().into(),
                source: animation.source.as_str().into(),
                frames: animation.frames,
                fps: animation.fps,
                joints,
                weights,
            });
        }

        // Deterministic order independent of database iteration order.
        entries.sort_by(|a, b| (&a.source, &a.asset).cmp(&(&b.source, &b.asset)));

        let mut by_skin: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_mesh: HashMap<String, Vec<usize>> = HashMap::new();
        for (entry_index, entry) in entries.iter().enumerate() {
            if let Some(joint) = &entry.joints {
                by_skin.entry(joint.skin.clone()).or_default().push(entry_index);
            }
            for weight in &entry.weights {
                by_mesh.entry(weight.mesh.clone()).or_default().push(entry_index);
            }
        }

        Self { entries, by_skin, by_mesh }
    }
}

/// Resolves deformable mesh assets into rig plans.
///
/// The animation catalog is built once in [`Self::new`], so resolving several
/// rigs of one scene scans the animation assets exactly once.
pub struct RigResolver<'a> {
    assets: &'a AssetDatabase,
    catalog: AnimationCatalog,
}

impl<'a> RigResolver<'a> {
    pub fn new(assets: &'a AssetDatabase) -> Self {
        Self { assets, catalog: AnimationCatalog::new(assets) }
    }

    /// Resolve one deformable mesh asset.
    ///
    /// Fails only when the mesh asset itself is missing or not a
    /// [`DeformableMeshAsset`]. Every optional-resource problem degrades the rig
    /// and is reported in [`RigResolution::notes`].
    pub fn resolve(&self, mesh_name: &str) -> Result<RigResolution, AssetError> {
        let mesh = self.assets.get::<DeformableMeshAsset>(mesh_name)?;

        let mut notes = Vec::new();
        let skin = self.resolve_skin(&mesh, &mut notes);
        let morph = self.resolve_morph(&mesh, &mut notes);
        let clips = self.resolve_clips(mesh_name, skin.as_ref(), morph.as_ref(), &mut notes);
        if clips.is_empty() {
            notes.push(RigError::NoClips);
        }

        let stages = RigStages::from_inputs(StageInputs {
            skin: skin.as_ref(),
            morph: morph.as_ref(),
            clips: &clips,
        });

        // The gate only enables a stage whose resources are present.
        debug_assert!(!stages.skins() || skin.is_some());
        debug_assert!(!stages.morphs() || morph.is_some());

        Ok(RigResolution {
            rig: RigId::new(mesh_name),
            stages,
            skin,
            morph,
            clips,
            notes,
        })
    }

    fn resolve_skin(&self, mesh: &DeformableMeshAsset, notes: &mut Vec<RigError>) -> Option<RigSkin> {
        let name = mesh.skin.as_deref()?;

        // A mesh that names a skin but has no per-vertex joint data must not
        // bind a missing buffer. Treat it as a morph-only (or rest-pose) mesh.
        if mesh.skinning.is_none() {
            notes.push(RigError::SkinWithoutSkinningData { skin: name.into() });
            return None;
        }

        match self.assets.get::<SkinAsset>(name) {
            Ok(skin) => Some(RigSkin { name: name.into(), joints: skin.joints.len() }),
            Err(error) => {
                notes.push(RigError::SkinUnavailable {
                    skin: name.into(),
                    actual: actual_kind(&error),
                });
                None
            },
        }
    }

    fn resolve_morph(&self, mesh: &DeformableMeshAsset, notes: &mut Vec<RigError>) -> Option<RigMorph> {
        let name = mesh.morph_target.as_deref()?;

        let target = self.assets.get::<VertexMorphTargetAsset>(name);
        match target {
            Ok(target) => match target.channel_count() {
                Some(channels) => Some(RigMorph {
                    target: name.into(),
                    channels,
                    has_base_weights: target.effective_base_weights().is_some(),
                }),
                None => {
                    notes.push(RigError::InvalidMorphTarget {
                        target: name.into(),
                        channels: target.targets.len(),
                    });
                    None
                },
            },
            Err(error) => {
                notes.push(RigError::MorphTargetUnavailable {
                    target: name.into(),
                    actual: actual_kind(&error),
                });
                None
            },
        }
    }

    /// Select the clips `mesh_name` can play and the exact tracks they consume.
    fn resolve_clips(
        &self,
        mesh_name: &str,
        skin: Option<&RigSkin>,
        morph: Option<&RigMorph>,
        notes: &mut Vec<RigError>,
    ) -> Vec<ResolvedClip> {
        let mut candidates: Vec<usize> = Vec::new();
        if let Some(skin) = skin
            && let Some(indices) = self.catalog.by_skin.get(&skin.name)
        {
            candidates.extend_from_slice(indices);
        }
        if morph.is_some()
            && let Some(indices) = self.catalog.by_mesh.get(mesh_name)
        {
            candidates.extend_from_slice(indices);
        }
        // Entries are sorted by `(source, asset)`, so the sorted indices are the
        // final clip order. Deduplicate entries carrying both kinds of track.
        candidates.sort_unstable();
        candidates.dedup();

        let mut clips: Vec<ResolvedClip> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for entry_index in candidates {
            let entry = &self.catalog.entries[entry_index];

            if entry.frames == 0 {
                notes.push(RigError::ClipDropped {
                    clip: entry.source.to_string(),
                    issue: ClipError::NoFrames,
                });
                continue;
            }
            if !(entry.fps.is_finite() && entry.fps > 0.0) {
                notes.push(RigError::ClipDropped {
                    clip: entry.source.to_string(),
                    issue: ClipError::InvalidFps { fps: entry.fps },
                });
                continue;
            }

            let joint_track = match (skin, &entry.joints) {
                (Some(skin), Some(joint)) if joint.skin == skin.name => {
                    match validate_texture(
                        entry.frames,
                        joint.width,
                        joint.height,
                        joint_texture_width(skin.joints),
                        true,
                    ) {
                        Ok(()) => Some(joint.index),
                        Err(issue) => {
                            notes.push(RigError::TrackDropped {
                                clip: entry.source.to_string(),
                                track: TrackKind::Joints,
                                issue,
                            });
                            None
                        },
                    }
                },
                _ => None,
            };

            let weight_track = match morph {
                Some(morph) => {
                    let matches_mesh =
                        |track: &&WeightTrackEntry| track.mesh == mesh_name;
                    match entry.weights.iter().find(|track| {
                        matches_mesh(track) && track.target == morph.target
                    }) {
                        Some(weight) => match validate_texture(
                            entry.frames,
                            weight.width,
                            weight.height,
                            weight_texture_width(morph.channels as usize),
                            false,
                        ) {
                            Ok(()) => Some(weight.index),
                            Err(issue) => {
                                notes.push(RigError::TrackDropped {
                                    clip: entry.source.to_string(),
                                    track: TrackKind::Weights,
                                    issue,
                                });
                                None
                            },
                        },
                        None => {
                            if let Some(other) =
                                entry.weights.iter().find(|track| matches_mesh(track))
                            {
                                notes.push(RigError::TrackDropped {
                                    clip: entry.source.to_string(),
                                    track: TrackKind::Weights,
                                    issue: ClipError::WeightTargetMismatch {
                                        expected: morph.target.to_string(),
                                        actual: other.target.to_string(),
                                    },
                                });
                            }
                            None
                        },
                    }
                },
                None => None,
            };

            if joint_track.is_none() && weight_track.is_none() {
                // Not a clip of this rig (or every usable track was dropped
                // above). Nothing to register.
                continue;
            }

            if !seen.insert(entry.source.clone()) {
                notes.push(RigError::DuplicateClip {
                    clip: entry.source.to_string(),
                    dropped_asset: entry.asset.to_string(),
                });
                continue;
            }

            clips.push(ResolvedClip {
                asset: entry.asset.to_string(),
                name: entry.source.to_string(),
                frames: entry.frames,
                fps: entry.fps,
                joint_track,
                weight_track,
            });
        }

        // Candidates were already ordered, but the sort makes the public
        // invariant explicit and survives future index changes.
        clips.sort_by(|a, b| (&a.name, &a.asset).cmp(&(&b.name, &b.asset)));
        clips
    }
}

/// Validate one baked track texture against the asset that drives it.
///
/// `joint` selects the issue variant. Both kinds share the `frames + 1` height
/// rule from [`baked_texture_height`].
fn validate_texture(
    frames: u32,
    width: u32,
    height: Option<u32>,
    expected_width: u32,
    joint: bool,
) -> Result<(), ClipError> {
    if width != expected_width {
        return Err(if joint {
            ClipError::JointTextureWidth { expected: expected_width, actual: width }
        } else {
            ClipError::WeightTextureWidth { expected: expected_width, actual: width }
        });
    }

    let expected_height = baked_texture_height(frames);
    if height != Some(expected_height) {
        return Err(if joint {
            ClipError::JointTextureHeight { expected: expected_height, actual: height }
        } else {
            ClipError::WeightTextureHeight { expected: expected_height, actual: height }
        });
    }

    Ok(())
}

/// The actual kind behind a failed typed lookup, if the asset exists at all.
fn actual_kind(error: &AssetError) -> Option<AssetKind> {
    match error {
        AssetError::WrongKind { actual, .. } => Some(*actual),
        _ => None,
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::asset::asset_types::animation_asset::MAX_MORPH_TARGETS;

    fn skin() -> RigSkin { RigSkin { name: "rig.skin".into(), joints: 2 } }

    fn morph(base_weights_nonzero: bool) -> RigMorph {
        RigMorph {
            target: "rig.morphtgt".into(),
            channels: 2,
            has_base_weights: base_weights_nonzero,
        }
    }

    fn clip(joint_track: bool, weight_track: bool) -> ResolvedClip {
        ResolvedClip {
            asset: "rig.anim_0_0".into(),
            name: "scene0/anim0".into(),
            frames: 30,
            fps: 30.0,
            joint_track: joint_track.then_some(0),
            weight_track: weight_track.then_some(1),
        }
    }

    fn stages(
        has_skin: bool,
        has_joint_track: bool,
        has_target: bool,
        has_weight_track: bool,
        base_weights_nonzero: bool,
    ) -> RigStages {
        let skin = has_skin.then(skin);
        let morph = has_target.then(|| morph(base_weights_nonzero));
        let clips = vec![clip(has_joint_track, has_weight_track)];
        RigStages::from_inputs(StageInputs {
            skin: skin.as_ref(),
            morph: morph.as_ref(),
            clips: &clips,
        })
    }

    /// Exhaustive table of every combination of possible assets.
    fn gate_rows() -> Vec<(&'static str, [bool; 5], RigStages, FinalBuffer)> {
        vec![
            ("R1", [false, false, false, false, false], RigStages::None, FinalBuffer::Restpose),
            ("R2", [false, false, true, false, false], RigStages::None, FinalBuffer::Restpose),
            ("R3", [false, false, true, false, true], RigStages::Morph, FinalBuffer::MorphOut),
            ("R4", [false, false, true, true, false], RigStages::Morph, FinalBuffer::MorphOut),
            ("R5", [true, false, false, false, false], RigStages::None, FinalBuffer::Restpose),
            ("R6", [true, false, true, false, false], RigStages::None, FinalBuffer::Restpose),
            ("R7", [true, false, true, false, true], RigStages::Morph, FinalBuffer::MorphOut),
            ("R8", [true, false, true, true, false], RigStages::Morph, FinalBuffer::MorphOut),
            ("R9", [true, true, false, false, false], RigStages::Skin, FinalBuffer::SkinOut),
            ("R10", [true, true, true, false, false], RigStages::Skin, FinalBuffer::SkinOut),
            ("R11", [true, true, true, false, true], RigStages::MorphThenSkin, FinalBuffer::SkinOut),
            ("R12", [true, true, true, true, false], RigStages::MorphThenSkin, FinalBuffer::SkinOut),
        ]
    }

    #[test]
    fn stage_gate_matches_all_twelve_rows() {
        for (label, inputs, expected_stages, expected_final) in gate_rows() {
            let [has_skin, has_joint_track, has_target, has_weight_track, base] = inputs;
            let stages = stages(has_skin, has_joint_track, has_target, has_weight_track, base);
            assert_eq!(stages, expected_stages, "{label}: stages");
            assert_eq!(stages.final_buffer(), expected_final, "{label}: final buffer");
        }
    }

    use crate::renderer::resources::plan_fixture::*;

    fn resolve(assets: &AssetDatabase, mesh: &str) -> RigResolution {
        RigResolver::new(assets)
            .resolve(mesh)
            .unwrap_or_else(|error| panic!("'{mesh}' should resolve: {error}"))
    }

    #[test]
    fn a_skinned_rig_selects_its_joint_track() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation("scene0/anim0", 30, 30.0, vec![joint_track("rig.skin", 2, 30)]),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.stages, RigStages::Skin);
        assert_eq!(rig.stages.final_buffer(), FinalBuffer::SkinOut);
        assert_eq!(rig.skin, Some(RigSkin { name: "rig.skin".into(), joints: 2 }));
        assert!(rig.morph.is_none());
        assert!(rig.notes.is_empty(), "a clean rig has no notes: {:?}", rig.notes);
        assert_eq!(rig.clips.len(), 1);
        assert_eq!(rig.clips[0].name, "scene0/anim0");
        assert_eq!(rig.clips[0].joint_track, Some(0));
        assert_eq!(rig.clips[0].weight_track, None);
    }

    #[test]
    fn a_usable_skin_or_target_is_not_necessarily_used() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.morphtgt", morph_target(2, None));
        insert(
            &mut assets,
            "rig.skpr",
            deformable(Some("rig.skin"), Some("rig.morphtgt"), true),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.stages, RigStages::None, "without clips or base weights nothing deforms");
        assert!(rig.skin.is_some() && rig.morph.is_some(), "the resources still exist");
        assert_eq!(rig.notes, vec![RigError::NoClips]);
    }

    #[test]
    fn a_missing_skin_degrades_the_rig() {
        let mut assets = database();
        insert(&mut assets, "rig.skpr", deformable(Some("missing.skin"), None, true));

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.stages, RigStages::None);
        assert!(rig.skin.is_none());
        assert!(rig.notes.contains(&RigError::SkinUnavailable {
            skin: "missing.skin".into(),
            actual: None,
        }));
        assert!(rig.notes.contains(&RigError::NoClips));
    }

    #[test]
    fn a_skin_without_vertex_data_degrades_the_rig() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, false));

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.skin.is_none());
        assert_eq!(
            rig.notes[0],
            RigError::SkinWithoutSkinningData { skin: "rig.skin".into() }
        );
        assert_eq!(rig.stages, RigStages::None);
    }

    #[test]
    fn a_missing_morph_target_degrades_the_rig() {
        let mut assets = database();
        insert(&mut assets, "rig.skpr", deformable(None, Some("missing.morphtgt"), false));

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.morph.is_none());
        assert_eq!(
            rig.notes[0],
            RigError::MorphTargetUnavailable {
                target: "missing.morphtgt".into(),
                actual: None,
            }
        );
    }

    #[test]
    fn an_out_of_range_target_count_degrades_the_rig() {
        for channels in [0usize, MAX_MORPH_TARGETS + 1] {
            let mut assets = database();
            insert(&mut assets, "rig.morphtgt", morph_target(channels, None));
            insert(&mut assets, "rig.skpr", deformable(None, Some("rig.morphtgt"), false));

            let rig = resolve(&assets, "rig.skpr");

            assert!(rig.morph.is_none(), "{channels} channels must not be usable");
            assert_eq!(
                rig.notes[0],
                RigError::InvalidMorphTarget {
                    target: "rig.morphtgt".into(),
                    channels,
                }
            );
        }
    }

    #[test]
    fn non_zero_base_weights_enable_the_morph_stage_without_a_clip() {
        let mut assets = database();
        insert(&mut assets, "rig.morphtgt", morph_target(2, Some(vec![0.25, 0.0])));
        insert(&mut assets, "rig.skpr", deformable(None, Some("rig.morphtgt"), false));

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.stages, RigStages::Morph);
        assert_eq!(rig.stages.final_buffer(), FinalBuffer::MorphOut);
        assert_eq!(rig.morph, Some(RigMorph {
            target: "rig.morphtgt".into(),
            channels: 2,
            has_base_weights: true,
        }));
        assert!(rig.clips.is_empty());
        assert_eq!(rig.notes, vec![RigError::NoClips]);
    }

    #[test]
    fn a_joint_track_of_a_foreign_skin_is_not_selected() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "other.skin", skin_asset(2));
        insert(&mut assets, "rig.morphtgt", morph_target(2, None));
        insert(
            &mut assets,
            "rig.skpr",
            deformable(Some("rig.skin"), Some("rig.morphtgt"), true),
        );
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation(
                "scene0/anim0",
                30,
                30.0,
                vec![
                    joint_track("other.skin", 2, 30),
                    weight_track("rig.skpr", "rig.morphtgt", 2, 30),
                ],
            ),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.clips.len(), 1, "the weight track still makes the clip usable");
        assert_eq!(rig.clips[0].joint_track, None, "the joint track drives another skin");
        assert_eq!(rig.clips[0].weight_track, Some(1));
        assert_eq!(rig.stages, RigStages::Morph, "skinning has no usable joint track");
    }

    #[test]
    fn a_weight_track_for_another_target_is_dropped_and_reported() {
        let mut assets = database();
        insert(&mut assets, "rig.morphtgt", morph_target(2, None));
        insert(&mut assets, "rig.skpr", deformable(None, Some("rig.morphtgt"), false));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation(
                "scene0/anim0",
                30,
                30.0,
                vec![weight_track("rig.skpr", "other.morphtgt", 2, 30)],
            ),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.clips.is_empty());
        assert!(rig.notes.contains(&RigError::TrackDropped {
            clip: "scene0/anim0".into(),
            track: TrackKind::Weights,
            issue: ClipError::WeightTargetMismatch {
                expected: "rig.morphtgt".into(),
                actual: "other.morphtgt".into(),
            },
        }));
        assert!(rig.notes.contains(&RigError::NoClips));
    }

    #[test]
    fn a_weight_texture_that_is_too_narrow_is_dropped() {
        let mut assets = database();
        insert(&mut assets, "rig.morphtgt", morph_target(8, None));
        insert(&mut assets, "rig.skpr", deformable(None, Some("rig.morphtgt"), false));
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

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.clips.is_empty());
        assert!(rig.notes.contains(&RigError::TrackDropped {
            clip: "scene0/anim0".into(),
            track: TrackKind::Weights,
            issue: ClipError::WeightTextureWidth { expected: 2, actual: 1 },
        }));
    }

    #[test]
    fn a_joint_texture_that_does_not_match_the_skin_is_dropped() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation(
                "scene0/anim0",
                30,
                30.0,
                // Two joints need eight texels; this one has four.
                vec![joint_track_texture("rig.skin", texture(4, 31))],
            ),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.clips.is_empty());
        assert!(rig.notes.contains(&RigError::TrackDropped {
            clip: "scene0/anim0".into(),
            track: TrackKind::Joints,
            issue: ClipError::JointTextureWidth { expected: 8, actual: 4 },
        }));
    }

    #[test]
    fn a_track_texture_without_the_wrap_row_is_dropped() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation(
                "scene0/anim0",
                30,
                30.0,
                vec![joint_track_texture("rig.skin", texture(8, 30))],
            ),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.clips.is_empty());
        assert!(rig.notes.contains(&RigError::TrackDropped {
            clip: "scene0/anim0".into(),
            track: TrackKind::Joints,
            issue: ClipError::JointTextureHeight { expected: 31, actual: Some(30) },
        }));
    }

    #[test]
    fn an_empty_timeline_drops_the_clip_instead_of_panicking() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation("scene0/anim0", 0, 30.0, vec![joint_track("rig.skin", 2, 0)]),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.clips.is_empty());
        assert!(rig.notes.contains(&RigError::ClipDropped {
            clip: "scene0/anim0".into(),
            issue: ClipError::NoFrames,
        }));
    }

    #[test]
    fn a_non_finite_frame_rate_drops_the_clip_instead_of_panicking() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation("scene0/anim0", 30, f32::NAN, vec![joint_track("rig.skin", 2, 30)]),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert!(rig.clips.is_empty());
        assert!(matches!(
            rig.notes.as_slice(),
            [RigError::ClipDropped { issue: ClipError::InvalidFps { .. }, .. }, RigError::NoClips]
        ));
    }

    #[test]
    fn duplicate_clip_names_keep_the_first_sorted_asset() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        for asset in ["rig.anim_b", "rig.anim_a"] {
            insert(
                &mut assets,
                asset,
                animation("scene0/anim0", 30, 30.0, vec![joint_track("rig.skin", 2, 30)]),
            );
        }

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.clips.len(), 1);
        assert_eq!(rig.clips[0].asset, "rig.anim_a");
        assert!(rig.notes.contains(&RigError::DuplicateClip {
            clip: "scene0/anim0".into(),
            dropped_asset: "rig.anim_b".into(),
        }));
    }

    #[test]
    fn clips_are_sorted_by_source() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.skpr", deformable(Some("rig.skin"), None, true));
        for (asset, source) in [
            ("rig.anim_0_2", "scene0/anim2"),
            ("rig.anim_0_0", "scene0/anim0"),
            ("rig.anim_0_1", "scene0/anim1"),
        ] {
            insert(
                &mut assets,
                asset,
                animation(source, 30, 30.0, vec![joint_track("rig.skin", 2, 30)]),
            );
        }

        let rig = resolve(&assets, "rig.skpr");
        let names: Vec<&str> = rig.clips.iter().map(|clip| clip.name.as_ref()).collect();

        assert_eq!(names, ["scene0/anim0", "scene0/anim1", "scene0/anim2"]);
    }

    #[test]
    fn a_morph_only_clip_belongs_to_the_mesh_it_drives() {
        let mut assets = database();
        insert(&mut assets, "a.morphtgt", morph_target(2, None));
        insert(&mut assets, "b.morphtgt", morph_target(2, None));
        insert(&mut assets, "a.skpr", deformable(None, Some("a.morphtgt"), false));
        insert(&mut assets, "b.skpr", deformable(None, Some("b.morphtgt"), false));
        insert(
            &mut assets,
            "a.anim_0_0",
            animation("scene0/anim0", 30, 30.0, vec![weight_track("a.skpr", "a.morphtgt", 2, 30)]),
        );
        insert(
            &mut assets,
            "b.anim_0_0",
            animation("scene0/anim0", 30, 30.0, vec![weight_track("b.skpr", "b.morphtgt", 2, 30)]),
        );

        let rig = resolve(&assets, "b.skpr");

        assert_eq!(rig.clips.len(), 1);
        assert_eq!(rig.clips[0].asset, "b.anim_0_0");
        assert_eq!(rig.clips[0].weight_track, Some(0));
        assert!(rig.clips[0].joint_track.is_none());
    }

    #[test]
    fn track_indices_point_at_the_selected_tracks() {
        let mut assets = database();
        insert(&mut assets, "rig.skin", skin_asset(2));
        insert(&mut assets, "rig.morphtgt", morph_target(2, None));
        insert(
            &mut assets,
            "rig.skpr",
            deformable(Some("rig.skin"), Some("rig.morphtgt"), true),
        );
        insert(
            &mut assets,
            "rig.anim_0_0",
            animation(
                "scene0/anim0",
                30,
                30.0,
                vec![
                    weight_track("rig.skpr", "rig.morphtgt", 2, 30),
                    joint_track("rig.skin", 2, 30),
                ],
            ),
        );

        let rig = resolve(&assets, "rig.skpr");

        assert_eq!(rig.stages, RigStages::MorphThenSkin);
        assert_eq!(rig.clips[0].weight_track, Some(0));
        assert_eq!(rig.clips[0].joint_track, Some(1));
    }

    #[test]
    fn notes_display_a_single_line_each() {
        let notes = [
            RigError::SkinUnavailable { skin: "a".into(), actual: Some(AssetKind::Texture) },
            RigError::SkinWithoutSkinningData { skin: "a".into() },
            RigError::MorphTargetUnavailable { target: "t".into(), actual: None },
            RigError::InvalidMorphTarget { target: "t".into(), channels: 0 },
            RigError::ClipDropped { clip: "c".into(), issue: ClipError::NoFrames },
            RigError::TrackDropped {
                clip: "c".into(),
                track: TrackKind::Joints,
                issue: ClipError::JointTextureWidth { expected: 8, actual: 4 },
            },
            RigError::DuplicateClip { clip: "c".into(), dropped_asset: "d".into() },
            RigError::NoClips,
        ];

        for note in notes {
            let rendered = note.to_string();
            assert!(!rendered.is_empty());
            assert!(!rendered.contains('\n'), "notes stay single-line: {rendered}");
        }
    }
}
