//! Subasset identity and naming: one deterministic name per produced asset.
//!
//! Every subasset is named `<gltf file name><suffix>`; the suffix encodes what
//! the asset is, so the name alone is enough to address it in the asset database.
//!
//! Naming is part of the import decision rather than the execution. [`SubAssetType`]
//! is resolved into a [`SubAssetRef`] once, by the planner, and the executor then
//! only carries that path/name pair into the asset metadata.

use std::path::{Path, PathBuf};

use crate::asset::importer::ColorSpace;

use super::importer::GltfImporter;
use super::common::GltfImportError;

/// Suffix fragment of a texture subasset, unique per color space.
fn color_space_suffix(color_space: ColorSpace) -> &'static str {
    match color_space {
        ColorSpace::Srgb => "tex",
        ColorSpace::Linear => "texl",
    }
}

/// Source textures combined into one renderer-layout MRAO texture.
///
/// The key is part of the produced asset's identity and is used as the
/// deduplication key when several materials request the same combination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct MraoKey {
    pub mr: Option<usize>,
    pub ao: Option<usize>,
}

/// A resolved subasset: its asset-database name and its on-disk container path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SubAssetRef {
    pub name: String,
    pub path: PathBuf,
}

/// Identity of one subasset produced by the glTF importer.
#[derive(Debug, Clone, Copy)]
pub(super) enum SubAssetType {
    /// A glTF texture imported in one effective color space.
    ///
    /// The color space is already normalized against the decoded image format
    /// (see `common::resolve_color_space`): one texture requested both as sRGB
    /// and as linear yields two assets only when the source is 8-bit RGBA, and
    /// one linear asset otherwise.
    Texture { index: usize, color_space: ColorSpace },
    /// GLTF primitive, which corresponds to a mesh for our renderer.
    ///
    /// TODO: support multiple primitives per mesh. Maybe we should use `submesh` and map primitives to submeshes.
    Primitive { mesh: usize, primitive: usize },
    /// GLTF primitive bound to a skin, i.e. carrying `JOINTS_0` / `WEIGHTS_0`.
    ///
    /// Kept separate from [`SubAssetType::Primitive`] because both variants may
    /// exist for the same primitive when the mesh is also placed on a skinless
    /// node.
    SkinnedPrimitive { mesh: usize, primitive: usize },
    /// A GLTF skin, scoped to the scene that uses it.
    Skin { scene: usize, skin: usize },
    /// A GLTF animation baked into one asset holding every track it drives.
    Animation { scene: usize, animation: usize },
    /// Morph targets of one GLTF primitive.
    ///
    /// Morph targets belong to a primitive, not to a mesh or a skin, so the name
    /// carries both mesh and primitive index.
    MorphTarget { mesh: usize, primitive: usize },
    /// A GLTF scene, preserved as a hierarchy of nodes with local transforms.
    Scene(usize),
    /// A renderer-layout MRAO texture derived from optional MR and AO textures.
    MraoTexture(MraoKey),
}

impl SubAssetType {
    /// Resolve this identity into the asset name and container path.
    pub(super) fn resolve(self, source: &Path) -> Result<SubAssetRef, GltfImportError> {
        let name = self.name(source)?;
        let path = source.with_file_name(&name).with_added_extension("asset");
        Ok(SubAssetRef { name, path })
    }

    /// The asset name of this subasset, without the container path.
    fn name(self, source: &Path) -> Result<String, GltfImportError> {
        let suffix = match self {
            Self::Texture { index, color_space } => {
                format!(".{}_{}", color_space_suffix(color_space), index)
            }
            Self::Primitive { mesh, primitive } => format!(".prim_{mesh}_{primitive}"),
            Self::SkinnedPrimitive { mesh, primitive } => format!(".skpr_{mesh}_{primitive}"),
            Self::Skin { scene, skin } => format!(".skin_{scene}_{skin}"),
            Self::Animation { scene, animation } => format!(".anim_{scene}_{animation}"),
            Self::MorphTarget { mesh, primitive } => format!(".morphtgt_{mesh}_{primitive}"),
            Self::Scene(index) => format!(".scene_{index}"),
            Self::MraoTexture(key) => {
                fn source_label(prefix: &str, index: Option<usize>) -> String {
                    index
                        .map(|index| format!("{prefix}{index}"))
                        .unwrap_or_else(|| String::from("none"))
                }

                format!(
                    ".mrao_{}_{}",
                    source_label("mr", key.mr),
                    source_label("ao", key.ao)
                )
            }
        };

        let mut name = source.file_name()
            .ok_or_else(|| GltfImportError::InvalidSubresourceName(source.to_path_buf()))?
            .to_os_string();
        name.push(suffix);
        name.into_string()
            .map_err(|_| GltfImportError::InvalidSubresourceName(source.to_path_buf()))
    }
}

impl GltfImporter {
    // For non-public interfaces, concrete type `&Path` might actually be
    // better than `AsRef<Path>`, as it reduces instantiation bloat. See
    // https://internals.rust-lang.org/t/reducing-generics-bloat/6337
    /// Resolve the subasset name of a single glTF scene.
    pub fn scene_subasset_name(gltf_file: impl AsRef<Path>, scene_index: usize) -> Result<String, GltfImportError> {
        SubAssetType::Scene(scene_index).resolve(gltf_file.as_ref()).map(|subasset| subasset.name)
    }

    /// Resolve the subasset name of a skinned primitive.
    pub fn skinned_primitive_subasset_name(gltf_file: impl AsRef<Path>, mesh_index: usize, primitive_index: usize) -> Result<String, GltfImportError> {
        SubAssetType::SkinnedPrimitive { mesh: mesh_index, primitive: primitive_index }
            .resolve(gltf_file.as_ref())
            .map(|subasset| subasset.name)
    }

    /// Resolve the subasset name of a skin, scoped to the scene that uses it.
    pub fn skin_subasset_name(gltf_file: impl AsRef<Path>, scene_index: usize, skin_index: usize) -> Result<String, GltfImportError> {
        SubAssetType::Skin { scene: scene_index, skin: skin_index }
            .resolve(gltf_file.as_ref())
            .map(|subasset| subasset.name)
    }

    /// Resolve the subasset name of a baked animation, scoped to its scene.
    pub fn animation_subasset_name(gltf_file: impl AsRef<Path>, scene_index: usize, animation_index: usize) -> Result<String, GltfImportError> {
        SubAssetType::Animation { scene: scene_index, animation: animation_index }
            .resolve(gltf_file.as_ref())
            .map(|subasset| subasset.name)
    }

    /// Resolve the subasset name of a primitive's morph targets.
    pub fn morph_target_subasset_name(gltf_file: impl AsRef<Path>, mesh_index: usize, primitive_index: usize) -> Result<String, GltfImportError> {
        SubAssetType::MorphTarget { mesh: mesh_index, primitive: primitive_index }
            .resolve(gltf_file.as_ref())
            .map(|subasset| subasset.name)
    }
}
