use std::{collections::HashMap, path::{Path, PathBuf}};

use crate::asset::{asset_types::Asset, error::ImportError};

pub mod gltf_importer;
pub mod image_file_importer;
pub mod mipmap;
pub mod vertex_reconditioner;

pub use mipmap::ImageMipmapGenerationPolicy;

/// How the texel data of an imported image should be interpreted by the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ColorSpace {
    /// Linear color space, e.g. normal maps, masks, roughness or metallic.
    Linear,
    /// Gamma-corrected sRGB color space, e.g. base color.
    ///
    /// Only used where the renderer has an sRGB format for the source: 8-bit
    /// RGBA (RGB8 is widened to RGBA8). Every other source format is stored
    /// linearly, such images will always have [`ColorSpace::Linear`] color space.
    Srgb,
}

impl ColorSpace {
    /// Whether this color space asks for an sRGB texture where the format allows it.
    pub fn is_srgb(self) -> bool {
        matches!(self, Self::Srgb)
    }
}

/// Sink that collects assets produced by a single import operation.
///
/// The source(s) to import are owned by the importer itself; this context only
/// gathers the resulting assets so the [`AssetLoader`] can merge them. Importers
/// also register every source file they actually read via [`record_source`], so
/// the loader can fingerprint them into the asset provenance.
///
/// TODO: The context is mutated exclusively (`&mut`), exactly like the loader.
/// Imports are currently not expected to run concurrently with each other.
/// Investigate how parallelism works here.
///
/// [`AssetLoader`]: crate::asset::asset_loader::AssetLoader
/// [`record_source`]: ImporterContext::record_source
pub struct ImporterContext {
    assets: HashMap<String, Asset>,
    recorded_sources: Vec<PathBuf>,
}

impl ImporterContext {
    pub fn new() -> Self {
        Self { assets: HashMap::new(), recorded_sources: Vec::new() }
    }

    /// Register a source file that this import read from.
    pub fn record_source(&mut self, path: impl AsRef<Path>) {
        self.recorded_sources.push(path.as_ref().to_path_buf());
    }

    /// Queue one produced asset, keyed by its metadata name.
    ///
    /// A later asset with the same name replaces the earlier one, mirroring
    /// the rule of the database.
    pub(crate) fn queue(&mut self, asset: Asset) {
        let name = asset.metadata().asset_name.clone();
        if self.assets.insert(name.clone(), asset).is_some() {
            log::warn!("Overwriting asset {name}");
        }
    }

    /// Take every queued asset, leaving the context empty.
    pub(crate) fn take_assets(&mut self) -> HashMap<String, Asset> {
        std::mem::take(&mut self.assets)
    }

    /// Take the recorded source paths, leaving the context empty.
    pub(crate) fn take_sources(&mut self) -> Vec<PathBuf> {
        std::mem::take(&mut self.recorded_sources)
    }
}

impl Default for ImporterContext {
    fn default() -> Self {
        Self::new()
    }
}

pub trait AssetImporter {
    /// Stable identifier of this importer kind, stored in asset provenance.
    const IMPORTER_ID: &'static str;

    /// Version of the import logic.
    ///
    /// Bump whenever the produced output changes for unchanged sources, so the
    /// loader re-imports existing assets.
    const IMPORTER_VERSION: u32;

    fn import(self, context: &mut ImporterContext) -> Result<(), ImportError>;
}
