//! The write side of the asset pipeline: import, persist and register assets.
//!
//! Loading is an explicit, exclusive phase. Once an asset is registered it is
//! immutable. reads go through the [`AssetDatabase`] this type
//! owns (the [`Deref`] impl forwards all read methods).

use std::{ops::Deref, path::{Path, PathBuf}, sync::Arc};

use crate::asset::{
    asset_database::AssetDatabase,
    asset_store::{EnsureOutcome, ImportJob, ImportManifest, LoadReport, ManifestEntry, walk_asset_files},
    asset_types::{Asset, AssetKind, AssetMetadata},
    error::{AssetError, AssetIoError},
    importer::{AssetImporter, ImporterContext, gltf_importer::GltfImporter, image_file_importer::{ImageArrayImporter, ImageFileImporter}},
    provenance::{AssetTypeStamp, ImportProvenance, fingerprint_all, now_unix_ms},
};

/// Loads assets into its [`AssetDatabase`].
///
/// An asset is imported or deserialized exactly once, stamped with provenance,
/// persisted to its container, and then registered as an immutable `Arc<Asset>`.
///
/// TODO: the database is keyed by `String` names, so every lookup re-hashes and
/// every consumer (`GpuAssetStore`, `ScenePlanner`) clones strings. Using u32
/// may yield better performance.
pub struct AssetLoader {
    database: AssetDatabase,
}

impl AssetLoader {
    pub fn new() -> Self {
        Self { database: AssetDatabase::default() }
    }

    /// The read-only view of everything loaded so far.
    pub fn database(&self) -> &AssetDatabase { &self.database }
    /// Consume the loader and return the frozen database.
    pub fn into_database(self) -> AssetDatabase { self.database }

    /// Import through a concrete importer, stamp provenance, persist, register.
    pub fn import<T: AssetImporter>(&mut self, importer: T) -> Result<(), AssetError> {
        self.run_importer(importer).map(|_| ())
    }

    /// Execute an import recipe, registering and persisting all produced assets.
    pub fn reimport_job(&mut self, job: ImportJob) -> Result<Vec<PathBuf>, AssetError> {
        match job {
            ImportJob::Gltf { path } => self.run_importer(GltfImporter::new(path)),
            ImportJob::Image { source, color_space } => self.run_importer(ImageFileImporter::new(source, color_space)),
            ImportJob::ImageArray { name, sources, color_space } => self.run_importer(ImageArrayImporter::new(name, sources, color_space)),
        }
    }

    /// Load one serialized asset container from disk and register it.
    pub fn load_asset_file(&mut self, path: &Path) -> Result<(), AssetError> {
        let asset = Asset::load_from_disk(path)?;
        self.insert_asset(asset);
        Ok(())
    }

    /// Recursively load every `*.asset` under `root` without importing.
    ///
    /// Files that cannot be read (corrupt or pre-container legacy assets) are
    /// counted in [`LoadReport::failed`] rather than aborting the scan.
    pub fn load_directory(&mut self, root: &Path) -> LoadReport {
        let mut report = LoadReport::default();
        for path in walk_asset_files(root) {
            match self.load_asset_file(&path) {
                Ok(()) => report.loaded += 1,
                Err(e) => {
                    log::warn!("skipping unreadable asset '{}': {e:?}", path.display());
                    report.failed += 1;
                }
            }
        }
        report
    }

    /// Ensure a single manifest entry is present and fresh.
    ///
    /// Loads the recorded outputs when their provenance matches the recipe and
    /// every source is unchanged. Otherwise re-imports the whole job.
    pub fn ensure_entry(&mut self, entry: &mut ManifestEntry) -> Result<EnsureOutcome, AssetError> {
        if !entry.outputs.is_empty() && entry.outputs.iter().all(|p| p.exists()) {
            if let Ok(metadata) = AssetMetadata::peek(&entry.outputs[0]) {
                if let Some(provenance) = metadata.provenance.as_ref() {
                    if provenance.matches_importer(entry.job.importer_id(), entry.job.importer_version())
                        && provenance.is_fresh()
                    {
                        match self.load_outputs(&entry.outputs) {
                            Ok(()) => return Ok(EnsureOutcome::Fresh),
                            Err(e) => log::warn!(
                                "re-importing '{}': a cached asset could not be loaded: {e}",
                                entry.job.job_id()
                            ),
                        }
                    }
                }
            }
        }

        entry.outputs = self.reimport_job(entry.job.clone())?;
        Ok(EnsureOutcome::Reimported)
    }

    /// Load a manifest from a manifest object.
    ///
    /// The manifest object is consumed, and changes to the manifest will not be
    /// saved to disk. Mainly used for loading one-off resources, such as when testing.
    pub fn from_manifest(&mut self, mut manifest: ImportManifest) -> Result<LoadReport, AssetError> {
        let mut report = LoadReport::default();

        for entry in manifest.entries.iter_mut() {
            match self.ensure_entry(entry)? {
                EnsureOutcome::Fresh => report.loaded += entry.outputs.len(),
                EnsureOutcome::Reimported => {
                    report.reimported += entry.outputs.len();
                }
            }
        }
        Ok(report)
    }

    /// Load a manifest and refresh every entry, re-importing missing/stale ones.
    ///
    /// The manifest is written back only when something was re-imported.
    pub fn import_manifest(&mut self, manifest_path: &Path) -> Result<LoadReport, AssetError> {
        let mut manifest = ImportManifest::load(manifest_path)?;
        let mut report = LoadReport::default();
        let mut changed = false;

        for entry in manifest.entries.iter_mut() {
            match self.ensure_entry(entry)? {
                EnsureOutcome::Fresh => report.loaded += entry.outputs.len(),
                EnsureOutcome::Reimported => {
                    report.reimported += entry.outputs.len();
                    changed = true;
                }
            }
        }

        if changed {
            manifest.save(manifest_path)?;
        }
        Ok(report)
    }

    /// Shared import path: run the importer, stamp provenance, save every
    /// produced asset to disk, and return the output paths.
    fn run_importer<T: AssetImporter>(&mut self, importer: T) -> Result<Vec<PathBuf>, AssetError> {
        let mut context = ImporterContext::new();
        importer.import(&mut context)?;

        let sources = fingerprint_all(context.take_sources())?;
        let mut pending = context.take_assets();

        // Record every concrete asset kind this import produced. A schema change
        // to any of those kinds invalidates the whole batch, even when a
        // different importer produced them (e.g. TextureAsset is shared).
        let mut kinds: Vec<AssetKind> = Vec::new();
        for asset in pending.values() {
            let kind = asset.kind();
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
        kinds.sort();
        let asset_types = kinds.into_iter()
            .map(|kind| AssetTypeStamp { kind, version: kind.current_schema_version() })
            .collect();

        // Stamp every produced asset with provenance built from the sources and
        // asset kinds above, then persist the container so it can be reused.
        let provenance = ImportProvenance {
            importer_id: T::IMPORTER_ID.to_string(),
            importer_version: T::IMPORTER_VERSION,
            imported_unix_ms: now_unix_ms(),
            sources,
            asset_types,
        };
        let mut outputs = Vec::with_capacity(pending.len());
        for asset in pending.values_mut() {
            asset.metadata_mut().provenance = Some(provenance.clone());
            asset.save_to_disk()?;
            outputs.push(
                asset.get_asset_file_path()
                    .ok_or_else(|| AssetIoError::MissingFilePath(asset.metadata().asset_name.clone()))?
                    .to_path_buf(),
            );
        }

        for asset in pending.into_values() {
            self.insert_asset(asset);
        }
        Ok(outputs)
    }

    /// Load every asset of a batch, failing on the first error.
    fn load_outputs(&mut self, outputs: &[PathBuf]) -> Result<(), AssetError> {
        for path in outputs {
            self.load_asset_file(path)?;
        }
        Ok(())
    }

    /// Register one asset, replacing any asset of the same name.
    fn insert_asset(&mut self, asset: Asset) {
        let name = asset.metadata().asset_name.clone();
        if self.database.insert(Arc::new(asset)).is_some() {
            log::warn!("Overwriting asset {name}");
        }
    }
}

impl Default for AssetLoader {
    fn default() -> Self { Self::new() }
}

impl Deref for AssetLoader {
    type Target = AssetDatabase;

    fn deref(&self) -> &AssetDatabase {
        &self.database
    }
}
