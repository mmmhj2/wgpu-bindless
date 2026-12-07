mod common;

#[cfg(test)]
mod test {
    use std::path::Path;

    use rust_renderer::asset::{
        asset_loader::AssetLoader,
        asset_store::{EnsureOutcome, ImportJob, ImportManifest, ManifestEntry},
        asset_types::scene_asset::SceneAsset,
        importer::gltf_importer::GltfImporter,
    };

    use crate::common;

    const SOURCE_GLTF: &str = "resource/test_two_cubes.glb";

    #[test]
    fn load_directory_loads_persisted_assets() {
        let dir = common::create_temp_workspace("manifest_load_directory", |dir: &Path| {
            std::fs::copy(SOURCE_GLTF, dir.join("test_two_cubes.glb")).unwrap();
        });
        let glb = dir.join("test_two_cubes.glb");

        // First manager imports, which persists the assets to the workspace.
        {
            let mut loader = AssetLoader::new();
            loader.import(GltfImporter::new(&glb)).expect("import should succeed");
        }

        // A fresh manager loads everything from disk without importing.
        let mut loader = AssetLoader::new();
        let report = loader.load_directory(&dir);
        assert!(report.loaded > 0, "load_directory should find persisted assets");
        assert_eq!(report.reimported, 0, "load_directory never imports");

        let scene_name = GltfImporter::scene_subasset_name(&glb, 0).expect("scene name should resolve");
        assert!(
            loader.get::<SceneAsset>(&scene_name).is_ok(),
            "scene asset should be loaded from disk"
        );
    }

    #[test]
    fn ensure_entry_reimports_then_is_fresh() {
        let dir = common::create_temp_workspace("manifest_ensure_fresh", |dir: &Path| {
            std::fs::copy(SOURCE_GLTF, dir.join("test_two_cubes.glb")).unwrap();
        });
        let glb = dir.join("test_two_cubes.glb");
        let mut loader = AssetLoader::new();

        let mut entry = ManifestEntry { job: ImportJob::gltf(&glb), outputs: Vec::new() };

        assert_eq!(loader.ensure_entry(&mut entry).expect("ensure should succeed"), EnsureOutcome::Reimported);
        assert!(!entry.outputs.is_empty(), "re-import should record outputs");
        assert!(entry.outputs.iter().all(|p| p.exists()));

        let outputs = entry.outputs.clone();
        assert_eq!(loader.ensure_entry(&mut entry).expect("ensure should succeed"), EnsureOutcome::Fresh);
        assert_eq!(entry.outputs, outputs, "a fresh entry keeps the same outputs");
    }

    #[test]
    fn ensure_entry_reimports_when_output_missing() {
        let dir = common::create_temp_workspace("manifest_ensure_missing", |dir: &Path| {
            std::fs::copy(SOURCE_GLTF, dir.join("test_two_cubes.glb")).unwrap();
        });
        let glb = dir.join("test_two_cubes.glb");
        let mut loader = AssetLoader::new();

        let mut entry = ManifestEntry { job: ImportJob::gltf(&glb), outputs: Vec::new() };
        assert_eq!(loader.ensure_entry(&mut entry).expect("ensure should succeed"), EnsureOutcome::Reimported);

        std::fs::remove_file(&entry.outputs[0]).unwrap();
        assert_eq!(loader.ensure_entry(&mut entry).expect("ensure should succeed"), EnsureOutcome::Reimported);
        assert!(entry.outputs.iter().all(|p| p.exists()), "missing output should be regenerated");
    }

    #[test]
    fn manifest_roundtrip_records_outputs_and_refreshes() {
        let dir = common::create_temp_workspace("manifest_roundtrip", |dir: &Path| {
            std::fs::copy(SOURCE_GLTF, dir.join("test_two_cubes.glb")).unwrap();
        });
        let glb = dir.join("test_two_cubes.glb");
        let manifest_path = dir.join("import_manifest.ff");

        ImportManifest {
            entries: vec![ManifestEntry { job: ImportJob::gltf(&glb), outputs: Vec::new() }],
        }.save(&manifest_path).expect("manifest save should succeed");

        // First run re-imports and writes the produced outputs back to disk.
        let mut first_loader = AssetLoader::new();
        let first = first_loader.import_manifest(&manifest_path).expect("manifest import should succeed");
        assert!(first.reimported > 0);
        assert_eq!(first.loaded, 0);

        let reloaded = ImportManifest::load(&manifest_path).expect("manifest load should succeed");
        assert!(!reloaded.entries[0].outputs.is_empty(), "manifest should persist outputs");

        // Second run finds everything fresh and only loads.
        let mut second_loader = AssetLoader::new();
        let second = second_loader.import_manifest(&manifest_path).expect("manifest import should succeed");
        assert_eq!(second.reimported, 0);
        assert!(second.loaded > 0);
    }

    #[test]
    fn load_directory_skips_unreadable_files() {
        let dir = common::create_temp_workspace("manifest_load_dir_corrupt", |dir: &Path| {
            std::fs::copy(SOURCE_GLTF, dir.join("test_two_cubes.glb")).unwrap();
        });
        let glb = dir.join("test_two_cubes.glb");
        {
            let mut loader = AssetLoader::new();
            loader.import(GltfImporter::new(&glb)).expect("import should succeed");
        }

        // A leftover pre-container (or otherwise corrupt) asset must not abort the scan.
        std::fs::write(dir.join("legacy.asset"), b"not a zip container").unwrap();

        let mut loader = AssetLoader::new();
        let report = loader.load_directory(&dir);
        assert!(report.loaded > 0, "valid assets should still load");
        assert_eq!(report.failed, 1, "the corrupt file should be reported, not fatal");
    }

    #[test]
    fn manifest_load_of_missing_file_is_empty() {
        let path = std::env::temp_dir().join("rust_renderer_manifest_does_not_exist.ff");
        std::fs::remove_file(&path).ok();
        let manifest = ImportManifest::load(Path::new(&path)).expect("loading a missing manifest should yield an empty one");
        assert!(manifest.entries.is_empty());
    }
}
