#[cfg(test)]
mod test {
    use std::sync::{Mutex, MutexGuard};
    use rust_renderer::asset::{
        asset_loader::AssetLoader,
        asset_types::{Asset, scene_asset::SceneAsset, static_mesh_asset::StaticMeshAsset, texture_asset::{TexelData, TextureAsset, TextureDimension, TextureFormat}},
        importer::{ColorSpace, gltf_importer::GltfImporter, image_file_importer::{ImageArrayImporter, ImageFileImporter, ImageMipmapGenerationPolicy}}
    };

    /// Prevent concurrent write on resources.
    static RESOURCE_LOCK: Mutex<()> = Mutex::new(());
    fn resource_lock() -> MutexGuard<'static, ()> {
        RESOURCE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Assert the default policy produced the complete chain for `texture`.
    fn assert_full_mip_chain(texture: &TextureAsset, bytes_per_texel: u32) {
        let levels = match &texture.texels {
            TexelData::Mipmapped(levels) => levels,
            TexelData::Plain(_) => panic!("the default image import policy generates mipmaps"),
        };
        assert_eq!(levels.len() as u32, texture.dimension.max_mip_levels());

        let mut width = texture.dimension.width().get();
        let mut height = texture.dimension.height().expect("a 2D texture needs a height").get();
        let layers = texture.dimension.depth_or_array_layers().map_or(1, |layers| layers.get());
        for level in levels {
            assert_eq!(
                level.texels().len(),
                (width * height * layers * bytes_per_texel) as usize,
                "every level must match its halved dimension"
            );
            width = (width >> 1).max(1);
            height = (height >> 1).max(1);
        }

        assert_eq!((width, height), (1, 1), "the chain ends at a single texel per layer");
    }

    #[test]
    fn import_gltf_scene_test() {
        let _guard = resource_lock();

        let gltf_path = std::path::Path::new("resource/test_two_cubes.glb");
        let mut loader = AssetLoader::new();
        loader.import(GltfImporter::new(gltf_path)).expect("import should succeed");

        let scene_name = GltfImporter::scene_subasset_name(gltf_path, 0).expect("scene name should resolve");
        let scene = loader.get::<SceneAsset>(&scene_name).expect("scene asset should be present");

        // The test scene has two root nodes, each with one primitive.
        assert_eq!(scene.nodes.len(), 2, "scene asset should preserve both glTF nodes.");
        assert_eq!(scene.roots.len(), 2, "both test nodes are scene roots.");
        assert!(
            scene.nodes.iter().all(|node| !node.mesh_subasset_names.is_empty()),
            "every test node should reference a mesh primitive."
        );

        // Local transforms are preserved instead of being baked into a world matrix.
        let translated = scene.nodes.iter()
            .find(|node| node.name.as_deref() == Some("cube_textured"))
            .expect("cube_textured node should be present.");
        assert!(
            (translated.local_matrix[3][1] - 3.1607275).abs() < 1e-5,
            "cube_textured should keep its local Y translation."
        );

        // Every imported primitive must keep its vertex streams and indices in
        // step, independent of the fixture's exact vertex count.
        let mut primitives = 0;
        for mesh in loader.iter::<StaticMeshAsset>() {
            primitives += 1;
            // Every present column carries one entry per position; which columns
            // exist decides the mesh's vertex streams descriptor.
            for (label, column) in [
                ("color", mesh.color.as_ref().map(Vec::len)),
                ("normal", mesh.normal.as_ref().map(Vec::len)),
                ("tangent", mesh.tangent.as_ref().map(Vec::len)),
                ("uv0", mesh.uv0.as_ref().map(Vec::len)),
            ] {
                if let Some(len) = column {
                    assert_eq!(
                        len,
                        mesh.position.len(),
                        "the {label} column must match the position count"
                    );
                }
            }
            assert!(mesh.vertex_draw_count > 0, "an imported primitive must be drawable");
            if let Some(indices) = mesh.vi.as_ref() {
                assert_eq!(indices.len() % 3, 0, "indices must form whole triangles");
                assert!(
                    indices.iter().all(|index| (*index as usize) < mesh.position.len()),
                    "indices must stay inside the vertex buffer"
                );
            }

            // Every material slot the plan wrote into the mesh must resolve to a
            // texture the same import produced. This is what keeps the
            // color-space-scoped texture names (`.tex_` / `.texl_`) in sync with
            // the material bindings.
            for name in [
                mesh.material.diffuse_texture_name.as_deref(),
                mesh.material.normal_texture_name.as_deref(),
                mesh.material.mrao_texture_name.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                assert!(
                    loader.get::<TextureAsset>(name).is_ok(),
                    "material texture '{name}' should be imported"
                );
            }
        }
        assert_eq!(primitives, 2, "each cube node references one imported primitive");
    }

    #[test]
    fn import_single_image_test() {
        let _guard = resource_lock();

        let texture = {
            let mut loader = AssetLoader::new();
            loader.import(ImageFileImporter::new("resource/skybox/back.jpg", ColorSpace::Srgb)).expect("import should succeed");
            let texture = loader.iter::<TextureAsset>()
                .next()
                .expect("some texture should be imported");
            assert_eq!(texture.format, TextureFormat::Rgba8Srgb, "sRGB JPEGs import as RGBA8 sRGB");
            assert!(matches!(texture.dimension, TextureDimension::D2 { array: None, .. }));
            assert_eq!(texture.dimension.depth_or_array_layers(), None, "a single image is not an array slice");
            assert_full_mip_chain(&texture, 4);

            texture.path().expect("asset path should present").to_path_buf()
        };

        Asset::load_from_disk(&texture).unwrap();
    }

    #[test]
    fn import_single_image_discard_policy_keeps_plain_texels() {
        let _guard = resource_lock();

        let mut loader = AssetLoader::new();
        loader.import(ImageFileImporter::with_mipmap_policy(
            "resource/skybox/back.jpg",
            ColorSpace::Srgb,
            ImageMipmapGenerationPolicy::Discard,
        )).expect("import should succeed");

        let texture = loader.iter::<TextureAsset>()
            .next()
            .expect("some texture should be imported");
        let (width, height) = (
            texture.dimension.width().get(),
            texture.dimension.height().expect("a 2D texture needs a height").get()
        );
        match &texture.texels {
            TexelData::Plain(texels) => {
                assert_eq!(texels.len(), (width * height * 4) as usize, "RGBA8 texels for every pixel");
            }
            TexelData::Mipmapped(_) => panic!("the discard policy must not generate mipmaps"),
        }
    }

    #[test]
    fn import_image_array_test() {
        let _guard = resource_lock();

        let slices = 6;
        let texture = {
            let mut loader = AssetLoader::new();
            loader.import(ImageArrayImporter::new(
                Some(String::from("skybox")),
                [
                    "resource/skybox/right.jpg",
                    "resource/skybox/left.jpg",
                    "resource/skybox/top.jpg",
                    "resource/skybox/bottom.jpg",
                    "resource/skybox/front.jpg",
                    "resource/skybox/back.jpg"
                ],
                ColorSpace::Srgb
            )).expect("import should succeed");
            let texture = loader.iter::<TextureAsset>()
                .next()
                .expect("some texture should be imported");
            assert_eq!(
                texture.dimension.depth_or_array_layers().map(|slices| slices.get()),
                Some(slices),
                "one slice per cube face"
            );
            assert_full_mip_chain(&texture, 4);

            texture.path().expect("asset path should present").to_path_buf()
        };

        Asset::load_from_disk(&texture).unwrap();
    }
}