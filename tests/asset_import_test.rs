#[cfg(test)]
mod test {
    use std::sync::{Mutex, MutexGuard};
    use rust_renderer::asset::{
        asset_loader::AssetLoader,
        asset_types::{Asset, scene_asset::SceneAsset, static_mesh_asset::StaticMeshAsset, texture_asset::{TexelData, TextureAsset, TextureDimension, TextureFormat}},
        importer::{gltf_importer::GltfImporter, image_file_importer::{ColorSpace, ImageArrayImporter, ImageFileImporter}}
    };

    /// Prevent concurrent write on resources.
    static RESOURCE_LOCK: Mutex<()> = Mutex::new(());
    fn resource_lock() -> MutexGuard<'static, ()> {
        RESOURCE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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
        for root in &scene.roots {
            assert!((*root as usize) < scene.nodes.len(), "scene roots must index into nodes.");
        }
        for node in &scene.nodes {
            for child in &node.children {
                assert!((*child as usize) < scene.nodes.len(), "scene children must index into nodes.");
            }
        }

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
            assert_eq!(
                mesh.vp.len(),
                mesh.va.len(),
                "every position needs a matching attribute"
            );
            assert!(mesh.vertex_draw_count > 0, "an imported primitive must be drawable");
            if let Some(indices) = mesh.vi.as_ref() {
                assert_eq!(indices.len() % 3, 0, "indices must form whole triangles");
                assert!(
                    indices.iter().all(|index| (*index as usize) < mesh.vp.len()),
                    "indices must stay inside the vertex buffer"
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
            assert!(matches!(texture.dimension, TextureDimension::D2));
            assert_eq!(texture.depth_or_array_slice, None, "a single image is not an array slice");
            let (width, height) = (texture.width.get(), texture.height.expect("a 2D texture needs a height").get());
            let texels = match &texture.texels {
                TexelData::Plain(texels) => texels,
                TexelData::Mipmapped(_) => panic!("the image importer writes plain texel data"),
            };
            assert_eq!(texels.len(), (width * height * 4) as usize, "RGBA8 texels for every pixel");

            texture.path().expect("asset path should present").to_path_buf()
        };

        Asset::load_from_disk(&texture).unwrap();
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
                texture.depth_or_array_slice.map(|slices| slices.get()),
                Some(slices),
                "one slice per cube face"
            );
            let (width, height) = (texture.width.get(), texture.height.expect("a 2D texture needs a height").get());
            let texels = match &texture.texels {
                TexelData::Plain(texels) => texels,
                TexelData::Mipmapped(_) => panic!("the image importer writes plain texel data"),
            };
            assert_eq!(
                texels.len(),
                (width * height * 4 * slices) as usize,
                "every slice carries RGBA8 texels"
            );

            texture.path().expect("asset path should present").to_path_buf()
        };

        Asset::load_from_disk(&texture).unwrap();
    }

    #[test]
    fn import_gltf_color_texture_test() {
        let (document, _buffers, images) = gltf::import("resource/test_two_cubes.glb").expect("Failed to import GLB file.");

        let mesh = document.meshes()
            .find(|x| x.name().unwrap_or_default() == "cube_textured")
            .expect("Cannot find cube_textured.");
        let primitive = mesh.primitives().next().expect("cube_textured has no primitives.");
        let material = primitive.material();

        let texture = material.pbr_metallic_roughness()
            .base_color_texture().expect("cube_textured has no base color texture.").texture();
        let asset = GltfImporter::import_from_gltf_texture(&texture, &images, true).expect("Texture import unsuccessful.");

        assert_eq!(asset.format, TextureFormat::Rgba8Srgb);
        assert_eq!(asset.width.get(), 32);
        assert_eq!(asset.height.map(|h| h.get()), Some(32));
        assert!(matches!(asset.dimension, TextureDimension::D2));
    }

    #[test]
    fn import_gltf_normal_texture_test() {
        let (document, _buffers, images) = gltf::import("resource/test_two_cubes.glb").expect("Failed to import GLB file.");

        let mesh = document.meshes()
            .find(|x| x.name().unwrap_or_default() == "cube_textured")
            .expect("Cannot find cube_textured.");
        let primitive = mesh.primitives().next().expect("cube_textured has no primitives.");
        let material = primitive.material();

        let texture = material.normal_texture().expect("cube_textured has no normal map texture.").texture();
        let asset = GltfImporter::import_from_gltf_texture(&texture, &images, false).expect("Texture import unsuccessful.");

        // Normal maps are linear 4-channel textures, not sRGB and not Snorm.
        assert_eq!(asset.format, TextureFormat::Rgba8Unorm);
        assert_eq!(asset.width.get(), 32);
        assert_eq!(asset.height.map(|h| h.get()), Some(32));
        assert!(matches!(asset.dimension, TextureDimension::D2));

        match &asset.texels {
            TexelData::Plain(data) => {
                assert_eq!(data[0], 128);
                assert_eq!(data[1], 128);
                assert_eq!(data[2], 255);
            }
            _ => panic!("expected plain texel data for a single image."),
        }
    }
}
