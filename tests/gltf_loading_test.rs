#[cfg(any(target_os = "windows", target_os = "linux"))]
mod common;

#[cfg(test)]
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::sync::Arc;
    use crate::common;

    use rust_renderer::{
        asset::{
            asset_loader::AssetLoader, asset_types::scene_asset::SceneAsset,
            importer::gltf_importer::GltfImporter,
        }, renderer::{
            drawable::draw_list::{DrawList, DrawableType},
            orchestrator::{RenderOrchestrator, RendererConfig}, window::RendererState,
        },
    };
    use winit::window::Window;
    const FRAMES_TO_RENDER: u32 = 1;

    pub struct State {
        orchestrator: RenderOrchestrator,
        _draw_list: DrawList,
        _loader: AssetLoader,
    }

    impl RendererState for State {
        async fn new(window: Arc<Window>) -> Self {
            let mut orchestrator = RenderOrchestrator::new(window, RendererConfig::default()).await;

            let mut loader = AssetLoader::new();
            loader.import(GltfImporter::new("resource/test_two_cubes.glb")).expect("import should succeed");

            // The scene graph is baked into a `SceneAsset` at import time, so
            // the glTF file is parsed exactly once.
            let draw_list = {
                let scene_name = GltfImporter::scene_subasset_name(std::path::Path::new("resource/test_two_cubes.glb"), 0).expect("scene name should resolve");
                let scene = loader.get::<SceneAsset>(&scene_name).expect("gltf scene asset should be present");
                let prepared = orchestrator
                    .prepare_scene(&loader, &scene)
                    .expect("failed to prepare the scene");
                assert_eq!(prepared.report.rigs.len(), 0, "the cubes are static");
                prepared.draw_list
            };

            println!("Read {} batches in total.", draw_list.count(DrawableType::OpaqueStatic));
            assert_eq!(
                draw_list.count(DrawableType::OpaqueStatic),
                2,
                "test_two_cubes has two distinct primitives"
            );

            Self {
                orchestrator,
                _draw_list: draw_list,
                _loader: loader,
            }
        }

        fn resize(&mut self, width: u32, height: u32) {
            self.orchestrator.resize(width, height);
        }

        fn render(&mut self) -> Result<(), ()> {
            self.orchestrator.with_frame(|frame| {
                frame.render_scene(
                    wgpu::Color { r: 0.1, g: 0.2, b: 0.3, a: 1.0 },
                    |_, _, _| {},
                );
            });

            Ok(())
        }
    }

    #[test]
    fn gltf_loading_test() {
        env_logger::init();

        let frames = common::run_windowed::<State>(FRAMES_TO_RENDER);
        assert_eq!(
            frames,
            Some(FRAMES_TO_RENDER),
            "the glTF test should render one frame before the limit stops it"
        );
    }
}
