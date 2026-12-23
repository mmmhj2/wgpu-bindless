//! Windowed GPU coverage for the static-caster shadow path.
//!
//! `static_casters_render_shadows` opens a real window and renders
//! `test_two_cubes.glb` with four fixed spot lights through the
//! orchestrator's `Frame::render_shadow_passes`: four depth-only shadow
//! passes run before the Cook-Torrance scene pass samples the depth table.
//! This is the only automated run of the orchestrator's shadow-pass
//! recording; the headless shadow coverage (pass-ordering smoke, occlusion
//! darkening, morph-caster frame) lives in `shadow_test.rs`.
//!
//! The windowed state stops after a fixed number of frames so it cannot
//! hang automation, and skips itself when no windowing system is available.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod common;

#[cfg(test)]
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::{path::Path, sync::Arc};

    use nalgebra::Point3;
    use rust_renderer::{
        asset::{
            asset_loader::AssetLoader,
            asset_types::scene_asset::SceneAsset,
            importer::gltf_importer::GltfImporter,
        },
        renderer::{
            drawable::draw_list::{DrawList, DrawableType},
            orchestrator::{RenderOrchestrator, RendererConfig},
            pipeline::key::{MainPassPipelineKey, PipelineKey},
            resources::{
                camera::{CameraPerspective, CameraPerspectiveBuilder},
                lighting::Light,
            },
            window::RendererState,
        },
    };
    use winit::window::Window;

    use crate::common;

    const FRAMES_TO_RENDER: u32 = 3;

    pub struct StaticShadowState {
        orchestrator: RenderOrchestrator,
        draw_list: DrawList,
        camera: CameraPerspective,
        lights: Vec<Light>,
        _loader: AssetLoader,
    }

    impl RendererState for StaticShadowState {
        async fn new(window: Arc<Window>) -> Self {
            let mut orchestrator = RenderOrchestrator::new(
                window,
                RendererConfig {
                    shadow: Some(common::shadow_config()),
                    ..Default::default()
                },
            )
            .await;
            assert_eq!(orchestrator.bindless().depth_texture_count(), 5);

            let mut loader = AssetLoader::new();
            loader
                .import(GltfImporter::new("resource/test_two_cubes.glb"))
                .expect("import should succeed");

            let draw_list = {
                let scene_name = GltfImporter::scene_subasset_name(
                    Path::new("resource/test_two_cubes.glb"),
                    0,
                )
                .expect("scene name should resolve");
                let scene = loader
                    .get::<SceneAsset>(&scene_name)
                    .expect("gltf scene asset should be present");
                let prepared = orchestrator
                    .prepare_scene(&loader, &scene)
                    .expect("failed to prepare the scene");
                prepared.draw_list
            };
            assert_eq!(draw_list.count(DrawableType::OpaqueStatic), 2);

            let lights = common::four_spots(Point3::new(0.0, 1.5, 0.0));
            let camera = CameraPerspectiveBuilder::new()
                .set_origin(Point3::new(0.0, 1.5, 9.0))
                .set_target(Point3::new(0.0, 1.5, 0.0))
                .set_vertical_fov(60.0)
                .build();

            Self {
                orchestrator,
                draw_list,
                camera,
                lights,
                _loader: loader,
            }
        }

        fn resize(&mut self, width: u32, height: u32) {
            self.orchestrator.resize(width, height);
        }

        fn render(&mut self) -> Result<(), ()> {
            let camera = self.camera.clone();
            let lights = &self.lights;

            self.draw_list
                .ensure_bound(self.orchestrator.device(), self.orchestrator.mesh_layout());
            {
                let (device, pipelines) = self.orchestrator.device_and_pipelines_mut();
                self.draw_list
                    .ensure_pipelines(device, pipelines, PipelineKey::CookTorrancePbr);
                self.draw_list
                    .ensure_pipelines(device, pipelines, PipelineKey::Shadow);
            }

            let draw_list = &self.draw_list;

            self.orchestrator.with_frame(|frame| {
                // Four active spots -> four depth-only passes into four maps.
                let assignments = frame.render_shadow_passes(draw_list, lights);
                assert_eq!(
                    assignments.active_count(),
                    4,
                    "all four valid spot lights should cast shadows"
                );

                frame.render_scene(
                    wgpu::Color {
                        r: 0.08,
                        g: 0.09,
                        b: 0.12,
                        a: 1.0,
                    },
                    |render_pass, gpu, scene| {
                        scene.camera.set_active_camera(camera);
                        scene.lighting.upload_lights_with_shadows(
                            gpu.queue(),
                            lights,
                            &assignments,
                        );
                        scene.bind_globals(gpu.device(), gpu.queue(), render_pass);
                        draw_list.draw_main_pass_with_program(
                            DrawableType::OpaqueStatic,
                            render_pass,
                            MainPassPipelineKey::CookTorrancePbr,
                        );
                    },
                );
            });

            Ok(())
        }
    }

    #[test]
    fn static_casters_render_shadows() {
        let _ = env_logger::try_init();

        let frames = common::run_windowed::<StaticShadowState>(FRAMES_TO_RENDER);
        assert_eq!(
            frames,
            Some(FRAMES_TO_RENDER),
            "the event loop should stop after the configured frame limit"
        );
    }
}
