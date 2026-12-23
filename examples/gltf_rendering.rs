use std::{path::Path, sync::Arc};

use nalgebra::{Point3, Rotation3, Unit, Vector3, Vector4};
use rust_renderer::{
    asset::{
        asset_loader::AssetLoader,
        asset_store::{ImportJob, ImportManifest, ManifestEntry},
        asset_types::{scene_asset::SceneAsset, texture_asset::TextureAsset},
        importer::{ColorSpace, gltf_importer::GltfImporter},
    }, renderer::{
        drawable::draw_list::{DrawList, DrawableType}, orchestrator::{RenderOrchestrator, RendererConfig}, pipeline::key::{MainPassPipelineKey, PipelineKey}, postfx::{
            bloom::BloomPass,
            tonemap::AcesTonemapPass
        }, resources::{
            bindless_handles::SampledTextureType,
            camera::{CameraPerspective, CameraPerspectiveBuilder, HasViewMatrix},
            lighting::{Light, LightKindEnum},
        }, scene::skybox::SkyboxManager, window::RendererState
    },
};
use winit::{application::ApplicationHandler, event::{KeyEvent, WindowEvent}, event_loop::{ActiveEventLoop, EventLoop}, keyboard::{KeyCode, PhysicalKey}, window::Window};

const GLTF_PATH: &str = "resource/DamagedHelmet.glb";

struct State {
    orchestrator: RenderOrchestrator,
    skybox: SkyboxManager,
    draw_list: DrawList,
    camera: CameraPerspective,
    light: Light,
    _loader: AssetLoader
}

impl State {
    /// Rotate the camera with a rotation in axis-angle (in degree) representation in the world space.
    pub fn rotate_camera_ws(&mut self, rotate_axis_angle: Vector3<f32>) {
        let angle = rotate_axis_angle.norm();
        let axis = rotate_axis_angle.normalize();

        let rotmat = Rotation3::from_axis_angle(&Unit::new_normalize(axis), angle.to_radians());
        let new_origin = rotmat.transform_point(&self.camera.get_underlying_camera().get_origin());
        let new_up = rotmat * self.camera.get_underlying_camera().get_up();
        self.camera = CameraPerspectiveBuilder::new().set_origin(new_origin).set_up(new_up).build();
    }

    /// Rotate the camera with a rotation in axis-angle (in degree) representation in the camera space.
    pub fn rotate_camera_cs(&mut self, rotate_axis_angle: Vector3<f32>) {
        let vec = Vector4::new(rotate_axis_angle.x, rotate_axis_angle.y, rotate_axis_angle.z, 0.0);
        let vec_ws = self.camera.get_view_matrix().try_inverse().expect("view matrix should be invertible") * vec;
        self.rotate_camera_ws(Vector3::new(vec_ws.x, vec_ws.y, vec_ws.z));
    }

    /// Rotate the directional light with an axis-angle (in degree) rotation.
    pub fn rotate_light_ws(&mut self, rotate_axis_angle: Vector3<f32>) {
        let angle = rotate_axis_angle.norm();
        let axis = rotate_axis_angle.normalize();

        let rotmat = Rotation3::from_axis_angle(&Unit::new_normalize(axis), angle.to_radians());
        match &mut self.light.light {
            LightKindEnum::Directional(d) => d.direction = rotmat * d.direction,
            _ => panic!("Light is not directional")
        };
    }
}

impl RendererState for State {
    async fn new(window: Arc<Window>) -> Self {
        let mut orchestrator = RenderOrchestrator::new(
            window,
            RendererConfig {
                request_srgb_surface: true,
                depth_format: wgpu::TextureFormat::Depth32Float,
                scene_format: Some(wgpu::TextureFormat::Rgba16Float),
                enable_postfx: true,
                ..Default::default()
            },
        ).await;

        let scene_format = orchestrator.scene_format();
        let camera_bgl = orchestrator.camera().get_bind_group_layout().clone();
        let bindless_bgl = orchestrator.bindless().get_bind_group_layout().clone();
        let skybox_sampler = orchestrator
            .upload_context()
            .upload_sampler(SkyboxManager::SAMPLER)
            .expect("failed to register the skybox sampler");
        let mut skybox = {
            let (device, pipelines) = orchestrator.device_and_pipelines_mut();
            SkyboxManager::new(
                device,
                &bindless_bgl,
                &camera_bgl,
                scene_format,
                wgpu::TextureFormat::Depth32Float,
                pipelines,
                skybox_sampler,
            )
        };
        {
            let mut postfx = orchestrator
                .postfx_build_context()
                .expect("postfx should be enabled");
            let bloom = BloomPass::new(&mut postfx);
            postfx.push_pass(bloom);
            let tonemap = AcesTonemapPass::new(&mut postfx);
            postfx.push_pass(tonemap);
        }

        // Load through the import manifest: on the first run the jobs are
        // imported and persisted; later runs load the cached containers unless a
        // source file or the importer changed.
        let mut loader = AssetLoader::new();
        let manifest_path = Path::new("resource/import_gltf_manifest.ff");
        let mut manifest = ImportManifest::load(manifest_path).expect("failed to load import manifest");
        if manifest.entries.is_empty() {
            manifest.entries = vec![
                ManifestEntry { job: ImportJob::gltf(GLTF_PATH), outputs: Vec::new() },
                ManifestEntry {
                    job: ImportJob::image_array(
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
                    ),
                    outputs: Vec::new(),
                },
            ];
            manifest.save(manifest_path).expect("failed to save import manifest");
        }
        loader.import_manifest(manifest_path).expect("failed to import manifest");

        let draw_list = {
            let scene_name = GltfImporter::scene_subasset_name(Path::new(GLTF_PATH), 0).expect("failed to resolve scene subasset name");
            let scene = loader.get::<SceneAsset>(&scene_name).expect("gltf scene asset should be present");
            let prepared = orchestrator
                .prepare_scene(&loader, &scene)
                .expect("failed to prepare the scene");
            log::info!("Scene plan: {}", prepared.report);
            prepared.draw_list
        };

        log::info!("Loaded {} static mesh batches.", draw_list.count(DrawableType::OpaqueStatic));

        let skybox_texture = {
            let texture = loader.get::<TextureAsset>("skybox").expect("skybox array asset should be present");
            orchestrator
                .upload_context()
                .upload_texture_with_view("skybox", &texture, SampledTextureType::Cube)
                .expect("failed to upload the skybox texture")
                .handle
        };
        skybox.set_texture(skybox_texture);

        let camera = CameraPerspectiveBuilder::new().set_origin(Point3::new(0.0, 0.0, 3.0)).build();

        // Scene lighting: a single directional light plus a faint ambient term.
        orchestrator.lighting_mut().set_ambient([0.03, 0.03, 0.03]);
        let light = Light::directional(Vector3::new(1.0, 0.0, 0.0), [1.0, 0.95, 0.9], 3.0);

        Self {
            orchestrator,
            skybox,
            draw_list,
            camera,
            light,
            _loader: loader
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.orchestrator.resize(width, height);
    }

    fn render(&mut self) -> Result<(), ()>{
        let camera = self.camera.clone();
        let light = self.light.clone();
        let skybox = &self.skybox;

        self.draw_list
            .ensure_bound(self.orchestrator.device(), self.orchestrator.mesh_layout());

        {
            let (device, pipelines) = self.orchestrator.device_and_pipelines_mut();
            self.draw_list
                .ensure_pipelines(device, pipelines, PipelineKey::CookTorrancePbr);
        }

        self.orchestrator.with_frame(|frame| {
            frame.render_scene(
                wgpu::Color {
                    r: 0.1,
                    g: 0.2,
                    b: 0.3,
                    a: 1.0,
                },
                |render_pass, gpu, scene| {
                    scene.camera.set_active_camera(camera);
                    scene.lighting.upload_lights(
                        gpu.queue(),
                        std::slice::from_ref(&light)
                    );
                    scene.bind_globals(gpu.device(), gpu.queue(), render_pass);
                    self.draw_list.draw_main_pass_with_program(DrawableType::OpaqueStatic, render_pass, MainPassPipelineKey::CookTorrancePbr);

                    skybox.draw_skybox(scene.pipelines, render_pass);
                },
            );
        });

        Ok(())
    }
}

// TODO: this handler duplicates `DefaultAppHandler` from the library. Extend
// the library handler with a keyboard-input hook and use it here instead.
struct MyAppState {
    state: Option<State>,
}

impl MyAppState {
    pub fn new() -> Self {
        Self {
            state: None,
        }
    }
}

impl ApplicationHandler<State> for MyAppState {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window_attributes = Window::default_attributes();
        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());
        self.state = Some(pollster::block_on(State::new(window)));
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: State) {
        self.state = Some(event);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let state = match &mut self.state {
            Some(canvas) => canvas,
            None => return,
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                // state.update();
                match state.render() {
                    Ok(_) => {}
                    Err(_) => {
                        event_loop.exit();
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        ..
                    },
                ..
            } => match (code, key_state.is_pressed()) {
                (KeyCode::Escape, true) => event_loop.exit(),
                (KeyCode::KeyA, _) => state.rotate_camera_cs(Vector3::new(0.0, -1.0, 0.0)),
                (KeyCode::KeyD, _) => state.rotate_camera_cs(Vector3::new(0.0,  1.0, 0.0)),
                (KeyCode::KeyW, _) => state.rotate_camera_cs(Vector3::new(-1.0, 0.0, 0.0)),
                (KeyCode::KeyS, _) => state.rotate_camera_cs(Vector3::new( 1.0, 0.0, 0.0)),
                (KeyCode::ArrowUp   , _) => state.rotate_light_ws(Vector3::new(-1.0, 0.0, 0.0)),
                (KeyCode::ArrowDown , _) => state.rotate_light_ws(Vector3::new( 1.0, 0.0, 0.0)),
                (KeyCode::ArrowLeft , _) => state.rotate_light_ws(Vector3::new(1.0, -1.0, 0.0)),
                (KeyCode::ArrowRight, _) => state.rotate_light_ws(Vector3::new(0.0,  1.0, 0.0)),
                _ => {}
            },
            _ => {}
        }
    }
}

fn main() {
    env_logger::init();

    let event_loop = EventLoop::<State>::with_user_event().build().expect("Failed to build event loop.");
    let mut app = MyAppState::new();
    event_loop.run_app(&mut app).unwrap();
}
