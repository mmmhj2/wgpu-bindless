//! Bindless shadow-map demo: four coloured spot lights casting shadows on the
//! DamagedHelmet scene.
//!
//! Every spot light owns an independent `Depth32Float` shadow map registered in
//! the dedicated bindless depth table. The main scene samples those maps with
//! `textureLoad` and a software 3x3 PCF, while the shadow passes write depth
//! through the fixed-function depth-only pipeline.
//!
//! A large immediate-mode plane receives the spot light pools but is never
//! recorded in the shadow pass, so it demonstrates receivers that are not
//! casters without touching the asset schema.

use std::{num::NonZero, path::Path, sync::Arc, time::Instant};

use nalgebra::Point3;

use rust_renderer::{
    app::DefaultAppHandler,
    asset::{
        asset_loader::AssetLoader,
        asset_store::{ImportJob, ImportManifest, ManifestEntry},
        asset_types::{
            scene_asset::SceneAsset,
            texture_asset::{TexelData, TextureAsset, TextureDimension, TextureFormat},
        },
        importer::{ColorSpace, gltf_importer::GltfImporter},
    },
    renderer::{
        drawable::{
            draw_list::{DrawList, DrawableType},
            drawable_mesh_traits::DrawableMesh,
            immediate_mesh::{ImmediateMesh, ImmediateMeshBuilder},
        },
        orchestrator::{RenderOrchestrator, RendererConfig},
        pipeline::{key::{MainPassPipelineKey, PipelineKey}, pbr_material::PBRMaterial},
        postfx::{bloom::BloomPass, tonemap::AcesTonemapPass},
        resources::{
            bindless_handles::SampledTextureType,
            camera::{CameraPerspective, CameraPerspectiveBuilder},
            lighting::{Light, LightKindEnum},
            shadow::{MAX_SHADOWED_SPOT_LIGHTS, ShadowConfig},
        },
        scene::skybox::SkyboxManager,
        window::RendererState,
    },
};
use winit::{event_loop::EventLoop, window::Window};

const GLTF_PATH: &str = "resource/DamagedHelmet.glb";
const MANIFEST_PATH: &str = "resource/import_gltf_manifest.ff";

/// Number of shadowed spot lights. Change it to 3 to compare; the assignment
/// order matches the light order below, so the first `SHADOW_LIGHT_COUNT` lights
/// are the ones casting shadows.
const SHADOW_LIGHT_COUNT: usize = 4;

/// Index of the light that slowly orbits the scene. `usize::MAX` keeps every
/// light static.
const ORBIT_LIGHT_INDEX: usize = 3;
const ORBIT_RADIUS: f32 = 2.8;
const ORBIT_HEIGHT: f32 = 1.5;
const ORBIT_SPEED: f32 = 0.25;
const ORBIT_START_ANGLE: f32 = 3.6;

const PLANE_Y: f32 = -1.3;
const PLANE_HALF_EXTENT: f32 = 8.0;

struct State {
    orchestrator: RenderOrchestrator,
    skybox: SkyboxManager,
    draw_list: DrawList,
    /// Large receiver plane. It is drawn separately from the draw list so the
    /// shadow pass never sees it as a caster.
    plane: ImmediateMesh,
    camera: CameraPerspective,
    lights: Vec<Light>,
    last_tick: Instant,
    orbit_angle: f32,
    _loader: AssetLoader,
}

/// Build the static spot light definitions around the helmet.
fn build_lights() -> Vec<Light> {
    let target = Point3::new(0.0, 0.0, 0.0);

    let definitions = [
        // position, colour, intensity, range, inner cone, outer cone
        (
            Point3::new(-2.6, 2.2, 2.4),
            [1.0, 0.45, 0.2],
            16.0,
            14.0,
            0.12,
            0.32,
        ),
        (
            Point3::new(2.6, 2.2, 2.4),
            [0.2, 0.5, 1.0],
            16.0,
            14.0,
            0.12,
            0.32,
        ),
        (
            Point3::new(0.0, 2.8, -2.6),
            [0.25, 1.0, 0.4],
            16.0,
            14.0,
            0.12,
            0.32,
        ),
        (
            Point3::new(
                ORBIT_RADIUS * ORBIT_START_ANGLE.cos(),
                ORBIT_HEIGHT,
                ORBIT_RADIUS * ORBIT_START_ANGLE.sin(),
            ),
            [1.0, 0.9, 0.6],
            16.0,
            14.0,
            0.12,
            0.32,
        ),
    ];

    definitions
        .iter()
        .take(SHADOW_LIGHT_COUNT.min(MAX_SHADOWED_SPOT_LIGHTS))
        .map(|&(position, color, intensity, range, inner_cone, outer_cone)| {
            let direction = (target - position).normalize();
            Light::spot(
                position,
                direction,
                color,
                intensity,
                range,
                inner_cone,
                outer_cone,
            )
        })
        .collect()
}

/// Move the orbiting light along a circle around `target`, keeping it aimed at
/// the centre. Only its position/direction change; its shadow slot stays the
/// same because light order is stable.
fn update_orbit_light(light: &mut Light, angle: f32) {
    let LightKindEnum::Spot(spot) = &mut light.light else {
        return;
    };
    let position = Point3::new(
        ORBIT_RADIUS * angle.cos(),
        ORBIT_HEIGHT,
        ORBIT_RADIUS * angle.sin(),
    );
    spot.position = position;
    spot.direction = (-position.coords).normalize();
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
                shadow: Some(ShadowConfig::default()),
                ..Default::default()
            },
        )
        .await;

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
        // imported and persisted; later runs load the cached containers unless
        // a source file or the importer changed.
        let mut loader = AssetLoader::new();
        let manifest_path = Path::new(MANIFEST_PATH);
        let mut manifest =
            ImportManifest::load(manifest_path).expect("failed to load import manifest");
        if manifest.entries.is_empty() {
            manifest.entries = vec![
                ManifestEntry {
                    job: ImportJob::gltf(GLTF_PATH),
                    outputs: Vec::new(),
                },
                ManifestEntry {
                    job: ImportJob::image_array(
                        Some(String::from("skybox")),
                        [
                            "resource/skybox/right.jpg",
                            "resource/skybox/left.jpg",
                            "resource/skybox/top.jpg",
                            "resource/skybox/bottom.jpg",
                            "resource/skybox/front.jpg",
                            "resource/skybox/back.jpg",
                        ],
                        ColorSpace::Srgb,
                    ),
                    outputs: Vec::new(),
                },
            ];
            manifest
                .save(manifest_path)
                .expect("failed to save import manifest");
        }
        loader
            .import_manifest(manifest_path)
            .expect("failed to import manifest");

        let draw_list = {
            let scene_name = GltfImporter::scene_subasset_name(Path::new(GLTF_PATH), 0)
                .expect("failed to resolve scene subasset name");
            let scene = loader
                .get::<SceneAsset>(&scene_name)
                .expect("gltf scene asset should be present");
            let prepared = orchestrator
                .prepare_scene(&loader, &scene)
                .expect("failed to prepare the scene");
            log::info!("Scene plan: {}", prepared.report);
            prepared.draw_list
        };

        log::info!(
            "Loaded {} static mesh batches.",
            draw_list.count(DrawableType::OpaqueStatic)
        );

        let skybox_texture = {
            let texture = loader
                .get::<TextureAsset>("skybox")
                .expect("skybox array asset should be present");
            orchestrator
                .upload_context()
                .upload_texture_with_view("skybox", &texture, SampledTextureType::Cube)
                .expect("failed to upload the skybox texture")
                .handle
        };
        skybox.set_texture(skybox_texture);

        // A matte receiver material: white diffuse, default normal map and an
        // MRAO texel with full occlusion, no metalness and half roughness.
        let (mrao_handle, mrao_sampler) = {
            let one = NonZero::new(1).unwrap();
            let mrao = TextureAsset {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureDimension::d2(one, one),
                sampler: Default::default(),
                texels: TexelData::Plain(vec![255u8, 0, 128, 255].into_boxed_slice()),
            };
            let mut upload = orchestrator.upload_context();
            let binding = upload
                .upload_texture("shadow demo plane mrao", &mrao)
                .expect("failed to upload the plane material texture");
            (binding.handle, binding.sampler)
        };
        let plane_material = {
            let bindless = orchestrator.bindless();
            PBRMaterial::new(
                bindless.get_white_texture(),
                bindless.get_default_bump_texture(),
                mrao_handle,
                bindless.get_default_sampler(),
                bindless.get_default_sampler(),
                mrao_sampler,
            )
        };

        // Build the receiver plane once. It lives outside the draw list, so the
        // depth-only shadow pass never records it as a caster.
        let mut plane = {
            let device = orchestrator.device();
            let queue = orchestrator.queue();
            let mut builder = ImmediateMeshBuilder::new_with_material(plane_material);
            builder.color3f([1.0, 1.0, 1.0]);
            builder.normal3f([0.0, 1.0, 0.0]);
            builder.tangent4f([1.0, 0.0, 0.0, 1.0]);

            let corners: [[f32; 3]; 4] = [
                [-PLANE_HALF_EXTENT, PLANE_Y, -PLANE_HALF_EXTENT],
                [-PLANE_HALF_EXTENT, PLANE_Y, PLANE_HALF_EXTENT],
                [PLANE_HALF_EXTENT, PLANE_Y, PLANE_HALF_EXTENT],
                [PLANE_HALF_EXTENT, PLANE_Y, -PLANE_HALF_EXTENT],
            ];
            for index in [0usize, 1, 2, 0, 2, 3] {
                let position = corners[index];
                builder.texcoord2f([
                    (position[0] / PLANE_HALF_EXTENT) * 0.5 + 0.5,
                    (position[2] / PLANE_HALF_EXTENT) * 0.5 + 0.5,
                ]);
                builder.vertex3f(position);
            }
            builder.commit(device, queue, orchestrator.mesh_layout())
        };
        {
            let (device, pipelines) = orchestrator.device_and_pipelines_mut();
            plane.ensure_pipelines(device, pipelines, PipelineKey::CookTorrancePbr);
        }

        let camera = CameraPerspectiveBuilder::new()
            .set_origin(Point3::new(0.0, 2.0, 4.4))
            .set_target(Point3::new(0.0, 0.1, 0.0))
            .build();

        orchestrator.lighting_mut().set_ambient([0.015, 0.015, 0.015]);
        let lights = build_lights();

        // One-shot diagnostics: how many maps exist, which depth slots they
        // occupy and that they did not consume filterable 2D slots.
        {
            let shadow = orchestrator.shadow();
            let map_size = shadow.config().map(|config| config.map_size).unwrap_or(0);
            let slots: Vec<u32> = (0..shadow.map_count().map_or(0, NonZero::get))
                .filter_map(|index| shadow.map(index))
                .map(|map| map.bindless_handle().index() as u32)
                .collect();
            log::info!("shadow maps = {}", shadow.map_count().map_or(0, NonZero::get));
            log::info!("map_size = {map_size}");
            log::info!(
                "dedicated depth table: {} entries, shadow map slots {slots:?}; filterable 2D bindless slots = {} (shadow maps excluded)",
                orchestrator.bindless().depth_texture_count(),
                orchestrator
                    .bindless()
                    .sampled_texture_count_of(SampledTextureType::D2),
            );
        }

        Self {
            orchestrator,
            skybox,
            draw_list,
            plane,
            camera,
            lights,
            last_tick: Instant::now(),
            orbit_angle: ORBIT_START_ANGLE,
            _loader: loader,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.orchestrator.resize(width, height);
    }

    fn render(&mut self) -> Result<(), ()> {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32();
        self.last_tick = now;

        if ORBIT_LIGHT_INDEX < self.lights.len() {
            self.orbit_angle = (self.orbit_angle + dt * ORBIT_SPEED) % std::f32::consts::TAU;
            update_orbit_light(&mut self.lights[ORBIT_LIGHT_INDEX], self.orbit_angle);
        }

        let camera = self.camera.clone();
        let lights = &self.lights;
        let skybox = &self.skybox;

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
        let plane = &self.plane;

        self.orchestrator.with_frame(|frame| {
            // All shadow passes must be recorded before the main scene pass,
            // which is the only pass that binds the bindless group exposing the
            // shadow maps as sampled depth textures.
            let assignments = frame.render_shadow_passes(draw_list, lights);

            frame.render_scene(
                wgpu::Color {
                    r: 0.06,
                    g: 0.07,
                    b: 0.1,
                    a: 1.0,
                },
                |render_pass, gpu, scene| {
                    scene.camera.set_active_camera(camera);
                    scene
                        .lighting
                        .upload_lights_with_shadows(gpu.queue(), lights, &assignments);
                    scene.bind_globals(gpu.device(), gpu.queue(), render_pass);

                    draw_list.draw_main_pass_with_program(
                        DrawableType::OpaqueStatic,
                        render_pass,
                        MainPassPipelineKey::CookTorrancePbr,
                    );
                    plane.draw_with_program(
                        render_pass,
                        MainPassPipelineKey::CookTorrancePbr,
                    );

                    skybox.draw_skybox(scene.pipelines, render_pass);
                },
            );
        });

        Ok(())
    }
}

fn main() {
    env_logger::init();

    let event_loop = EventLoop::<State>::with_user_event()
        .build()
        .expect("Failed to build event loop.");
    let mut app = DefaultAppHandler::new();
    event_loop.run_app(&mut app).unwrap();
}
