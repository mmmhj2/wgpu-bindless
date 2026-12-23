//! Headless GPU coverage for the shadow-map paths.
//!
//! Only behaviour that cannot be inferred from the library sources (or that
//! is already pinned by their CPU unit tests) is covered:
//!
//! - `shadow_passes_then_scene_pass_have_no_usage_conflict`: four depth-only
//!   shadow passes run before a scene pass that binds the bindless group
//!   exposing the depth table — the documented pass ordering must not trip
//!   wgpu's usage validation on a real device.
//! - `pbr_scene_darkens_shadowed_receiver`: the real Cook-Torrance shader
//!   darkens the occluded centre of a receiver while an unoccluded texel
//!   stays lit.
//! - `deformable_casters_share_the_deformed_buffer`: one frame in which the
//!   deformation compute pass runs first, then the shadow passes and the
//!   scene pass draw the same morph cube from its deformed vertex buffers.
//!
//! Slot allocation, shadow-map formats, the disabled-manager behaviour, the
//! depth-bias formula and depth-table slot distinctness are inferable from
//! `resources/shadow.rs`, `resources/bindless.rs` and the `SlotTable` unit
//! tests, and the morph cube's rig resolution and buffer counts are pinned
//! by `morph_rendering_test`; none of that is re-tested here.
//!
//! The windowed static-caster run lives in `shadow_windowed_test.rs`. Any
//! wgpu validation error aborts the tests.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod common;

#[cfg(test)]
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::path::Path;

    use nalgebra::{Point3, Vector3};
    use rust_renderer::{
        asset::{
            asset_loader::AssetLoader,
            asset_types::scene_asset::SceneAsset,
            importer::gltf_importer::GltfImporter,
        },
        renderer::{
            context::gpu_context::GpuContext,
            drawable::{
                draw_list::{DrawList, DrawableType},
                drawable_mesh_traits::DrawableMesh,
            },
            pipeline::{
                compute_library::ComputePipelineLibrary,
                key::{MainPassPipelineKey, PipelineKey},
                library::{PipelineLibrary, SceneBindGroupLayouts},
                pbr_material::PBRMaterial,
                rasterizer_pipeline::UseRasterizerPipeline,
                vertex_streams::VertexStreamsDescriptor,
            },
            resources::{
                bindless::BindlessResources,
                camera::{CameraManager, CameraPerspectiveBuilder},
                gpu_asset_store::{GpuAssetStore, SceneUploadContext},
                lighting::{Light, LightingManager},
                mesh_layout::{MeshLayout, ModelMatrixBindingSource},
                scene_plan::ScenePlanner,
                shadow::{ShadowConfig, ShadowManager},
            },
            scene::graph::SceneGraph,
            upload::{UploadContext, buffer::upload_buffer},
        },
    };

    use crate::common;

    fn create_device() -> GpuContext {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("failed to create Vulkan device");
        gpu
    }

    fn color_target(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    fn depth_target(
        device: &wgpu::Device,
        label: &str,
        size: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    fn readback_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let unpadded = width * 4;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow test readback"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| {
                result.expect("readback mapping should succeed");
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll should succeed");

        let mapped = staging.slice(..).get_mapped_range();
        let mut pixels = Vec::with_capacity((unpadded * height) as usize);
        for row in 0..height as usize {
            let start = row * padded as usize;
            pixels.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        pixels
    }

    fn pixel(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let offset = ((y * width + x) * 4) as usize;
        [
            pixels[offset],
            pixels[offset + 1],
            pixels[offset + 2],
            pixels[offset + 3],
        ]
    }

    fn identity_model_bind_group(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_layout: &MeshLayout,
        label: &str,
    ) -> wgpu::BindGroup {
        let identity: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let model_buffer = upload_buffer(
            device,
            queue,
            label,
            wgpu::BufferUsages::STORAGE,
            &[identity],
        )
        .expect("identity model buffer");
        mesh_layout.create_model_matrix_bind_group(device, label, &model_buffer)
    }

    /// Minimal usage-conflict smoke: the documented pass ordering (shadow
    /// passes first, then a scene pass that binds the bindless group exposing
    /// the depth table) must validate on a real device.
    #[test]
    fn shadow_passes_then_scene_pass_have_no_usage_conflict() {
        let gpu = create_device();
        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);
        let shadow = ShadowManager::new(
            device,
            &mut bindless,
            Some(ShadowConfig {
                map_size: 64,
                ..Default::default()
            }),
        );

        let camera = CameraManager::new(device);
        let lighting = LightingManager::new(device, &shadow);
        let mesh_layout = MeshLayout::new(device);
        let mut pipelines = PipelineLibrary::build_default(
            device,
            &SceneBindGroupLayouts {
                bindless: bindless.get_bind_group_layout(),
                camera: camera.get_bind_group_layout(),
                lighting: lighting.get_bind_group_layout(),
                mesh: mesh_layout.get_bind_group_layout(),
                shadow_pass: shadow.pass_bind_group_layout(),
            },
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Depth32Float,
        );
        let shadow_pipeline = pipelines.get_or_create(
            device,
            PipelineKey::Shadow,
            VertexStreamsDescriptor::POSITION_ONLY,
        );

        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let position_buffer = upload_buffer(
            device,
            queue,
            "shadow test positions",
            wgpu::BufferUsages::VERTEX,
            &positions,
        )
        .expect("position buffer");
        let model_bind_group =
            identity_model_bind_group(device, queue, &mesh_layout, "shadow test model");

        let (_color, color_view) = color_target(device, "shadow test scene color", 64, 64);
        let (_scene_depth, scene_depth_view) = depth_target(device, "shadow test scene depth", 64);

        let mut encoder = device.create_command_encoder(&Default::default());

        // Four depth-only shadow passes, each writing its own shadow map.
        for shadow_index in 0..4usize {
            let depth_view = shadow.map_depth_view(shadow_index).unwrap();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow test depth-only pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_rasterizer_pipeline(shadow_pipeline);
            pass.set_bind_group(0, shadow.pass_bind_group(), &[]);
            pass.set_bind_group(1, &model_bind_group, &[]);
            let index = shadow_index as u32;
            pass.set_immediates(0, bytemuck::bytes_of(&index));
            pass.set_vertex_buffer(0, position_buffer.slice(..));
            pass.draw(0..3, 0..1);
        }

        // A later scene pass binds group 0 (which exposes all four depth
        // maps) only after the shadow passes have ended.
        {
            let bindless_bind_group = bindless.get_bind_group(device);
            let mut scene = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow test scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            scene.set_bind_group(0, &bindless_bind_group, &[]);
        }

        queue.submit(Some(encoder.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll should succeed");
    }

    const RECEIVER_POSITIONS: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    const QUAD_COLORS: [[f32; 4]; 6] = [[1.0, 1.0, 1.0, 1.0]; 6];
    const QUAD_NORMALS: [[f32; 3]; 6] = [[0.0, 0.0, 1.0]; 6];
    const QUAD_TANGENTS: [[f32; 4]; 6] = [[1.0, 0.0, 0.0, 1.0]; 6];
    const QUAD_UV0: [[f32; 2]; 6] = [[0.0, 0.0]; 6];

    /// A 1x1 quad halfway between the light and the receiver, covering the
    /// centre of the receiver when projected from the light.
    const OCCLUDER_POSITIONS: [[f32; 3]; 6] = [
        [-0.5, -0.5, 1.0],
        [0.5, -0.5, 1.0],
        [0.5, 0.5, 1.0],
        [-0.5, -0.5, 1.0],
        [0.5, 0.5, 1.0],
        [-0.5, 0.5, 1.0],
    ];

    #[test]
    fn pbr_scene_darkens_shadowed_receiver() {
        let gpu = create_device();
        let device = gpu.device();
        let queue = gpu.queue();

        let mut bindless = BindlessResources::new(device, queue);
        let shadow = ShadowManager::new(
            device,
            &mut bindless,
            Some(ShadowConfig {
                map_size: 64,
                normal_bias_texels: 0.0,
                near_plane: 0.05,
                depth_bias: 0.0,
            }),
        );
        let mut camera = CameraManager::new(device);
        let mut lighting = LightingManager::new(device, &shadow);
        lighting.set_ambient([0.0, 0.0, 0.0]);
        let mesh_layout = MeshLayout::new(device);
        // Deliberately give the scene a depth format different from
        // `DEFAULT_SHADOW_DEPTH_FORMAT`: the shadow pipeline must stay fixed to
        // `Depth32Float` because every shadow map uses that format.
        let mut pipelines = PipelineLibrary::build_default(
            device,
            &SceneBindGroupLayouts {
                bindless: bindless.get_bind_group_layout(),
                camera: camera.get_bind_group_layout(),
                lighting: lighting.get_bind_group_layout(),
                mesh: mesh_layout.get_bind_group_layout(),
                shadow_pass: shadow.pass_bind_group_layout(),
            },
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Depth24Plus,
        );

        let material =
            PBRMaterial::create_from_views(device, &mut bindless, None, None, None)
                .expect("default material should exist");

        camera.set_active_camera(
            CameraPerspectiveBuilder::new()
                .set_origin(Point3::new(0.0, 0.0, 5.0))
                .set_target(Point3::origin())
                .set_aspect(1.0)
                .build(),
        );
        let lights = [Light::spot(
            Point3::new(0.0, 0.0, 3.0),
            Vector3::new(0.0, 0.0, -1.0),
            [1.0, 1.0, 1.0],
            8.0,
            10.0,
            0.2,
            0.6,
        )];

        let vertex = wgpu::BufferUsages::VERTEX;
        let position_buffer =
            upload_buffer(device, queue, "receiver positions", vertex, &RECEIVER_POSITIONS)
                .expect("receiver positions");
        let color_buffer =
            upload_buffer(device, queue, "receiver colors", vertex, &QUAD_COLORS)
                .expect("receiver colors");
        let normal_buffer =
            upload_buffer(device, queue, "receiver normals", vertex, &QUAD_NORMALS)
                .expect("receiver normals");
        let tangent_buffer =
            upload_buffer(device, queue, "receiver tangents", vertex, &QUAD_TANGENTS)
                .expect("receiver tangents");
        let uv0_buffer = upload_buffer(device, queue, "receiver uv0", vertex, &QUAD_UV0)
            .expect("receiver uv0");
        let occluder_buffer = upload_buffer(
            device,
            queue,
            "shadow occluder positions",
            vertex,
            &OCCLUDER_POSITIONS,
        )
        .expect("occluder positions");

        let model_bind_group =
            identity_model_bind_group(device, queue, &mesh_layout, "shadow sampling model");

        let (color, color_view) = color_target(device, "shadow sampling color", 64, 64);
        let scene_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow sampling scene depth"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let scene_depth_view = scene_depth.create_view(&Default::default());

        let assignments = shadow.update_lights(queue, &lights);
        assert_eq!(assignments.active_count(), 1);
        assert_eq!(assignments.shadow_index(0), Some(0));

        let mut encoder = device.create_command_encoder(&Default::default());

        // Shadow pass: draw only the occluder into shadow map 0.
        {
            let shadow_pipeline = pipelines.get_or_create(
                device,
                PipelineKey::Shadow,
                VertexStreamsDescriptor::POSITION_ONLY,
            );
            let map_view = shadow.map_depth_view(0).expect("shadow map 0");
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow sampling depth pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: map_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rp.set_rasterizer_pipeline(shadow_pipeline);
            rp.set_bind_group(0, shadow.pass_bind_group(), &[]);
            rp.set_bind_group(1, &model_bind_group, &[]);
            let shadow_index = 0u32;
            rp.set_immediates(0, bytemuck::bytes_of(&shadow_index));
            rp.set_vertex_buffer(0, occluder_buffer.slice(..));
            rp.draw(0..6, 0..1);
        }

        // Main scene pass: draw the receiver with the real PBR shader.
        {
            lighting.upload_lights_with_shadows(queue, &lights, &assignments);
            let bindless_bg = bindless.get_bind_group(device);
            let camera_bg = camera.prepare(queue);
            let lighting_bg = lighting.get_bind_group();
            let pbr_pipeline = pipelines.get_or_create(
                device,
                PipelineKey::CookTorrancePbr,
                VertexStreamsDescriptor::FULL,
            );
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow sampling pbr pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rp.set_rasterizer_pipeline(pbr_pipeline);
            rp.set_bind_group(0, &bindless_bg, &[]);
            rp.set_bind_group(1, camera_bg, &[]);
            rp.set_bind_group(2, lighting_bg, &[]);
            rp.set_bind_group(3, Some(&model_bind_group), &[]);
            rp.set_immediates(0, &material.as_u8_arr());
            rp.set_vertex_buffer(0, position_buffer.slice(..));
            rp.set_vertex_buffer(1, color_buffer.slice(..));
            rp.set_vertex_buffer(2, normal_buffer.slice(..));
            rp.set_vertex_buffer(3, tangent_buffer.slice(..));
            rp.set_vertex_buffer(4, uv0_buffer.slice(..));
            rp.draw(0..6, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll should succeed");

        let pixels = readback_rgba8(device, queue, &color, 64, 64);
        // Centre of the receiver is covered by the occluder's projection.
        let shadowed = pixel(&pixels, 64, 32, 32);
        // World (0.859, 0.859, 0) is outside the occluder's projected radius
        // (~0.75 at the receiver plane) but still inside the quad.
        let lit = pixel(&pixels, 64, 37, 26);
        assert!(
            shadowed[0] <= 8 && shadowed[1] <= 8 && shadowed[2] <= 8,
            "the occluded centre must be dark, got {shadowed:?}"
        );
        assert!(
            lit[0] > 80 && lit[1] > 80 && lit[2] > 80,
            "the unoccluded texel must be lit, got {lit:?}"
        );
    }

    #[test]
    fn deformable_casters_share_the_deformed_buffer() {
        let _ = env_logger::try_init();

        // Import from the repository resource directory: generated `.asset`
        // containers are untracked build output written next to the source.
        let glb = Path::new("resource/AnimatedMorphCube.glb");
        let mut loader = AssetLoader::new();
        loader
            .import(GltfImporter::new(glb))
            .expect("morph glTF import should succeed");

        let gpu = create_device();
        let device = gpu.device();
        let queue = gpu.queue();

        let mut bindless = BindlessResources::new(device, queue);
        let shadow = ShadowManager::new(device, &mut bindless, Some(common::shadow_config()));
        let mut camera_manager = CameraManager::new(device);
        let mut lighting = LightingManager::new(device, &shadow);
        lighting.set_ambient([0.02, 0.02, 0.02]);
        let mesh_layout = MeshLayout::new(device);
        let mut pipelines = PipelineLibrary::build_default(
            device,
            &SceneBindGroupLayouts {
                bindless: bindless.get_bind_group_layout(),
                camera: camera_manager.get_bind_group_layout(),
                lighting: lighting.get_bind_group_layout(),
                mesh: mesh_layout.get_bind_group_layout(),
                shadow_pass: shadow.pass_bind_group_layout(),
            },
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Depth32Float,
        );
        let compute = ComputePipelineLibrary::new(device, bindless.get_bind_group_layout());

        let mut draw_list = {
            let scene_name =
                GltfImporter::scene_subasset_name(glb, 0).expect("scene name should resolve");
            let scene = loader
                .get::<SceneAsset>(&scene_name)
                .expect("scene asset should be present");
            let graph = SceneGraph::from_asset(&scene);
            let plan = ScenePlanner::new(&loader)
                .plan(&graph)
                .expect("scene planning should succeed");
            let mut ctx = SceneUploadContext::new(
                UploadContext::new(device, queue, &mut bindless),
                &loader,
            );
            GpuAssetStore::new()
                .execute(&mut ctx, &plan)
                .expect("scene preparation should succeed")
                .draw_list
        };

        draw_list
            .ensure_bound(device, &mesh_layout)
            .ensure_deformation_bound(device, &compute);
        draw_list.ensure_pipelines(device, &mut pipelines, PipelineKey::CookTorrancePbr);
        draw_list.ensure_pipelines(device, &mut pipelines, PipelineKey::Shadow);
        // Re-ensuring PBR must not drop the Shadow plan; both programs stay
        // cached on the same drawable.
        draw_list.ensure_pipelines(device, &mut pipelines, PipelineKey::CookTorrancePbr);
        {
            let mesh = &draw_list.get_skinned_meshes()[0];
            let pbr = mesh.binding_plan(PipelineKey::CookTorrancePbr);
            let shadow_plan = mesh.binding_plan(PipelineKey::Shadow);
            assert_eq!(pbr.program, PipelineKey::CookTorrancePbr);
            assert_eq!(shadow_plan.program, PipelineKey::Shadow);
            assert_eq!(
                pbr.slots.len(),
                5,
                "the PBR program consumes all five vertex streams"
            );
            assert_eq!(
                shadow_plan.slots.len(),
                1,
                "the shadow program only consumes the deformed position stream"
            );
        }

        let size = 64u32;
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow deformable scene color"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color.create_view(&Default::default());
        let scene_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow deformable scene depth"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let scene_depth_view = scene_depth.create_view(&Default::default());

        let camera_perspective = CameraPerspectiveBuilder::new()
            .set_origin(Point3::new(0.0, 1.4, 4.2))
            .set_target(Point3::origin())
            .set_vertical_fov(60.0)
            .build();
        camera_manager.set_active_camera(camera_perspective);
        let lights = common::four_spots(Point3::origin());

        // One frame: deform the vertices once, then the four depth-only
        // shadow passes and the scene pass draw the same deformed cube.
        draw_list.animations_mut().update(1.0 / 30.0);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("shadow deformable encoder"),
        });
        {
            let bindless_bg = bindless.get_bind_group(device);
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shadow deformable deformation"),
                timestamp_writes: None,
            });
            cp.set_bind_group(0, Some(&bindless_bg), &[]);
            draw_list.record_deformation(&mut cp, &compute);
        }

        let assignments = shadow.update_lights(queue, &lights);
        assert_eq!(assignments.active_count(), 4);
        for (shadow_index, _) in assignments.active() {
            let depth_view = shadow
                .map_depth_view(shadow_index)
                .expect("active shadow slot has a map");
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow deformable depth-only pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rp.set_bind_group(0, shadow.pass_bind_group(), &[]);
            draw_list.draw_shadow_pass(&mut rp, shadow_index as u32);
        }

        lighting.upload_lights_with_shadows(queue, &lights, &assignments);
        {
            let bindless_bg = bindless.get_bind_group(device);
            let camera_bg = camera_manager.prepare(queue);
            let lighting_bg = lighting.get_bind_group();
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow deformable scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rp.set_bind_group(0, &bindless_bg, &[]);
            rp.set_bind_group(1, camera_bg, &[]);
            rp.set_bind_group(2, lighting_bg, &[]);
            draw_list.draw_main_pass_with_program(
                DrawableType::OpaqueSkinned,
                &mut rp,
                MainPassPipelineKey::CookTorrancePbr,
            );
        }

        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll should succeed");
    }
}
