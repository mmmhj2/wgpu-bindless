//! Headless GPU coverage for the shadow-map infrastructure: the dedicated
//! depth bindless table, the shadow uniform/bind groups and the depth-only
//! shadow pipeline.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use rust_renderer::renderer::{
        context::gpu_context::GpuContext,
        pipeline::{
            key::PipelineKey,
            library::{PipelineLibrary, SceneBindGroupLayouts},
            rasterizer_pipeline::UseRasterizerPipeline,
            vertex_streams::VertexStreamsDescriptor,
        },
        resources::{
            bindless::BindlessResources,
            camera::CameraManager,
            lighting::LightingManager,
            mesh_layout::{MeshLayout, ModelMatrixBindingSource},
            shadow::{ShadowConfig, ShadowManager},
        },
        upload::buffer::upload_buffer,
    };
    use wgpu::util::DeviceExt;

    fn create_device() -> GpuContext {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("failed to create Vulkan device");
        gpu
    }

    fn small_config() -> ShadowConfig {
        ShadowConfig {
            map_size: 64,
            ..Default::default()
        }
    }

    #[test]
    fn shadow_manager_registers_four_distinct_depth_maps() {
        let gpu = create_device();
        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);

        assert_eq!(bindless.depth_texture_count(), 1, "slot-0 placeholder");
        let color_2d_before = bindless.sampled_texture_count_of(
            rust_renderer::renderer::resources::bindless_handles::SampledTextureType::D2,
        );

        let shadow = ShadowManager::new(device, &mut bindless, Some(small_config()));
        assert!(shadow.is_enabled());
        assert_eq!(shadow.map_count().unwrap().get(), 4);
        assert_eq!(bindless.depth_texture_count(), 5);
        assert_eq!(
            bindless.sampled_texture_count_of(
                rust_renderer::renderer::resources::bindless_handles::SampledTextureType::D2,
            ),
            color_2d_before,
            "shadow maps must not consume filterable 2D slots",
        );

        let handles: Vec<_> = (0..4)
            .map(|i| shadow.map(i).expect("map exists").bindless_handle())
            .collect();
        for (i, handle) in handles.iter().enumerate() {
            assert_eq!(handle.index(), i + 1, "shadow maps use depth slots 1..4");
            assert!(bindless.shadowmap_texture(*handle).is_ok());
        }
        for i in 0..4 {
            let map = shadow.map(i).expect("map exists");
            assert_eq!(map.depth_texture().format(), wgpu::TextureFormat::Depth32Float);
            assert!(map.depth_texture().usage().contains(
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            ));
            assert!(shadow.map_depth_view(i).is_some());
        }

        // Registering depth views invalidates the cached bind group; rebuilding
        // it with the placeholder and the four maps must pass validation.
        let _bind_group = bindless.get_bind_group(device);
        let _again = bindless.get_bind_group(device);

        // The default (disabled) manager allocates no depth slot at all.
        let mut bindless2 = BindlessResources::new(device, queue);
        let disabled = ShadowManager::new(device, &mut bindless2, None);
        assert!(!disabled.is_enabled());
        assert!(disabled.map_count().is_none());
        assert_eq!(bindless2.depth_texture_count(), 1);
    }

    #[test]
    fn shadow_passes_then_scene_pass_have_no_usage_conflict() {
        let gpu = create_device();
        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);
        let shadow = ShadowManager::new(device, &mut bindless, Some(small_config()));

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

        for streams in [
            VertexStreamsDescriptor::POSITION_ONLY,
            VertexStreamsDescriptor::FULL,
        ] {
            pipelines.get_or_create(device, PipelineKey::Shadow, streams);
            pipelines.get_or_create(device, PipelineKey::CookTorrancePbr, streams);
        }

        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let position_buffer = upload_buffer(
            device,
            queue,
            "shadow test positions",
            wgpu::BufferUsages::VERTEX,
            &positions,
        )
        .expect("position buffer");
        let identity: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let model_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow test model"),
            contents: bytemuck::bytes_of(&identity),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let model_bind_group = mesh_layout.create_model_matrix_bind_group(
            device,
            "shadow test model bind group",
            &model_buffer,
        );

        let color_format = wgpu::TextureFormat::Rgba8Unorm;
        let size = 64;
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow test scene color"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color.create_view(&Default::default());
        let scene_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow test scene depth"),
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

        let mut encoder = device.create_command_encoder(&Default::default());

        // Four depth-only shadow passes, each writing its own shadow map.
        {
            let shadow_pipeline = pipelines
                .get(
                    PipelineKey::Shadow,
                    VertexStreamsDescriptor::POSITION_ONLY,
                    rust_renderer::renderer::pipeline::key::PipelineLayoutKey::Shadow,
                )
                .expect("shadow pipeline after get_or_create");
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
        }

        // A later scene pass binds group 0 (which exposes all four depth maps)
        // only after the shadow passes have ended.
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
        let _ = color_view;
    }

    #[test]
    fn disabled_shadow_manager_keeps_bind_group_and_pipelines_valid() {
        let gpu = create_device();
        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);
        let shadow = ShadowManager::new(device, &mut bindless, None);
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
        pipelines.get_or_create(device, PipelineKey::Shadow, VertexStreamsDescriptor::FULL);
        pipelines.get_or_create(device, PipelineKey::CookTorrancePbr, VertexStreamsDescriptor::FULL);
        let _ = bindless.get_bind_group(device);

        let assignments = shadow.update_lights(queue, &[]);
        assert_eq!(assignments.active_count(), 0);
        assert_eq!(assignments.shadow_index(0), None);
    }
}
