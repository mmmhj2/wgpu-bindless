//! Headless GPU coverage for the typed bindless sampled-texture tables.
//!
//! The first test registers one texture of every supported view dimension and
//! builds the bind group; the second drives the real skybox pipeline against a
//! bindless cube map and reads the rendered pixel back.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::num::NonZero;

    use rust_renderer::{
        asset::{
            asset_types::texture_asset::{
                MipmapLayerData, TexelData, TextureAsset, TextureDimension, TextureFormat,
            },
            importer::mipmap::{apply_policy, ImageMipmapGenerationPolicy},
        },
        renderer::{
            context::gpu_context::GpuContext,
            pipeline::library::{PipelineLibrary, SceneBindGroupLayouts},
            resources::{
                bindless::BindlessResources, 
                bindless_handles::SampledTextureType,
                camera::CameraManager,
                lighting::LightingManager,
                mesh_layout::MeshLayout,
                shadow::ShadowManager,
            },
            scene::skybox::SkyboxManager,
            upload::{create_texture, UploadContext, UploadError},
        },
    };

    fn nz(value: u32) -> NonZero<u32> {
        NonZero::new(value).expect("test dimensions must be non-zero")
    }

    fn texture_asset(dimension: TextureDimension, texel: [u8; 4]) -> TextureAsset {
        let layers = dimension.depth_or_array_layers().map_or(1, NonZero::get);
        let mut texels = Vec::with_capacity((4 * layers) as usize);
        for _ in 0..layers {
            texels.extend_from_slice(&texel);
        }

        TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension,
            sampler: Default::default(),
            texels: TexelData::Plain(texels.into_boxed_slice()),
        }
    }

    #[test]
    fn registers_each_sampled_texture_type() {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("failed to create Vulkan device");

        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);

        // The default-only table must already produce a valid bind group: every
        // binding array needs at least its slot-0 placeholder.
        let _default_bind_group = bindless.get_bind_group(device);

        let (d2, d2_array, d3, cube) = {
            let mut upload = UploadContext::new(device, queue, &mut bindless);
            let d2 = upload
                .upload_texture("test 2d", &texture_asset(TextureDimension::d2(nz(1), nz(1)), [1, 2, 3, 255]))
                .expect("2D texture should upload");
            let d2_array = upload
                .upload_texture(
                    "test 2d array",
                    &texture_asset(
                        TextureDimension::d2_array(nz(1), nz(1), nz(2)),
                        [4, 5, 6, 255],
                    ),
                )
                .expect("2D array texture should upload");
            let d3 = upload
                .upload_texture(
                    "test 3d",
                    &texture_asset(TextureDimension::d3(nz(1), nz(1), nz(1)), [7, 8, 9, 255]),
                )
                .expect("3D texture should upload");
            let cube = upload
                .upload_texture_with_view(
                    "test cube",
                    &texture_asset(TextureDimension::d2_array(nz(1), nz(1), nz(6)), [10, 11, 12, 255]),
                    SampledTextureType::Cube,
                )
                .expect("cube texture should upload");
            (d2, d2_array, d3, cube)
        };

        assert_eq!(d2.handle.view_type(), SampledTextureType::D2);
        assert_eq!(d2_array.handle.view_type(), SampledTextureType::D2Array);
        assert_eq!(d3.handle.view_type(), SampledTextureType::D3);
        assert_eq!(cube.handle.view_type(), SampledTextureType::Cube);

        // Each handle resolves through its own table.
        for handle in [d2.handle, d2_array.handle, d3.handle, cube.handle] {
            bindless
                .sampled_texture(handle)
                .expect("registered texture should resolve");
        }
        assert_eq!(
            bindless.sampled_texture_count_of(SampledTextureType::Cube),
            2,
            "the default cube placeholder plus the uploaded cube"
        );

        let _bind_group = bindless.get_bind_group(device);

        // Holes below the high-water mark are filled with the type placeholder,
        // and the reserved placeholder itself cannot be freed.
        let (hole, tail) = {
            let mut upload = UploadContext::new(device, queue, &mut bindless);
            let hole = upload
                .upload_texture("hole", &texture_asset(TextureDimension::d2(nz(1), nz(1)), [0, 0, 0, 255]))
                .expect("first hole test texture should upload")
                .handle;
            let tail = upload
                .upload_texture("tail", &texture_asset(TextureDimension::d2(nz(1), nz(1)), [0, 0, 0, 255]))
                .expect("second hole test texture should upload")
                .handle;
            (hole, tail)
        };
        bindless.free_sampled_texture(hole);
        assert!(bindless.sampled_texture(hole).is_err());
        assert!(bindless.sampled_texture(tail).is_ok());
        let _hole_filled_bind_group = bindless.get_bind_group(device);

        let white = bindless.get_white_texture();
        bindless.free_sampled_texture(white);
        assert!(bindless.sampled_texture(white).is_ok());

        // D1 has no bindless binding array.
        let mut upload = UploadContext::new(device, queue, &mut bindless);
        assert!(matches!(
            upload.upload_texture(
                "test 1d",
                &texture_asset(TextureDimension::d1(nz(1)), [0, 0, 0, 255])
            ),
            Err(UploadError::UnsupportedTextureDimension { .. })
        ));

        // A cube view needs six square layers.
        assert!(matches!(
            upload.upload_texture_with_view(
                "bad cube",
                &texture_asset(TextureDimension::d2_array(nz(1), nz(1), nz(2)), [0, 0, 0, 255]),
                SampledTextureType::Cube,
            ),
            Err(UploadError::IncompatibleTextureView { .. })
        ));
    }

    /// A generated chain uploads all levels, and a chain the size cannot hold
    /// is rejected before wgpu would panic on an invalid descriptor.
    #[test]
    fn uploads_generated_mip_chain_and_rejects_overlong_chain() {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("failed to create Vulkan device");

        let device = gpu.device();
        let queue = gpu.queue();

        let dimension = TextureDimension::d2(nz(4), nz(4));
        let level0 = vec![128u8; 4 * 4 * 4].into_boxed_slice();
        let texels = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            dimension,
            level0,
        )
        .expect("mip generation should succeed");
        let asset = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension,
            sampler: Default::default(),
            texels,
        };

        let texture = create_texture(device, queue, "generated mip chain", &asset)
            .expect("a generated chain should upload");
        assert_eq!(texture.mip_level_count(), 3, "4x4 -> 2x2 -> 1x1");

        // Non-square chains keep a short axis at 1 instead of shifting it to 0.
        let rectangle_dimension = TextureDimension::d2(nz(5), nz(3));
        let rectangle_texels = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            rectangle_dimension,
            vec![64u8; 5 * 3 * 4].into_boxed_slice(),
        )
        .expect("non-square mip generation should succeed");
        let rectangle_asset = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: rectangle_dimension,
            sampler: Default::default(),
            texels: rectangle_texels,
        };
        let rectangle_texture = create_texture(device, queue, "generated rectangle chain", &rectangle_asset)
            .expect("a non-square generated chain should upload");
        assert_eq!(rectangle_texture.mip_level_count(), 3, "5x3 -> 2x1 -> 1x1");

        // A volume texture shrinks its depth too, stopping at 1.
        let volume_dimension = TextureDimension::d3(nz(8), nz(8), nz(5));
        let volume_texels = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            volume_dimension,
            vec![64u8; 8 * 8 * 5 * 4].into_boxed_slice(),
        )
        .expect("volume mip generation should succeed");
        let volume_asset = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: volume_dimension,
            sampler: Default::default(),
            texels: volume_texels,
        };
        let volume_texture = create_texture(device, queue, "generated volume chain", &volume_asset)
            .expect("a generated volume chain should upload");
        assert_eq!(volume_texture.mip_level_count(), 4, "8x8x5 -> 4x4x2 -> 2x2x1 -> 1x1x1");

        // The skybox is a mipmapped cube: six square layers, halved per level.
        let cube_dimension = TextureDimension::d2_array(nz(4), nz(4), nz(6));
        let cube_texels = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            cube_dimension,
            vec![64u8; 4 * 4 * 4 * 6].into_boxed_slice(),
        )
        .expect("cube mip generation should succeed");
        let cube_asset = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: cube_dimension,
            sampler: Default::default(),
            texels: cube_texels,
        };
        let cube_texture = create_texture(device, queue, "generated cube chain", &cube_asset)
            .expect("a mipmapped cube should upload");
        assert_eq!(cube_texture.mip_level_count(), 3);
        let _cube_view = cube_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });

        // 2x2 allows two levels; a third one is an asset error, not a panic.
        let overlong = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureDimension::d2(nz(2), nz(2)),
            sampler: Default::default(),
            texels: TexelData::Mipmapped(
                vec![
                    MipmapLayerData::new(vec![0u8; 2 * 2 * 4]),
                    MipmapLayerData::new(vec![0u8; 4]),
                    MipmapLayerData::new(vec![0u8; 4]),
                ]
                .into_boxed_slice(),
            ),
        };
        assert!(matches!(
            create_texture(device, queue, "overlong mip chain", &overlong),
            Err(UploadError::MipChainTooLong { .. })
        ));

        let empty = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureDimension::d2(nz(2), nz(2)),
            sampler: Default::default(),
            texels: TexelData::Mipmapped(Vec::new().into_boxed_slice()),
        };
        assert!(matches!(
            create_texture(device, queue, "empty mip chain", &empty),
            Err(UploadError::EmptyMipChain { .. })
        ));
    }

    #[test]
    fn skybox_draws_bindless_cube() {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("failed to create Vulkan device");

        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);
        let bindless_bgl = bindless.get_bind_group_layout().clone();

        let camera = CameraManager::new(device);
        let shadow = ShadowManager::new(device, &mut bindless, None);
        let lighting = LightingManager::new(device, &shadow);
        let mesh_layout = MeshLayout::new(device);

        let cube_color = [64u8, 128, 192, 255];
        let cube_handle = {
            let cube_asset =
                texture_asset(TextureDimension::d2_array(nz(1), nz(1), nz(6)), cube_color);
            let mut upload = UploadContext::new(device, queue, &mut bindless);
            upload
                .upload_texture_with_view("skybox cube", &cube_asset, SampledTextureType::Cube)
                .expect("skybox cube should upload")
                .handle
        };
        let skybox_sampler = {
            let mut upload = UploadContext::new(device, queue, &mut bindless);
            upload
                .upload_sampler(SkyboxManager::SAMPLER)
                .expect("skybox sampler should register")
        };

        let color_format = wgpu::TextureFormat::Rgba8Unorm;
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let mut pipelines = PipelineLibrary::build_default(
            device,
            &SceneBindGroupLayouts {
                bindless: &bindless_bgl,
                camera: camera.get_bind_group_layout(),
                lighting: lighting.get_bind_group_layout(),
                mesh: mesh_layout.get_bind_group_layout(),
                shadow_pass: shadow.pass_bind_group_layout(),
            },
            color_format,
            depth_format,
        );
        let mut skybox = SkyboxManager::new(
            device,
            &bindless_bgl,
            camera.get_bind_group_layout(),
            color_format,
            depth_format,
            &mut pipelines,
            skybox_sampler,
        );
        skybox.set_texture(cube_handle);

        let size = 64u32;
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("skybox test color"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color.create_view(&Default::default());
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("skybox test depth"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&Default::default());

        let bindless_bind_group = bindless.get_bind_group(device);
        let camera_bind_group = camera.prepare(queue);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("skybox test encoder"),
        });
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("skybox test pass"),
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
                    view: &depth_view,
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

            render_pass.set_bind_group(0, &bindless_bind_group, &[]);
            render_pass.set_bind_group(1, camera_bind_group, &[]);
            skybox.draw_skybox(&pipelines, &mut render_pass);
        }

        // Read the center pixel back: the skybox covers the whole screen, so it
        // must contain the cube texture's constant color.
        let bytes_per_row = size * 4;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skybox test readback"),
            size: (bytes_per_row * size) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("readback map failed"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");

        let data = slice.get_mapped_range();
        let center = ((size / 2) * bytes_per_row + (size / 2) * 4) as usize;
        assert_eq!(
            &data[center..center + 4],
            &cube_color,
            "the skybox must sample the bindless cube texture"
        );
        drop(data);
        readback.unmap();
    }
}
