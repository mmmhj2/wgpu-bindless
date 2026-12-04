#[cfg(any(target_os = "windows", target_os = "linux"))]
mod common;

#[cfg(test)]
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::num::NonZero;

    use rust_renderer::{
        asset::asset_types::{
            animation_asset::{MorphTarget, VertexMorphTargetAsset},
            texture_asset::{Sampler, TexelData, TextureAsset, TextureDimension, TextureFormat},
        },
        renderer::{
            context::gpu_context::GpuContext,
            drawable::skinned_mesh::UnifiedMorphShaderImmediate,
            pipeline::{
                compute_library::{ComputePipelineKey, ComputePipelineLibrary},
                vertex_streams::VertexAttribute,
            },
            resources::bindless::{BindlessResources, SampledTextureHandle},
            upload::{GpuAssetType, GpuMorphTargets, UploadContext},
        },
    };
    use crate::common;

    const WORKGROUP_SIZE: u32 = 64;

    /// Per-vertex attribute columns of one dispatch.
    #[derive(Clone)]
    struct Attributes {
        color: Vec<[f32; 4]>,
        normal: Vec<[f32; 3]>,
        tangent: Vec<[f32; 4]>,
        uv0: Vec<[f32; 2]>,
    }

    fn storage_buffer<T: bytemuck::Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        data: &[T],
        extra_usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of_val(data) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra_usage,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    }

    fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZero::new(buffer.size()),
            }),
        }
    }

    /// Build an RGBA16F weight texture. Rows are laid out like the baked
    /// animation asset: four target weights per texel, one row per frame.
    fn weight_texture(rows: &[Vec<f32>], channels: usize) -> TextureAsset {
        let width = channels.div_ceil(4).max(1) as u32;
        let mut texels = Vec::with_capacity(rows.len() * width as usize * 8);
        for row in rows {
            for x in 0..width as usize {
                for lane in 0..4usize {
                    let value = row.get(x * 4 + lane).copied().unwrap_or(0.0);
                    texels.extend_from_slice(&half::f16::from_f32(value).to_ne_bytes());
                }
            }
        }

        TextureAsset {
            format: TextureFormat::Rgba16Float,
            dimension: TextureDimension::D2,
            width: NonZero::new(width).expect("weight texture is at least one texel wide"),
            height: Some(NonZero::new(rows.len() as u32).expect("weight texture has at least one row")),
            depth_or_array_slice: None,
            sampler: Sampler::default(),
            texels: TexelData::Plain(texels.into_boxed_slice()),
        }
    }

    fn upload_target(
        gpu: &GpuContext,
        bindless: &mut BindlessResources,
        target: &VertexMorphTargetAsset,
        weights: &TextureAsset,
    ) -> (GpuMorphTargets, SampledTextureHandle) {
        let mut upload = UploadContext::new(gpu.device(), gpu.queue(), bindless);
        let target = target
            .upload("test.morph", &mut upload)
            .expect("morph target upload should succeed");
        let weights = upload
            .upload_texture("test.weight", weights)
            .expect("weight texture should upload")
            .handle;
        (target, weights)
    }

    /// Run the morphing dispatch of every attribute class and read the
    /// deformed buffers back.
    fn run_morph(
        gpu: &GpuContext,
        bindless: &mut BindlessResources,
        compute: &ComputePipelineLibrary,
        target: &GpuMorphTargets,
        weights: SampledTextureHandle,
        frame: f32,
        channels: u32,
        positions: &[[f32; 3]],
        attributes: &Attributes,
    ) -> (Vec<[f32; 3]>, Attributes) {
        let device = gpu.device();
        let queue = gpu.queue();
        assert_eq!(positions.len(), attributes.color.len());
        assert_eq!(positions.len(), attributes.normal.len());
        assert_eq!(positions.len(), attributes.tangent.len());
        assert_eq!(positions.len(), attributes.uv0.len());

        let position_bytes = std::mem::size_of_val(positions);
        let color_bytes = std::mem::size_of_val(&attributes.color[..]);
        let normal_bytes = std::mem::size_of_val(&attributes.normal[..]);
        let tangent_bytes = std::mem::size_of_val(&attributes.tangent[..]);
        let uv0_bytes = std::mem::size_of_val(&attributes.uv0[..]);

        // One input and one output stream per attribute class, in canonical
        // slot order. The unified shader binds only these two per dispatch;
        // what each dispatch deforms is decided by its immediates.
        let inputs: [wgpu::Buffer; VertexAttribute::ATTRIBUTE_COUNT] = [
            storage_buffer(device, queue, "test position in", positions, wgpu::BufferUsages::empty()),
            storage_buffer(device, queue, "test color in", &attributes.color, wgpu::BufferUsages::empty()),
            storage_buffer(device, queue, "test normal in", &attributes.normal, wgpu::BufferUsages::empty()),
            storage_buffer(device, queue, "test tangent in", &attributes.tangent, wgpu::BufferUsages::empty()),
            storage_buffer(device, queue, "test uv0 in", &attributes.uv0, wgpu::BufferUsages::empty()),
        ];

        // Zero the outputs so a partially written dispatch cannot pass by
        // accidentally matching the input contents.
        let zero_positions = vec![[0.0f32; 3]; positions.len()];
        let zero_attributes = Attributes {
            color: vec![[0.0; 4]; attributes.color.len()],
            normal: vec![[0.0; 3]; attributes.normal.len()],
            tangent: vec![[0.0; 4]; attributes.tangent.len()],
            uv0: vec![[0.0; 2]; attributes.uv0.len()],
        };
        let outputs: [wgpu::Buffer; VertexAttribute::ATTRIBUTE_COUNT] = [
            storage_buffer(device, queue, "test position out", &zero_positions, wgpu::BufferUsages::COPY_SRC),
            storage_buffer(device, queue, "test color out", &zero_attributes.color, wgpu::BufferUsages::COPY_SRC),
            storage_buffer(device, queue, "test normal out", &zero_attributes.normal, wgpu::BufferUsages::COPY_SRC),
            storage_buffer(device, queue, "test tangent out", &zero_attributes.tangent, wgpu::BufferUsages::COPY_SRC),
            storage_buffer(device, queue, "test uv0 out", &zero_attributes.uv0, wgpu::BufferUsages::COPY_SRC),
        ];

        let group1_layout = compute
            .get_dispatch_bind_group_layout(ComputePipelineKey::GpuVertexMorphing, 0)
            .expect("morphing pipeline should expose a group-1 layout");
        let class_groups: [wgpu::BindGroup; VertexAttribute::ATTRIBUTE_COUNT] =
            std::array::from_fn(|slot| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("test morph class group 1"),
                    layout: group1_layout,
                    entries: &[binding(0, &inputs[slot]), binding(1, &outputs[slot])],
                })
            });

        let group2_layout = compute
            .get_dispatch_bind_group_layout(ComputePipelineKey::GpuVertexMorphing, 1)
            .expect("morphing pipeline should expose a group-2 layout");
        let group2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test morph group 2"),
            layout: group2_layout,
            entries: &[binding(0, &target.layout), binding(1, &target.deltas)],
        });

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test morph readback"),
            size: (position_bytes + color_bytes + normal_bytes + tangent_bytes + uv0_bytes) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bindless_bg = bindless.get_bind_group(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test morph encoder"),
        });
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test morph pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(
                compute
                    .get_pipeline(ComputePipelineKey::GpuVertexMorphing)
                    .expect("morphing pipeline should be registered"),
            );
            cp.set_bind_group(0, Some(&bindless_bg), &[]);
            cp.set_bind_group(2, Some(&group2), &[]);

            let workgroups = (positions.len() as u32).div_ceil(WORKGROUP_SIZE);
            for attribute in VertexAttribute::ALL {
                let immediates = UnifiedMorphShaderImmediate::new(
                    weights.index() as u32,
                    frame,
                    channels,
                    attribute,
                );
                cp.set_bind_group(1, Some(&class_groups[attribute.index()]), &[]);
                cp.set_immediates(0, bytemuck::bytes_of(&immediates));
                cp.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&outputs[0], 0, &staging, 0, position_bytes as u64);
        encoder.copy_buffer_to_buffer(&outputs[1], 0, &staging, position_bytes as u64, color_bytes as u64);
        encoder.copy_buffer_to_buffer(&outputs[2], 0, &staging, (position_bytes + color_bytes) as u64, normal_bytes as u64);
        encoder.copy_buffer_to_buffer(&outputs[3], 0, &staging, (position_bytes + color_bytes + normal_bytes) as u64, tangent_bytes as u64);
        encoder.copy_buffer_to_buffer(&outputs[4], 0, &staging, (position_bytes + color_bytes + normal_bytes + tangent_bytes) as u64, uv0_bytes as u64);
        queue.submit(std::iter::once(encoder.finish()));

        staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("readback mapping should succeed");
        });
        device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll should succeed");

        let mapped = staging.slice(..).get_mapped_range();
        let positions: &[[f32; 3]] = bytemuck::cast_slice(&mapped[..position_bytes]);
        let colors: &[[f32; 4]] = bytemuck::cast_slice(&mapped[position_bytes..position_bytes + color_bytes]);
        let normals: &[[f32; 3]] = bytemuck::cast_slice(
            &mapped[position_bytes + color_bytes..position_bytes + color_bytes + normal_bytes],
        );
        let tangents: &[[f32; 4]] = bytemuck::cast_slice(
            &mapped[position_bytes + color_bytes + normal_bytes
                ..position_bytes + color_bytes + normal_bytes + tangent_bytes],
        );
        let uvs: &[[f32; 2]] = bytemuck::cast_slice(
            &mapped[position_bytes + color_bytes + normal_bytes + tangent_bytes..],
        );
        (
            positions.iter().copied().collect(),
            Attributes {
                color: colors.to_vec(),
                normal: normals.to_vec(),
                tangent: tangents.to_vec(),
                uv0: uvs.to_vec(),
            },
        )
    }

    fn assert_vec3(actual: [f32; 3], expected: [f32; 3], label: &str) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1e-4,
                "{label}: expected {expected:?}, got {actual:?}"
            );
        }
    }

    fn setup() -> (GpuContext, BindlessResources, ComputePipelineLibrary) {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("device creation should succeed");

        let bindless = BindlessResources::new(gpu.device(), gpu.queue());
        let compute = ComputePipelineLibrary::new(gpu.device(), bindless.get_bind_group_layout());
        (gpu, bindless, compute)
    }

    fn position(x: f32, y: f32, z: f32) -> [f32; 3] {
        [x, y, z]
    }

    fn attributes(color: [f32; 4], normal: [f32; 3], uv0: [f32; 2], count: usize) -> Attributes {
        Attributes {
            color: vec![color; count],
            normal: vec![normal; count],
            tangent: vec![[1.0, 0.0, 0.0, 1.0]; count],
            uv0: vec![uv0; count],
        }
    }

    fn target(targets: Vec<MorphTarget>, default_weights: Option<Vec<f32>>) -> VertexMorphTargetAsset {
        VertexMorphTargetAsset {
            mesh: "test.skpr".into(),
            targets,
            default_weights,
        }
    }

    #[test]
    fn single_channel_moves_the_position() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { position: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        let (positions, _) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            1,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_vec3(positions[0], [1.0, 0.0, 0.0], "single channel");
    }

    #[test]
    fn per_vertex_deltas_use_each_vertex_offset() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget {
                position: Some(vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
                normal: Some(vec![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                texcoord0: Some(vec![[1.0, 0.0], [0.0, 1.0]]),
                color0: Some(vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
                ..Default::default()
            }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);
        let input = Attributes {
            color: vec![[0.0; 4], [0.0; 4]],
            normal: vec![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            tangent: vec![[1.0, 0.0, 0.0, 1.0]; 2],
            uv0: vec![[0.0, 0.0]; 2],
        };

        let (positions, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            1,
            &[position(0.0, 0.0, 0.0), position(0.0, 0.0, 0.0)],
            &input,
        );

        assert_vec3(positions[0], [1.0, 0.0, 0.0], "vertex 0 position delta");
        assert_vec3(positions[1], [0.0, 2.0, 0.0], "vertex 1 must use its own position delta");
        assert_vec3(deformed.normal[0], [0.0, 1.0, 0.0], "vertex 0 normal delta");
        assert_vec3(deformed.normal[1], [0.0, 0.0, 1.0], "vertex 1 normal delta");
        assert_eq!(deformed.uv0[0], [1.0, 0.0], "vertex 0 uv delta");
        assert_eq!(deformed.uv0[1], [0.0, 1.0], "vertex 1 uv delta");
        assert_eq!(deformed.color[0], [1.0, 0.0, 0.0, 0.0], "vertex 0 color delta");
        assert_eq!(deformed.color[1], [0.0, 1.0, 0.0, 0.0], "vertex 1 color delta");
    }

    #[test]
    fn two_channels_accumulate() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![
                MorphTarget { position: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() },
                MorphTarget { position: Some(vec![[0.0, 1.0, 0.0]]), ..Default::default() },
            ],
            None,
        );
        let weights = weight_texture(&[vec![0.5, 0.5]], 2);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        let (positions, _) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            2,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_vec3(positions[0], [0.5, 0.5, 0.0], "two channel sum");
    }

    #[test]
    fn fractional_frame_interpolates_between_rows() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { position: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() }],
            None,
        );
        // Two rows: frame 0 has weight 0, frame 1 has weight 1.
        let weights = weight_texture(&[vec![0.0], vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        let (positions, _) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.5,
            1,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_vec3(positions[0], [0.5, 0.0, 0.0], "half-way between the two rows");
    }

    #[test]
    fn sparse_target_leaves_missing_attributes_untouched() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { position: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);
        let input = attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1);

        let (positions, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            1,
            &[position(0.0, 0.0, 0.0)],
            &input,
        );

        assert_vec3(positions[0], [1.0, 0.0, 0.0], "position");
        assert_eq!(deformed.normal[0], input.normal[0], "missing normal must pass through");
        assert_eq!(deformed.tangent[0], input.tangent[0], "missing tangent must pass through");
        assert_eq!(deformed.color[0], input.color[0], "missing color must pass through");
        assert_eq!(deformed.uv0[0], input.uv0[0], "missing uv must pass through");
    }

    #[test]
    fn normal_delta_is_renormalized() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { normal: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        let (_, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            1,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert_vec3(deformed.normal[0], [expected, expected, 0.0], "normalized normal");
    }

    #[test]
    fn zero_channels_copy_the_rest_pose_byte_for_byte() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { position: Some(vec![[5.0, 5.0, 5.0]]), ..Default::default() }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);
        let input_position = position(1.0, 2.0, 3.0);
        let input = attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1);

        let (positions, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            0,
            &[input_position],
            &input,
        );

        assert_eq!(positions[0], input_position);
        assert_eq!(deformed.color[0], input.color[0]);
        assert_eq!(deformed.normal[0], input.normal[0]);
        assert_eq!(deformed.tangent[0], input.tangent[0]);
        assert_eq!(deformed.uv0[0], input.uv0[0]);
    }

    #[test]
    fn color_delta_keeps_the_initial_alpha() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { color0: Some(vec![[1.0, 0.0, 0.0, 0.0]]), ..Default::default() }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);
        let input = attributes([0.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1);

        let (_, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            1,
            &[position(0.0, 0.0, 0.0)],
            &input,
        );

        assert_eq!(deformed.color[0], [1.0, 0.0, 0.0, 0.0], "VEC3 source delta has alpha 0");
    }

    #[test]
    fn texcoord_delta_is_not_normalized() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![MorphTarget { texcoord0: Some(vec![[2.0, 0.0]]), ..Default::default() }],
            None,
        );
        let weights = weight_texture(&[vec![1.0]], 1);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        let (_, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            1,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_eq!(deformed.uv0[0], [2.0, 0.0], "uv deltas must not be normalized");
    }

    #[test]
    fn base_weights_deform_at_frame_zero() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![
                MorphTarget { position: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() },
                MorphTarget { position: Some(vec![[0.0, 1.0, 0.0]]), ..Default::default() },
            ],
            Some(vec![0.25, 0.75]),
        );
        let (gpu_target, _) = upload_target(&gpu, &mut bindless, &asset, &weight_texture(&[vec![0.0]], 1));

        let base_weights = gpu_target.base_weights.expect("non-zero base weights must allocate a texture");
        let channels = gpu_target.base_channels.expect("base channels must be present").get();
        assert_eq!(channels, 2);

        let (positions, _) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            base_weights,
            0.0,
            channels,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_vec3(positions[0], [0.25, 0.75, 0.0], "static base weights");
    }

    /// Eight targets need two weight texels. Channel 4 is lane 0 of the second
    /// texel and channel 7 is lane 3, so this covers both ends of the `x = 1`
    /// texel that a single-texel test never reaches.
    #[test]
    fn eight_targets_read_the_second_weight_texel() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            (0..8)
                .map(|target| {
                    let delta = match target {
                        4 => [1.0, 0.0, 0.0],
                        7 => [0.0, 1.0, 0.0],
                        _ => [0.0, 0.0, 0.0],
                    };
                    MorphTarget {
                        position: Some(vec![delta]),
                        ..Default::default()
                    }
                })
                .collect(),
            None,
        );
        let mut row = vec![0.0; 8];
        row[4] = 1.0;
        row[7] = 1.0;
        let weights = weight_texture(&[row], 8);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        assert_eq!(weights.width.get(), 2, "eight targets span two texels");

        let (positions, _) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            8,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_vec3(
            positions[0],
            [1.0, 1.0, 0.0],
            "channels 4 and 7 must read the second weight texel",
        );
    }

    /// Each class dispatch looks up only its own mask bit, so one channel may
    /// carry position and the next may carry normal without either seeing the
    /// other's deltas or disturbing the classes neither touches.
    #[test]
    fn channels_with_different_masks_stay_independent() {
        let (gpu, mut bindless, compute) = setup();
        let asset = target(
            vec![
                MorphTarget { position: Some(vec![[2.0, 0.0, 0.0]]), ..Default::default() },
                MorphTarget { normal: Some(vec![[1.0, 0.0, 0.0]]), ..Default::default() },
            ],
            None,
        );
        let weights = weight_texture(&[vec![0.5, 0.5]], 2);
        let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

        let (positions, deformed) = run_morph(
            &gpu,
            &mut bindless,
            &compute,
            &gpu_target,
            handle,
            0.0,
            2,
            &[position(0.0, 0.0, 0.0)],
            &attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1),
        );

        assert_vec3(positions[0], [1.0, 0.0, 0.0], "channel 0 moves position only");

        // (0, 1, 0) + 0.5 * (1, 0, 0) = (0.5, 1, 0), then normalized.
        let scale = 1.0 / 1.25f32.sqrt();
        assert_vec3(
            deformed.normal[0],
            [0.5 * scale, scale, 0.0],
            "channel 1 moves normal only",
        );
        assert_eq!(deformed.color[0], [1.0; 4], "neither channel carries color");
        assert_eq!(
            deformed.tangent[0],
            [1.0, 0.0, 0.0, 1.0],
            "neither channel carries tangent",
        );
    }

    /// Replace the first vertex of one attribute class.
    ///
    /// Positions are not part of [`Attributes`] and are handled by the caller.
    fn set_first_vertex(attributes: &mut Attributes, attribute: VertexAttribute, values: &[f32]) {
        match attribute {
            VertexAttribute::Position => panic!("positions are not stored in `Attributes`"),
            VertexAttribute::Color => attributes.color[0].copy_from_slice(values),
            VertexAttribute::Normal => attributes.normal[0].copy_from_slice(values),
            VertexAttribute::Tangent => attributes.tangent[0].copy_from_slice(values),
            VertexAttribute::Texcoord0 => attributes.uv0[0].copy_from_slice(values),
        }
    }

    /// First deformed vertex of one class, in that class's own stride.
    fn first_vertex(
        positions: &[[f32; 3]],
        attributes: &Attributes,
        attribute: VertexAttribute,
    ) -> Vec<f32> {
        match attribute {
            VertexAttribute::Position => positions[0].to_vec(),
            VertexAttribute::Color => attributes.color[0].to_vec(),
            VertexAttribute::Normal => attributes.normal[0].to_vec(),
            VertexAttribute::Tangent => attributes.tangent[0].to_vec(),
            VertexAttribute::Texcoord0 => attributes.uv0[0].to_vec(),
        }
    }

    fn assert_components_close(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: component count");
        for (component, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "{label}: component {component}, expected {want:?}, got {got:?} \
                 (actual {actual:?}, expected {expected:?})"
            );
        }
    }

    /// A target asset carrying one delta on exactly one attribute class.
    fn single_class_target(attribute: VertexAttribute, delta: &[f32]) -> VertexMorphTargetAsset {
        let morph_target = match attribute {
            VertexAttribute::Position => MorphTarget {
                position: Some(vec![[delta[0], delta[1], delta[2]]]),
                ..Default::default()
            },
            VertexAttribute::Color => MorphTarget {
                color0: Some(vec![[delta[0], delta[1], delta[2], delta[3]]]),
                ..Default::default()
            },
            VertexAttribute::Normal => MorphTarget {
                normal: Some(vec![[delta[0], delta[1], delta[2]]]),
                ..Default::default()
            },
            VertexAttribute::Tangent => MorphTarget {
                tangent: Some(vec![[delta[0], delta[1], delta[2]]]),
                ..Default::default()
            },
            VertexAttribute::Texcoord0 => MorphTarget {
                texcoord0: Some(vec![[delta[0], delta[1]]]),
                ..Default::default()
            },
        };

        target(vec![morph_target], None)
    }

    /// One row of the per-class table: the attribute, its rest value, its delta
    /// and the expected blended value, each padded to four components.
    type ClassCase = (VertexAttribute, [f32; 4], [f32; 4], [f32; 4]);

    #[test]
    fn every_attribute_class_copies_and_blends_on_its_own_stride() {
        let (gpu, mut bindless, compute) = setup();

        let inverse_sqrt_five = 1.0 / 5.0f32.sqrt();
        let cases: [ClassCase; 5] = [
            (
                VertexAttribute::Position,
                [1.0, 2.0, 3.0, 0.0],
                [0.5, 0.0, 0.0, 0.0],
                [1.5, 2.0, 3.0, 0.0],
            ),
            // Color is never normalized.
            (
                VertexAttribute::Color,
                [1.0, 1.0, 1.0, 1.0],
                [0.5, 0.0, 0.0, 0.0],
                [1.5, 1.0, 1.0, 1.0],
            ),
            // Normal: renormalized after blending.
            (
                VertexAttribute::Normal,
                [0.0, 2.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [inverse_sqrt_five, 2.0 * inverse_sqrt_five, 0.0, 0.0],
            ),
            // Tangent: three-component delta, renormalized xyz, handedness
            // taken verbatim from the input.
            (
                VertexAttribute::Tangent,
                [2.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0],
                [2.0 * inverse_sqrt_five, inverse_sqrt_five, 0.0, 1.0],
            ),
            (
                VertexAttribute::Texcoord0,
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 0.0, 0.0],
                [1.0, 2.0, 0.0, 0.0],
            ),
        ];

        for (attribute, rest, delta, blended) in cases {
            let components = (attribute.size() / 4) as usize;
            let rest = &rest[..components];
            let blended = &blended[..components];

            let mut rest_attributes = attributes([1.0; 4], [0.0, 1.0, 0.0], [0.0, 0.0], 1);
            let mut rest_positions = vec![[0.0f32; 3]];
            if attribute == VertexAttribute::Position {
                rest_positions[0] = [rest[0], rest[1], rest[2]];
            } else {
                set_first_vertex(&mut rest_attributes, attribute, rest);
            }

            let asset = single_class_target(attribute, &delta);
            let weights = weight_texture(&[vec![1.0]], 1);
            let (gpu_target, handle) = upload_target(&gpu, &mut bindless, &asset, &weights);

            // Rest-pose path: no channel contributes, so every component of the
            // class must come back verbatim, normalization included.
            let (positions, deformed) = run_morph(
                &gpu,
                &mut bindless,
                &compute,
                &gpu_target,
                handle,
                0.0,
                0,
                &rest_positions,
                &rest_attributes,
            );
            assert_components_close(
                &first_vertex(&positions, &deformed, attribute),
                rest,
                &format!("{attribute:?}: rest-pose copy"),
            );

            // Blended path: exactly one channel, weight one.
            let (positions, deformed) = run_morph(
                &gpu,
                &mut bindless,
                &compute,
                &gpu_target,
                handle,
                0.0,
                1,
                &rest_positions,
                &rest_attributes,
            );
            assert_components_close(
                &first_vertex(&positions, &deformed, attribute),
                blended,
                &format!("{attribute:?}: blended"),
            );
        }
    }
}
