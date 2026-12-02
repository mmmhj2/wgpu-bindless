//! Headless GPU tests for the skinning compute shader.
//!
//! They drive the real pipeline with hand-built buffers and a one-frame animation
//! texture, then read the deformed per-attribute buffers back and compare them
//! against a CPU reference. No window or surface is involved.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod common;

#[cfg(test)]
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::num::NonZero;
    use rust_renderer::{
        asset::asset_types::{
            texture_asset::TextureAsset,
            vertex::{VertexBufferPosition, VertexBufferSkinning},
        },
        renderer::{
            context::gpu_context::GpuContext,
            pipeline::compute_library::{ComputePipelineKey, ComputePipelineLibrary},
            resources::bindless::BindlessResources,
            upload::UploadContext,
        },
    };
    use crate::common;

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

    /// Run one skinning dispatch and read the deformed buffers back.
    fn run_skinning(
        gpu: &GpuContext,
        bindless: &mut BindlessResources,
        compute: &ComputePipelineLibrary,
        animation: &TextureAsset,
        frame: f32,
        positions: &[VertexBufferPosition],
        attributes: &Attributes,
        bones: &[VertexBufferSkinning],
    ) -> (Vec<[f32; 3]>, Attributes) {
        let device = gpu.device();
        let queue = gpu.queue();
        assert_eq!(positions.len(), attributes.color.len());
        assert_eq!(positions.len(), attributes.normal.len());
        assert_eq!(positions.len(), attributes.tangent.len());
        assert_eq!(positions.len(), attributes.uv0.len());
        assert_eq!(positions.len(), bones.len());

        let position_bytes = std::mem::size_of_val(positions);
        let color_bytes = std::mem::size_of_val(&attributes.color[..]);
        let normal_bytes = std::mem::size_of_val(&attributes.normal[..]);
        let tangent_bytes = std::mem::size_of_val(&attributes.tangent[..]);
        let uv0_bytes = std::mem::size_of_val(&attributes.uv0[..]);

        // Scoped so the mutable bindless borrow ends before the bind group is
        // built below.
        let animation_handle = {
            let mut upload = UploadContext::new(device, queue, bindless);
            upload
                .upload_texture("test joint matrices", animation)
                .expect("animation texture should fit in the bindless table")
                .handle
        };

        // Initialize the outputs to zero so a skipped or partially written
        // dispatch cannot pass by comparing against stale input data.
        let zero_positions = vec![VertexBufferPosition { position: [0.0; 3] }; positions.len()];
        let zero_attributes = Attributes {
            color: vec![[0.0; 4]; attributes.color.len()],
            normal: vec![[0.0; 3]; attributes.normal.len()],
            tangent: vec![[0.0; 4]; attributes.tangent.len()],
            uv0: vec![[0.0; 2]; attributes.uv0.len()],
        };

        // Bindings must stay in sync with `gpu_skinning.wgsl`:
        // inputs (0..4), outputs (5..9), bones (10).
        let position_in = storage_buffer(device, queue, "test position in", positions, wgpu::BufferUsages::empty());
        let color_in = storage_buffer(device, queue, "test color in", &attributes.color, wgpu::BufferUsages::empty());
        let normal_in = storage_buffer(device, queue, "test normal in", &attributes.normal, wgpu::BufferUsages::empty());
        let tangent_in = storage_buffer(device, queue, "test tangent in", &attributes.tangent, wgpu::BufferUsages::empty());
        let uv0_in = storage_buffer(device, queue, "test uv0 in", &attributes.uv0, wgpu::BufferUsages::empty());
        let position_out = storage_buffer(device, queue, "test position out", &zero_positions, wgpu::BufferUsages::COPY_SRC);
        let color_out = storage_buffer(device, queue, "test color out", &zero_attributes.color, wgpu::BufferUsages::COPY_SRC);
        let normal_out = storage_buffer(device, queue, "test normal out", &zero_attributes.normal, wgpu::BufferUsages::COPY_SRC);
        let tangent_out = storage_buffer(device, queue, "test tangent out", &zero_attributes.tangent, wgpu::BufferUsages::COPY_SRC);
        let uv0_out = storage_buffer(device, queue, "test uv0 out", &zero_attributes.uv0, wgpu::BufferUsages::COPY_SRC);
        let bones_buffer = storage_buffer(device, queue, "test bones", bones, wgpu::BufferUsages::empty());

        let skinning_layout = compute
            .get_dispatch_bind_group_layout(ComputePipelineKey::GpuSkinning, 0)
            .expect("skinning pipeline should be registered");
        let skinning_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test skinning bind group"),
            layout: skinning_layout,
            entries: &[
                binding(0, &position_in),
                binding(1, &color_in),
                binding(2, &normal_in),
                binding(3, &tangent_in),
                binding(4, &uv0_in),
                binding(5, &position_out),
                binding(6, &color_out),
                binding(7, &normal_out),
                binding(8, &tangent_out),
                binding(9, &uv0_out),
                binding(10, &bones_buffer),
            ],
        });

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: (position_bytes + color_bytes + normal_bytes + tangent_bytes + uv0_bytes) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bindless_bg = bindless.get_bind_group(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test skinning encoder"),
        });
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test skinning pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(
                compute.get_pipeline(ComputePipelineKey::GpuSkinning)
                    .expect("skinning pipeline should be registered"),
            );
            cp.set_bind_group(0, Some(&bindless_bg), &[]);
            cp.set_bind_group(1, Some(&skinning_bg), &[]);

            // Layout must stay in sync with `Immediate` in `gpu_skinning.wgsl`.
            let mut immediates = [0u8; 8];
            immediates[..4].copy_from_slice(&(animation_handle.index() as u32).to_le_bytes());
            immediates[4..].copy_from_slice(&frame.to_le_bytes());
            cp.set_immediates(0, &immediates);

            cp.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&position_out, 0, &staging, 0, position_bytes as u64);
        encoder.copy_buffer_to_buffer(&color_out, 0, &staging, position_bytes as u64, color_bytes as u64);
        encoder.copy_buffer_to_buffer(&normal_out, 0, &staging, (position_bytes + color_bytes) as u64, normal_bytes as u64);
        encoder.copy_buffer_to_buffer(&tangent_out, 0, &staging, (position_bytes + color_bytes + normal_bytes) as u64, tangent_bytes as u64);
        encoder.copy_buffer_to_buffer(&uv0_out, 0, &staging, (position_bytes + color_bytes + normal_bytes + tangent_bytes) as u64, uv0_bytes as u64);
        queue.submit(std::iter::once(encoder.finish()));

        staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("readback mapping should succeed");
        });
        device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll should succeed");

        let mapped = staging.slice(..).get_mapped_range();
        let deformed_positions: &[VertexBufferPosition] = bytemuck::cast_slice(&mapped[..position_bytes]);
        let deformed_color: &[[f32; 4]] = bytemuck::cast_slice(&mapped[position_bytes..position_bytes + color_bytes]);
        let deformed_normal: &[[f32; 3]] = bytemuck::cast_slice(
            &mapped[position_bytes + color_bytes..position_bytes + color_bytes + normal_bytes],
        );
        let deformed_tangent: &[[f32; 4]] = bytemuck::cast_slice(
            &mapped[position_bytes + color_bytes + normal_bytes
                ..position_bytes + color_bytes + normal_bytes + tangent_bytes],
        );
        let deformed_uv0: &[[f32; 2]] = bytemuck::cast_slice(
            &mapped[position_bytes + color_bytes + normal_bytes + tangent_bytes..],
        );

        (
            deformed_positions.iter().map(|p| p.position).collect(),
            Attributes {
                color: deformed_color.to_vec(),
                normal: deformed_normal.to_vec(),
                tangent: deformed_tangent.to_vec(),
                uv0: deformed_uv0.to_vec(),
            },
        )
    }

    fn assert_vec3(actual: [f32; 3], expected: [f32; 3], label: &str) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1e-3,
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

    /// 90 degree rotation about +Z, column-major.
    const ROTATION_Z_90: [[f32; 4]; 4] = [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    #[test]
    fn skinning_shader_matches_cpu_reference() {
        let (gpu, mut bindless, compute) = setup();

        let positions = [
            VertexBufferPosition { position: [1.0, 0.0, 0.0] },
            VertexBufferPosition { position: [0.0, 1.0, 0.0] },
            VertexBufferPosition { position: [0.0, 0.0, 1.0] },
            VertexBufferPosition { position: [2.0, 3.0, 0.0] },
            // Last vertex has no influence at all and must keep its rest pose.
            VertexBufferPosition { position: [5.0, 6.0, 7.0] },
        ];
        let attributes = Attributes {
            color: vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            normal: vec![
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            tangent: vec![
                [1.0, 0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0, 1.0],
            ],
            uv0: vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
                [0.25, 0.75],
            ],
        };
        let full_influence = VertexBufferSkinning {
            bone_indices: [0, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let bones = [
            full_influence,
            full_influence,
            full_influence,
            full_influence,
            VertexBufferSkinning { bone_indices: [0, 0, 0, 0], bone_weights: [0.0, 0.0, 0.0, 0.0] },
        ];

        let animation = common::joint_matrix_texture(&ROTATION_Z_90);
        let (deformed_positions, deformed_attributes) =
            run_skinning(&gpu, &mut bindless, &compute, &animation, 0.0, &positions, &attributes, &bones);

        // 90 degree rotation about +Z maps (x, y, z) to (-y, x, z).
        assert_vec3(deformed_positions[0], [0.0, 1.0, 0.0], "p0");
        assert_vec3(deformed_positions[1], [-1.0, 0.0, 0.0], "p1");
        assert_vec3(deformed_positions[2], [0.0, 0.0, 1.0], "p2");
        assert_vec3(deformed_positions[3], [-3.0, 2.0, 0.0], "p3");
        assert_vec3(deformed_positions[4], [5.0, 6.0, 7.0], "p4 (no influence)");

        assert_vec3(deformed_attributes.normal[0], [-1.0, 0.0, 0.0], "n0");
        assert_vec3(deformed_attributes.normal[1], [0.0, 1.0, 0.0], "n1");
        assert_vec3(deformed_attributes.normal[2], [0.0, 0.0, 1.0], "n2");

        assert_vec3(
            [deformed_attributes.tangent[0][0], deformed_attributes.tangent[0][1], deformed_attributes.tangent[0][2]],
            [0.0, 1.0, 0.0],
            "t0",
        );
        // Handedness must survive the transform.
        assert!((deformed_attributes.tangent[0][3] + 1.0).abs() < 1e-6, "t0 handedness should be preserved");
        assert!((deformed_attributes.tangent[1][3] - 1.0).abs() < 1e-6, "t1 handedness should be preserved");

        // Attributes that are not transformed must be passed through verbatim.
        for (index, (before, after)) in attributes.color.iter().zip(deformed_attributes.color.iter()).enumerate() {
            for channel in 0..4 {
                assert!(
                    (before[channel] - after[channel]).abs() < 1e-6,
                    "vertex {index}: color must pass through"
                );
            }
        }
        for (index, (before, after)) in attributes.uv0.iter().zip(deformed_attributes.uv0.iter()).enumerate() {
            for channel in 0..2 {
                assert!(
                    (before[channel] - after[channel]).abs() < 1e-6,
                    "vertex {index}: uv0 must pass through"
                );
            }
        }
    }

    #[test]
    fn skinning_weights_blend_two_joints() {
        let (gpu, mut bindless, compute) = setup();

        // Joint 0 is the identity, joint 1 rotates 90 degrees about +Z.
        let mut columns: Vec<[f32; 4]> = common::IDENTITY_COLUMNS.to_vec();
        columns.extend_from_slice(&ROTATION_Z_90);
        let animation = common::joint_matrix_texture(&columns);

        let positions = [
            // Half identity, half rotation: (1,0,0) -> 0.5*(1,0,0) + 0.5*(0,1,0).
            VertexBufferPosition { position: [1.0, 0.0, 0.0] },
            // Only the second slot is used, so the weight must still be applied.
            VertexBufferPosition { position: [1.0, 0.0, 0.0] },
            // Zero weights in the first slot must be skipped, not multiplied in.
            VertexBufferPosition { position: [1.0, 0.0, 0.0] },
        ];
        let attributes = Attributes {
            color: vec![[1.0, 1.0, 1.0, 1.0]; 3],
            normal: vec![[0.0, 1.0, 0.0]; 3],
            tangent: vec![[1.0, 0.0, 0.0, 1.0]; 3],
            uv0: vec![[0.0, 0.0]; 3],
        };
        let bones = [
            VertexBufferSkinning { bone_indices: [0, 1, 0, 0], bone_weights: [0.5, 0.5, 0.0, 0.0] },
            VertexBufferSkinning { bone_indices: [0, 1, 0, 0], bone_weights: [0.0, 1.0, 0.0, 0.0] },
            VertexBufferSkinning { bone_indices: [0, 1, 0, 0], bone_weights: [0.0, 1.0, 0.0, 0.0] },
        ];

        let (deformed_positions, deformed_attributes) =
            run_skinning(&gpu, &mut bindless, &compute, &animation, 0.0, &positions, &attributes, &bones);

        assert_vec3(deformed_positions[0], [0.5, 0.5, 0.0], "blended");
        assert_vec3(deformed_positions[1], [0.0, 1.0, 0.0], "second slot only");
        assert_vec3(deformed_positions[2], [0.0, 1.0, 0.0], "zero weight skipped");

        // The blended normal is normalized after accumulation:
        // 0.5*(0,1,0) + 0.5*(-1,0,0) = (-0.5,0.5,0) -> (-1,1,0)/sqrt(2).
        let expected_normal = [-0.707_106_8, 0.707_106_8, 0.0];
        assert_vec3(deformed_attributes.normal[0], expected_normal, "blended normal");
    }

    #[test]
    fn negative_frame_copies_the_rest_pose_without_reading_joint_data() {
        let (gpu, mut bindless, compute) = setup();

        let positions = [
            VertexBufferPosition { position: [1.0, 0.0, 0.0] },
            VertexBufferPosition { position: [2.0, 3.0, 4.0] },
        ];
        let attributes = Attributes {
            color: vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
            normal: vec![
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            tangent: vec![
                [1.0, 0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
            uv0: vec![
                [0.25, 0.75],
                [0.5, 0.5],
            ],
        };
        let bones = [
            VertexBufferSkinning { bone_indices: [0, 0, 0, 0], bone_weights: [1.0, 0.0, 0.0, 0.0] },
            VertexBufferSkinning { bone_indices: [0, 0, 0, 0], bone_weights: [1.0, 0.0, 0.0, 0.0] },
        ];

        let animation = common::joint_matrix_texture(&ROTATION_Z_90);
        let (deformed_positions, deformed_attributes) =
            run_skinning(&gpu, &mut bindless, &compute, &animation, -1.0, &positions, &attributes, &bones);

        for (before, after) in positions.iter().zip(deformed_positions.iter()) {
            assert_eq!(before.position, *after, "identity must preserve the position bit-for-bit");
        }
        for (before, after) in attributes.color.iter().zip(deformed_attributes.color.iter()) {
            assert_eq!(*before, *after, "identity must preserve color");
        }
        for (before, after) in attributes.normal.iter().zip(deformed_attributes.normal.iter()) {
            assert_eq!(*before, *after, "identity must preserve normal");
        }
        for (before, after) in attributes.tangent.iter().zip(deformed_attributes.tangent.iter()) {
            assert_eq!(*before, *after, "identity must preserve tangents, including w");
        }
        for (before, after) in attributes.uv0.iter().zip(deformed_attributes.uv0.iter()) {
            assert_eq!(*before, *after, "identity must preserve uv0");
        }
    }
}
