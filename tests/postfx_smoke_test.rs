//! Smoke test for the HDR -> bloom -> tonemap stack.
//!
//! Builds the real passes through [`PostFxBuildContext`], configures the
//! framebuffers, and submits one frame. Needs a Vulkan-capable GPU but no
//! window, so it runs with the other headless GPU tests.

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod test {
    use std::num::NonZeroU32;

    use rust_renderer::renderer::{
        context::gpu_context::GpuContext,
        postfx::{
            bloom::BloomPass,
            build_context::PostFxBuildContext,
            postfx_stack::{BindlessFrame, PostFxExtraInputs, PostFxStack},
            tonemap::AcesTonemapPass,
        },
        resources::bindless::BindlessResources,
    };

    #[test]
    fn postfx_stack_builds_and_runs() {
        let mut gpu = GpuContext::new();
        pollster::block_on(gpu.create_device(None)).expect("failed to create Vulkan device");

        let device = gpu.device();
        let queue = gpu.queue();
        let mut bindless = BindlessResources::new(device, queue);
        let sampler_count_before = bindless.sampler_count();
        let mut stack = PostFxStack::new(
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        );

        {
            let mut ctx = PostFxBuildContext::new(device, queue, &mut bindless, &mut stack);
            let bloom = BloomPass::new(&mut ctx);
            ctx.push_pass(bloom);
            let tonemap = AcesTonemapPass::new(&mut ctx);
            ctx.push_pass(tonemap);
        }

        // Both passes use the same description, so only one new sampler is
        // registered in the global table.
        assert_eq!(bindless.sampler_count(), sampler_count_before + 1);

        let size = 64;
        let size = (NonZeroU32::new(size).unwrap(), NonZeroU32::new(size).unwrap());
        stack.configure_with_size(device, size);

        let final_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("PostFX smoke test final target"),
            size: wgpu::Extent3d {
                width: size.0.get(),
                height: size.1.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let final_view = final_texture.create_view(&Default::default());

        let bindless_bind_group = bindless.get_bind_group(device);
        let bindless_frame = BindlessFrame {
            resources: &bindless,
            bind_group: &bindless_bind_group,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("PostFX smoke test encoder"),
        });
        let inputs = PostFxExtraInputs::new();
        stack.run(device, &mut encoder, &final_view, &inputs, &bindless_frame);
        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
    }
}
