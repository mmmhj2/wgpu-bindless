use std::{cell::Cell, default, num::NonZero};

use bytemuck::Zeroable;
use nalgebra::{Point3, Vector3};

use crate::renderer::resources::shadow::{ShadowAssignments, ShadowManager, SHADOW_UNIFORM_SIZE};

/// Maximum number of lights that can be uploaded to the GPU at once.
pub const MAX_LIGHTS: usize = 64;

/// Cut-off distance for point/spot lights; a non-positive value means no range limit.
#[derive(Debug, Clone)]
pub struct LightCutoff {
    pub range: f32,
    /// Inner cone angle, in radians.
    pub inner_cone: f32,
    /// Outer cone angle, in radians.
    pub outer_cone: f32
}

impl default::Default for LightCutoff {
    fn default() -> Self {
        Self { range: 0.0, inner_cone: 0.0, outer_cone: 0.0 }
    }
}

#[derive(Debug, Clone)]
pub struct LightPoint {
    pub position: Point3<f32>,
    pub cutoff: Option<LightCutoff>
}

#[derive(Debug, Clone)]
pub struct LightDirectional {
    pub direction: Vector3<f32>
}

#[derive(Debug, Clone)]
pub struct LightSpot {
    pub position: Point3<f32>,
    pub direction: Vector3<f32>,
    pub cutoff: LightCutoff
}

#[derive(Debug, Clone)]
pub enum LightKindEnum {
    Point(LightPoint),
    Directional(LightDirectional),
    Spot(LightSpot)
}

impl LightKindEnum {
    fn determinant(&self) -> LightKind {
        match self {
            LightKindEnum::Point(_) => LightKind::Point,
            LightKindEnum::Directional(_) => LightKind::Directional,
            LightKindEnum::Spot(_) => LightKind::Spot,
        }
    }

    fn index(&self) -> usize {
        self.determinant() as usize
    }
}

/// CPU-side description of an analytic light source in world space.
/// 
/// It will be converted internally to a GPU UBO array element before submitting
/// to the device.
#[derive(Clone, Debug)]
pub struct Light {
    pub color: [f32; 3],
    pub intensity: f32,
    pub light: LightKindEnum
}

impl Light {
    pub fn directional(direction: Vector3<f32>, color: [f32; 3], intensity: f32) -> Self {
        Self {
            color,
            intensity,
            light: LightKindEnum::Directional(
                LightDirectional {
                    direction
                }
            ),
        }
    }

    pub fn point(position: Point3<f32>, color: [f32; 3], intensity: f32, range: Option<f32>) -> Self {
        Self {
            color,
            intensity,
            light: LightKindEnum::Point(
                LightPoint {
                    position,
                    cutoff: range.map(|r| LightCutoff { range: r, ..Default::default() } )
                }
            )
        }
    }

    pub fn spot(
        position: Point3<f32>,
        direction: Vector3<f32>,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone: f32,
        outer_cone: f32,
    ) -> Self {
        Self {
            color,
            intensity,
            light: LightKindEnum::Spot(
                LightSpot {
                    position, 
                    direction, 
                    cutoff: LightCutoff { range, inner_cone, outer_cone }
                }
            )
        }
    }

    /// Convert into the packed GPU representation.
    ///
    /// Intensity is baked into the colour (i.e. the stored value is the emitted
    /// radiance), and the spot cone angles are pre-converted into cosines so the
    /// shader does not have to evaluate them per fragment.
    pub(crate) fn to_gpu(&self, shadow_index: Option<usize>) -> GpuLight {
        let radiance = [
            self.color[0] * self.intensity,
            self.color[1] * self.intensity,
            self.color[2] * self.intensity,
        ];
        let shadow_index = shadow_index.map_or(-1.0, |index| index as f32);
        let (cos_inner, cos_outer) = match &self.light {
            LightKindEnum::Spot(s) => (
                s.cutoff.inner_cone.cos(),
                s.cutoff.outer_cone.cos(),
            ),
            _ => (1.0, 0.0),
        };

        match &self.light {
            LightKindEnum::Point(p) => GpuLight {
                color_kind: [radiance[0], radiance[1], radiance[2], self.light.index() as f32],
                position_range: [
                    p.position.x,
                    p.position.y,
                    p.position.z,
                    p.cutoff.as_ref().map_or(0.0, |c| c.range)
                ],
                direction: [0.0; 4],
                cones: [cos_inner, cos_outer, shadow_index, 0.0]
            },
            LightKindEnum::Directional(d) => GpuLight {
                color_kind: [radiance[0], radiance[1], radiance[2], self.light.index() as f32],
                position_range: [0.0; 4],
                direction: [d.direction.x, d.direction.y, d.direction.z, 0.0],
                cones: [cos_inner, cos_outer, shadow_index, 0.0]
            },
            LightKindEnum::Spot(s) => GpuLight {
                color_kind: [radiance[0], radiance[1], radiance[2], self.light.index() as f32],
                position_range: [
                    s.position.x,
                    s.position.y,
                    s.position.z,
                    s.cutoff.range
                ],
                direction: [s.direction.x, s.direction.y, s.direction.z, 0.0],
                cones: [cos_inner, cos_outer, shadow_index, 0.0]
            },
        }
    }
}

/// Discriminator stored in the GPU light struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LightKind {
    Directional = 0,
    Point = 1,
    Spot = 2,
}

/// GPU-side light layout. Must stay in sync with `GpuLight` in `bindless_header.wgsl`.
///
/// Every field is a `vec4` so that the std140/uniform layout matches the Rust
/// layout without any padding surprises.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuLight {
    /// `rgb` = emitted radiance (colour × intensity); `a` = [`LightKind`] as `f32`.
    pub color_kind: [f32; 4],
    /// `xyz` = world-space position; `a` = range.
    pub position_range: [f32; 4],
    /// `xyz` = world-space direction; `a` reserved.
    pub direction: [f32; 4],
    /// `x` = cosine of the inner cone angle; `y` = cosine of the outer cone angle;
    /// `z` = shadow-map slot (`0..4`) or `-1` when the light casts no shadow;
    /// `w` reserved.
    pub cones: [f32; 4],
}

/// Uniform "header" block uploaded to the GPU.
/// 
/// Contains header information such as ambient term and light count and also 
/// the light array.
/// Must stay in sync with `Lighting` in `bindless_header.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightingUniform {
    pub ambient: [f32; 3],
    pub light_count: u32,
    pub lights: [GpuLight; MAX_LIGHTS],
}

/// Owns the scene lighting uniform buffer and its bind group.
///
/// The buffer is persistent: lights are uploaded by rewriting it in place, so
/// the bind group can be created once and reused every frame.
/// 
/// Synchronization note: no per-frame buffer rotation is needed. Per the
/// wgpu specification, `Queue::write_buffer` transfers begin GPU execution
/// "only on the next call to `Queue::submit()`, just before the explicitly
/// submitted commands", i.e. ordered after all previously submitted work.
/// A frame that is already submitted reads the data staged at its own
/// submit, and later writes cannot corrupt it.
///
/// The remaining cost is that each `write_buffer` takes a fresh staging
/// allocation that is only released after the next submission finishes.
pub struct LightingManager {
    uniform_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    ambient: [f32; 3],
    /// Save last lighting uniform to avoid repetitive submission.
    /// 
    /// TODO: check cost of derived comparision vs hashing
    last_uploaded: Cell<Option<LightingUniform>>,
}

impl LightingManager {
    const BGL_LIGHTING: [wgpu::BindGroupLayoutEntry; 2] = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZero::new(std::mem::size_of::<LightingUniform>() as u64),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZero::new(SHADOW_UNIFORM_SIZE as u64),
            },
            count: None,
        },
    ];

    const BGLD_LIGHTING: wgpu::BindGroupLayoutDescriptor<'static> = wgpu::BindGroupLayoutDescriptor {
        label: Some("Lighting descriptor set layout"),
        entries: &Self::BGL_LIGHTING,
    };

    /// Create the lighting manager.
    ///
    /// The shadow uniform (`group 2, binding 1`) is the same buffer the shadow
    /// passes read, so the manager keeps a bind group over
    /// [`ShadowManager::uniform_buffer`].
    pub fn new(device: &wgpu::Device, shadow: &ShadowManager) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&Self::BGLD_LIGHTING);
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lighting uniform buffer"),
            size: std::mem::size_of::<LightingUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Lighting bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: shadow.uniform_buffer().as_entire_binding(),
                },
            ],
        });

        Self {
            uniform_buffer,
            bind_group_layout,
            bind_group,
            ambient: [0.0; 3],
            last_uploaded: Cell::new(None),
        }
    }

    pub fn get_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    pub fn get_bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn set_ambient(&mut self, ambient: [f32; 3]) {
        self.ambient = ambient;
    }

    /// Upload the current frame's lights, rewriting the whole uniform buffer.
    ///
    /// The upload is skipped entirely when the packed uniform (ambient, light
    /// count and every light included) is equal to the last one written.
    ///
    /// Panics if more than [`MAX_LIGHTS`] lights are supplied.
    pub fn upload_lights(&self, queue: &wgpu::Queue, lights: &[Light]) {
        self.upload_lights_with_shadows(queue, lights, &ShadowAssignments::disabled());
    }

    /// Upload lights with shadow indices taken from `assignments`.
    ///
    /// `assignments` must come from the same frame and the same light order as
    /// the shadow uniform upload; otherwise `GpuLight::cones.z` and the shadow
    /// data would disagree. Callers that do not render shadow passes keep using
    /// [`Self::upload_lights`], which is exactly this with a disabled assignment.
    pub fn upload_lights_with_shadows(
        &self,
        queue: &wgpu::Queue,
        lights: &[Light],
        assignments: &ShadowAssignments,
    ) {
        assert!(
            lights.len() <= MAX_LIGHTS,
            "too many lights: {} supplied, at most {} supported",
            lights.len(),
            MAX_LIGHTS
        );

        let mut uniform = LightingUniform {
            ambient: self.ambient,
            light_count: lights.len() as u32,
            lights: [GpuLight::zeroed(); MAX_LIGHTS],
        };
        for (index, (slot, light)) in uniform.lights.iter_mut().zip(lights).enumerate() {
            *slot = light.to_gpu(assignments.shadow_index(index));
        }

        if self.last_uploaded.get() == Some(uniform) {
            return;
        }

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        self.last_uploaded.replace(Some(uniform));
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn gpu_light_has_expected_layout() {
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<LightingUniform>(), 16 + 64 * MAX_LIGHTS);
    }

    #[test]
    fn directional_light_bakes_intensity_into_radiance() {
        let light = Light::directional(Vector3::new(0.0, -1.0, 0.0), [0.5, 0.25, 0.125], 4.0);
        let gpu = light.to_gpu(None);

        assert_eq!(gpu.color_kind, [2.0, 1.0, 0.5, 0.0]);
        assert_eq!(gpu.direction, [0.0, -1.0, 0.0, 0.0]);
        assert_eq!(gpu.position_range, [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn spot_light_precomputes_cone_cosines() {
        let light = Light::spot(
            Point3::new(1.0, 2.0, 3.0),
            Vector3::new(0.0, 0.0, 1.0),
            [1.0, 1.0, 1.0],
            1.0,
            10.0,
            0.0,
            std::f32::consts::FRAC_PI_2,
        );
        let gpu = light.to_gpu(None);

        assert_eq!(gpu.color_kind[3], 2.0);
        assert_eq!(gpu.position_range, [1.0, 2.0, 3.0, 10.0]);
        assert_eq!(gpu.cones[0], 1.0);
        assert!(gpu.cones[1].abs() < 1e-6);
        assert_eq!(gpu.cones[2], -1.0);
    }

    #[test]
    fn shadow_index_is_stored_in_cones_z() {
        let light = Light::spot(
            Point3::new(1.0, 2.0, 3.0),
            Vector3::new(0.0, 0.0, 1.0),
            [1.0, 1.0, 1.0],
            1.0,
            10.0,
            0.0,
            0.5,
        );
        for index in 0..4 {
            let gpu = light.to_gpu(Some(index));
            assert_eq!(gpu.cones[2], index as f32);
            assert_eq!(std::mem::size_of_val(&gpu), 64);
        }
    }
}
