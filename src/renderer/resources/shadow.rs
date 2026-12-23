use std::num::NonZero;

use bytemuck::Zeroable;
use nalgebra::{Matrix4, Point3, Vector3};
use nalgebra_glm as glm;

use crate::{renderer::resources::{
        bindless::BindlessResources,
        bindless_handles::ShadowmapTextureHandle,
        camera::{CameraPerspective, HasViewProjectionMatrix},
        lighting::{Light, LightKindEnum, MAX_LIGHTS},
    }, static_assert};

/// Per-light data shared by its shadow pass and the main scene.
///
/// Layout must stay in sync with `ShadowData` in `shadow_depth.wgsl` and in
/// `bindless_header.wgsl` (consumed by main-pass shaders).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShadowData {
    /// World -> light clip space matrix.
    pub light_vp: [[f32; 4]; 4],
    /// `enabled`, normal bias in texels, `tan(outer_cone)`, depth bias.
    pub params: [f32; 4],
    /// Depth-table slot, map size, reserved, reserved.
    pub info: [u32; 4],
}

/// The shared `ShadowData[4]` uniform buffer.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShadowUniform {
    pub lights: [ShadowData; MAX_SHADOWED_SPOT_LIGHTS],
}

/// Maximum number of spot lights that can cast shadows at the same time.
pub const MAX_SHADOWED_SPOT_LIGHTS: usize = 4;
/// Format of every shadow map.
pub const DEFAULT_SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Size of one [`ShadowData`] in bytes.
pub const SHADOW_DATA_SIZE: usize = std::mem::size_of::<ShadowData>();
/// Size of the complete [`ShadowUniform`] in bytes.
pub const SHADOW_UNIFORM_SIZE: usize = std::mem::size_of::<ShadowUniform>();

static_assert!(SHADOW_UNIFORM_SIZE == SHADOW_DATA_SIZE * MAX_SHADOWED_SPOT_LIGHTS);

// Matches expected shader layout.
static_assert!(std::mem::offset_of!(ShadowData, light_vp) == 0);
static_assert!(std::mem::offset_of!(ShadowData, params) == 64);
static_assert!(std::mem::offset_of!(ShadowData, info) == 80);

/// Shadow-map subsystem configuration. `None` (the default) allocates no
/// shadow maps at all.
#[derive(Debug, Clone)]
pub struct ShadowConfig {
    /// Edge length of each square shadow map. Every enabled light owns one
    /// `Depth32Float` map of this size.
    pub map_size: u32,
    /// Scale of the normal offset, expressed in shadow-map texels.
    pub normal_bias_texels: f32,
    /// Near plane of the spot light's perspective projection.
    pub near_plane: f32,
    /// Added to the fragment depth before it is written to the shadow map.
    pub depth_bias: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            map_size: 1024,
            normal_bias_texels: 1.5,
            near_plane: 0.05,
            depth_bias: 0.0005,
        }
    }
}

/// One shadow map.
pub struct ShadowMap {
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    bindless_handle: ShadowmapTextureHandle,
}

impl ShadowMap {
    /// The `Depth32Float` texture written by this map's shadow pass.
    pub fn depth_texture(&self) -> &wgpu::Texture { &self.depth_texture }

    /// Raw depth view of one shadow slot.
    pub fn depth_view(&self) -> &wgpu::TextureView { &self.depth_view }

    /// Handle in the dedicated bindless depth table.
    pub fn bindless_handle(&self) -> ShadowmapTextureHandle { self.bindless_handle }
}

/// Result of assigning lights to shadow-map slots for one frame.
///
/// Produced by [`ShadowManager::update_lights`]. The same value must be handed
/// to [`crate::renderer::resources::lighting::LightingManager::upload_lights_with_shadows`]
/// so the light uniform and the shadow uniform agree on indices.
/// 
/// # Examples
/// 
/// ```
/// # use nalgebra::{Point3, Vector3, Vector4};
/// # use rust_renderer::renderer::resources::lighting::Light;
/// # use rust_renderer::renderer::resources::shadow::*;
/// fn spot(position: Point3<f32>, direction: Vector3<f32>) -> Light {
///     Light::spot(
///         position,
///         direction,
///         [1.0, 1.0, 1.0],
///         1.0,
///         10.0,
///         0.1,
///         0.5,
///     )
/// }
/// 
/// let lights: Vec<_> = (0..6)
///     .map(|_| spot(Point3::origin(), Vector3::z()))
///     .collect();
/// let assignments = ShadowAssignments::assign(&lights, 0.05);
/// assert_eq!(assignments.active_count(), MAX_SHADOWED_SPOT_LIGHTS);
/// assert_eq!(assignments.shadow_index(3), Some(3));
/// assert_eq!(assignments.shadow_index(4), None);
/// assert_eq!(assignments.shadow_index(5), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct ShadowAssignments {
    /// `-1` = unshadowed, otherwise the shadow index (`0..4`) for the light.
    by_light: [i32; MAX_LIGHTS],
    /// Original light index for each active shadow index.
    active_lights: [u32; MAX_SHADOWED_SPOT_LIGHTS],
    active_count: usize,
}

impl ShadowAssignments {
    /// An assignment where no light casts a shadow.
    pub fn disabled() -> Self {
        Self {
            by_light: [-1; MAX_LIGHTS],
            active_lights: [0; MAX_SHADOWED_SPOT_LIGHTS],
            active_count: 0,
        }
    }

    /// Assign the first [`MAX_SHADOWED_SPOT_LIGHTS`] valid spot lights, in
    /// input order, to shadow slots `0..4`.
    pub fn assign(lights: &[Light], near_plane: f32) -> Self {
        let mut ret = Self::disabled();
        for (light_index, light) in lights.iter().enumerate().take(MAX_LIGHTS) {
            if ret.active_count == MAX_SHADOWED_SPOT_LIGHTS {
                break;
            }
            if !valid_spot(light, near_plane) {
                continue;
            }
            let shadow_index = ret.active_count;
            ret.by_light[light_index] = shadow_index as i32;
            ret.active_lights[shadow_index] = light_index as u32;
            ret.active_count += 1;
        }
        ret
    }

    /// Shadow-map slot (`0..4`) of `light_index`, if the light casts a shadow.
    pub fn shadow_index(&self, light_index: usize) -> Option<usize> {
        let index = *self.by_light.get(light_index)?;
        (index >= 0).then_some(index as usize)
    }

    /// Iterate `(shadow index, original light index)` in slot order.
    pub fn active(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.active_lights[..self.active_count]
            .iter()
            .copied()
            .enumerate()
    }

    /// Number of active shadow casters.
    pub fn active_count(&self) -> usize { self.active_count }
}

/// Whether a light can drive a spot shadow map.
///
/// Invalid lights still participate in ordinary lighting, they just receive no
/// shadow slot and therefore no shadow data.
/// 
/// # Example
/// 
/// ```
/// # use nalgebra::{Point3, Vector3};
/// # use rust_renderer::renderer::resources::lighting::*;
/// # use rust_renderer::renderer::resources::shadow::*;
/// let mut light = Light::spot(
///     Point3::origin(),
///     Vector3::z(),
///     [1.0, 1.0, 1.0],
///     1.0,
///     10.0,
///     0.1,
///     0.5,
/// );
/// assert!(valid_spot(&light, 0.05));
/// assert!(valid_spot(&light, 9.99));
/// assert!(!valid_spot(&light, 10.0));
/// assert!(!valid_spot(&light, 10.01));
///
/// if let LightKindEnum::Spot(spot) = &mut light.light {
///     spot.cutoff = LightCutoff::default();
/// }
/// assert!(!valid_spot(&light, 0.05));
///
/// for invalid in [
///     Light::spot(
///         Point3::new(f32::NAN, 0.0, 0.0),
///         Vector3::z(),
///         [1.0; 3],
///         1.0,
///         10.0,
///         0.1,
///         0.5,
///     ),
///     Light::spot(
///         Point3::origin(),
///         Vector3::new(0.0, 0.0, f32::INFINITY),
///         [1.0; 3],
///         1.0,
///         10.0,
///         0.1,
///         0.5,
///     ),
///     Light::spot(
///         Point3::origin(),
///         Vector3::z(),
///         [1.0; 3],
///         1.0,
///         f32::INFINITY,
///         0.1,
///         0.5,
///     ),
/// ] {
///     assert!(!valid_spot(&invalid, 0.05));
/// }
/// ```
pub fn valid_spot(light: &Light, near_plane: f32) -> bool {
    let LightKindEnum::Spot(spot) = &light.light else {
        return false;
    };
    let c = &spot.cutoff;
    let finite = spot.position.x.is_finite()
        && spot.position.y.is_finite()
        && spot.position.z.is_finite()
        && spot.direction.x.is_finite()
        && spot.direction.y.is_finite()
        && spot.direction.z.is_finite()
        && c.range.is_finite()
        && c.inner_cone.is_finite()
        && c.outer_cone.is_finite();
    if !finite {
        log::debug!("Spot light {:?} is rejected due to infinite parameter.", light);
        return false;
    }

    let cone = c.inner_cone >= 0.0
        && c.inner_cone <= c.outer_cone
        && c.outer_cone > 0.0
        && c.outer_cone < std::f32::consts::FRAC_PI_2;
    if !cone {
        log::debug!("Spot light {:?} is rejected due to invalid light cone.", light);
        return false;
    }
    
    spot.direction.norm() > 1e-6
        && c.range > near_plane
}

/// View-projection matrix of a spot light, already converted to WGPU NDC.
///
/// `direction` points from the light towards the lit region. `outer_cone` is
/// the half-angle of the cone, so the vertical field of view is twice that
/// angle.
pub fn spot_light_view_projection(
    position: &Point3<f32>,
    direction: &Vector3<f32>,
    outer_cone: f32,
    near_plane: f32,
    range: f32,
) -> Matrix4<f32> {
    let direction = direction.normalize();
    let up = if direction.dot(&Vector3::y()).abs() > 0.99 {
        Vector3::z()
    } else {
        Vector3::y()
    };
    let target = position + direction;
    let view = glm::look_at_rh(&position.coords, &target.coords, &up);
    let projection = glm::perspective(1.0, 2.0 * outer_cone, near_plane, range);
    Matrix4::from(<CameraPerspective as HasViewProjectionMatrix>::OPENGL_TO_WGPU_MATRIX)
        * projection
        * view
}

/// World-space normal offset at a receiver `distance` from the light.
///
/// Mirrors the formula used by the shadow sampling shader: the projected texel
/// size grows with distance and with `tan(outer_cone)`.
pub fn normal_bias_world(
    distance: f32,
    tan_outer_cone: f32,
    map_size: u32,
    normal_bias_texels: f32,
) -> f32 {
    let texel_world = 2.0 * distance * tan_outer_cone / map_size as f32;
    normal_bias_texels * texel_world
}

/// Owns the shadow maps, the shared shadow uniform buffer and its bind group.
///
/// With `None` as configuration the manager is disabled: no shadow map is
/// allocated and no bindless depth slot is consumed. The shared uniform buffer
/// still exists (zero initialized) and the pass bind group stays valid.
pub struct ShadowManager {
    maps: Vec<ShadowMap>,
    uniform_buffer: wgpu::Buffer,
    pass_bind_group_layout: wgpu::BindGroupLayout,
    pass_bind_group: wgpu::BindGroup,
    config: Option<ShadowConfig>,
}

impl ShadowManager {
    /// Shadow map bindings.
    /// 
    /// Occupies the zeroth bind group. This bind group will not be mutated
    /// when rendering to the shadow map, and therefore precedes other bind
    /// groups.
    const BGL_SHADOW_PASS: [wgpu::BindGroupLayoutEntry; 1] = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZero::new(SHADOW_UNIFORM_SIZE as u64),
            },
            count: None,
        }
    ];

    const BGLD_SHADOW_PASS: wgpu::BindGroupLayoutDescriptor<'static> =
        wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow pass bind group layout"),
            entries: &Self::BGL_SHADOW_PASS,
        };

    /// Create the shadow manager.
    ///
    /// `Some(config)` allocates and registers four `Depth32Float` shadow maps
    /// with the bindless depth table. `None` allocates no map and reports a
    /// disabled manager.
    ///
    /// Panic
    /// ---
    /// Panics when `config` has an invalid value (zero or too large map size,
    /// non-positive near plane, negative or non-finite bias values).
    pub fn new(
        device: &wgpu::Device,
        bindless: &mut BindlessResources,
        config: Option<ShadowConfig>,
    ) -> Self {
        if let Some(config) = &config {
            assert!(config.map_size > 0, "shadow map_size must be greater than zero");
            assert!(
                config.map_size <= device.limits().max_texture_dimension_2d,
                "shadow map_size {} exceeds the device limit {}",
                config.map_size,
                device.limits().max_texture_dimension_2d,
            );
            assert!(
                config.near_plane.is_finite() && config.near_plane > 0.0,
                "shadow near_plane must be finite and positive"
            );
            assert!(
                config.normal_bias_texels.is_finite() && config.normal_bias_texels >= 0.0,
                "shadow normal_bias_texels must be finite and non-negative"
            );
            assert!(
                config.depth_bias.is_finite() && config.depth_bias >= 0.0,
                "shadow depth_bias must be finite and non-negative"
            );
        }

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow uniform buffer"),
            size: SHADOW_UNIFORM_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass_bind_group_layout = device.create_bind_group_layout(&Self::BGLD_SHADOW_PASS);
        let pass_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow pass bind group"),
            layout: &pass_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let mut maps = Vec::new();
        if let Some(config) = &config {
            for shadow_index in 0..MAX_SHADOWED_SPOT_LIGHTS {
                let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&format!("Shadow map {shadow_index}")),
                    size: wgpu::Extent3d {
                        width: config.map_size,
                        height: config.map_size,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: DEFAULT_SHADOW_DEPTH_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(&format!("Shadow map {shadow_index} depth view")),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    ..Default::default()
                });
                let bindless_handle = bindless
                    .register_shadowmap(depth_view.clone())
                    .expect("failed to allocate a shadow map depth bindless slot");
                maps.push(ShadowMap {
                    depth_texture,
                    depth_view,
                    bindless_handle,
                });
            }
        }

        Self {
            maps,
            uniform_buffer,
            pass_bind_group_layout,
            pass_bind_group,
            config,
        }
    }

    /// Whether shadow maps were allocated.
    pub fn is_enabled(&self) -> bool { self.config.is_some() }

    /// The configuration the manager was created with.
    pub fn config(&self) -> Option<&ShadowConfig> { self.config.as_ref() }

    /// Recompute the shadow assignments and rewrite the whole uniform buffer.
    ///
    /// The whole buffer is always written. Unused or invalid slots are zero so
    /// stale matrices or handles cannot leak from a previous frame. Returns the
    /// assignment token to pass to the shadow passes and to
    /// [`crate::renderer::resources::lighting::LightingManager::upload_lights_with_shadows`].
    pub fn update_lights(&self, queue: &wgpu::Queue, lights: &[Light]) -> ShadowAssignments {
        let Some(config) = &self.config else {
            return ShadowAssignments::disabled();
        };
        let assignments = ShadowAssignments::assign(lights, config.near_plane);
        let mut uniform = ShadowUniform::zeroed();
        for (shadow_index, light_index) in assignments.active() {
            let Some(light) = lights.get(light_index as usize) else { continue };
            let LightKindEnum::Spot(spot) = &light.light else { continue };
            let Some(map) = self.maps.get(shadow_index) else { continue };
            let light_vp = spot_light_view_projection(
                &spot.position,
                &spot.direction,
                spot.cutoff.outer_cone,
                config.near_plane,
                spot.cutoff.range,
            );
            uniform.lights[shadow_index] = ShadowData {
                light_vp: light_vp.into(),
                params: [
                    1.0,
                    config.normal_bias_texels,
                    spot.cutoff.outer_cone.tan(),
                    config.depth_bias,
                ],
                info: [map.bindless_handle.index() as u32, config.map_size, 0, 0],
            };
        }
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        assignments
    }

    /// Group-0 layout of the depth-only shadow pass (the shared shadow UBO).
    pub fn pass_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.pass_bind_group_layout
    }

    /// Group-0 bind group of the depth-only shadow pass.
    pub fn pass_bind_group(&self) -> &wgpu::BindGroup { &self.pass_bind_group }

    /// The shared shadow UBO, also referenced by the scene's lighting group.
    pub fn uniform_buffer(&self) -> &wgpu::Buffer { &self.uniform_buffer }

    /// Raw depth view of one shadow slot.
    pub fn map_depth_view(&self, shadow_index: usize) -> Option<&wgpu::TextureView> {
        self.maps.get(shadow_index).map(|map| &map.depth_view)
    }

    /// The shadow map owning one shadow slot.
    pub fn map(&self, shadow_index: usize) -> Option<&ShadowMap> {
        self.maps.get(shadow_index)
    }

    /// Number of allocated shadow maps.
    pub fn map_count(&self) -> Option<NonZero<usize>> {
        self.maps.len().try_into().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector4;

    fn spot(position: Point3<f32>, direction: Vector3<f32>) -> Light {
        Light::spot(
            position,
            direction,
            [1.0, 1.0, 1.0],
            1.0,
            10.0,
            0.1,
            0.5,
        )
    }

    fn ndc(light_vp: &Matrix4<f32>, point: Point3<f32>) -> Vector3<f32> {
        let clip = light_vp * Vector4::new(point.x, point.y, point.z, 1.0);
        clip.xyz() / clip.w
    }

    #[test]
    fn disabled_assignments_have_no_shadow() {
        let assignments = ShadowAssignments::disabled();
        for i in 0..MAX_LIGHTS {
            assert_eq!(assignments.shadow_index(i), None);
        }
        assert_eq!(assignments.shadow_index(usize::MAX), None);
        assert_eq!(assignments.active_count(), 0);
        assert_eq!(assignments.active().count(), 0);
    }

    #[test]
    fn assignments_skip_non_spots_and_invalid_spots_in_input_order() {
        let mut lights = vec![
            Light::directional(Vector3::new(0.0, -1.0, 0.0), [1.0; 3], 1.0),
            Light::point(Point3::origin(), [1.0; 3], 1.0, Some(10.0)),
            spot(Point3::origin(), Vector3::z()),
            spot(Point3::origin(), Vector3::x()),
        ];
        lights.push(spot(Point3::origin(), Vector3::zeros()));
        lights.push(Light::spot(
            Point3::origin(),
            Vector3::z(),
            [1.0; 3],
            1.0,
            10.0,
            0.0,
            std::f32::consts::FRAC_PI_2,
        ));
        lights.push(Light::spot(
            Point3::origin(),
            Vector3::z(),
            [1.0; 3],
            1.0,
            10.0,
            0.5,
            0.2,
        ));
        lights.push(Light::spot(
            Point3::origin(),
            Vector3::z(),
            [1.0; 3],
            1.0,
            0.01,
            0.1,
            0.5,
        ));
        lights.push(spot(Point3::origin(), Vector3::y()));
        lights.push(spot(Point3::origin(), -Vector3::y()));

        let assignments = ShadowAssignments::assign(&lights, 0.05);
        assert_eq!(assignments.shadow_index(0), None);
        assert_eq!(assignments.shadow_index(1), None);
        assert_eq!(assignments.shadow_index(2), Some(0));
        assert_eq!(assignments.shadow_index(3), Some(1));
        assert_eq!(assignments.shadow_index(4), None);
        assert_eq!(assignments.shadow_index(5), None);
        assert_eq!(assignments.shadow_index(6), None);
        assert_eq!(assignments.shadow_index(7), None);
        assert_eq!(assignments.shadow_index(8), Some(2));
        assert_eq!(assignments.shadow_index(9), Some(3));
        assert_eq!(assignments.active_count(), 4);
        let active: Vec<_> = assignments.active().collect();
        assert_eq!(active, vec![(0, 2), (1, 3), (2, 8), (3, 9)]);
    }

    #[test]
    fn assignments_handle_fewer_than_four_spots() {
        for count in [1usize, 3] {
            let lights: Vec<_> = (0..count)
                .map(|_| spot(Point3::origin(), Vector3::z()))
                .collect();
            let assignments = ShadowAssignments::assign(&lights, 0.05);
            assert_eq!(assignments.active_count(), count);
            for i in 0..count {
                assert_eq!(assignments.shadow_index(i), Some(i));
            }
        }
    }

    #[test]
    fn spot_view_projection_centers_its_axis() {
        let position = Point3::new(1.0, 2.0, 3.0);
        let direction = Vector3::new(0.0, 0.0, -1.0);
        let vp = spot_light_view_projection(&position, &direction, 0.5, 0.05, 10.0);

        let center = ndc(&vp, position + direction * 5.0);
        assert!(center.x.abs() < 1e-5, "center x = {}", center.x);
        assert!(center.y.abs() < 1e-5, "center y = {}", center.y);
        assert!(center.z > 0.0 && center.z < 1.0, "center z = {}", center.z);

        let near = ndc(&vp, position + direction * 0.05);
        assert!(near.z.abs() < 1e-4, "near z = {}", near.z);
        let far = ndc(&vp, position + direction * 9.999);
        assert!((far.z - 1.0).abs() < 1e-2, "far z = {}", far.z);

        let outside = ndc(&vp, position + direction * 1.0 + Vector3::x() * 10.0);
        assert!(outside.x.abs() > 1.0 || outside.y.abs() > 1.0);
    }

    #[test]
    fn spot_up_vector_switches_near_the_vertical_axis() {
        for direction in [Vector3::y(), -Vector3::y()] {
            let vp = spot_light_view_projection(
                &Point3::origin(),
                &direction,
                0.5,
                0.05,
                10.0,
            );
            assert!(vp.iter().all(|v| v.is_finite()), "matrix = {vp}");
            let center = ndc(&vp, Point3::origin() + direction * 2.0);
            assert!(center.x.abs() < 1e-5);
            assert!(center.y.abs() < 1e-5);
        }
    }

    #[test]
    fn normal_bias_scales_with_distance_cone_and_texels() {
        let base = normal_bias_world(10.0, 0.5, 1024, 1.5);
        assert!((base - 1.5 * 2.0 * 10.0 * 0.5 / 1024.0).abs() < 1e-6);
        assert!((normal_bias_world(20.0, 0.5, 1024, 1.5) - 2.0 * base).abs() < 1e-6);
        assert!((normal_bias_world(10.0, 1.0, 1024, 1.5) - 2.0 * base).abs() < 1e-6);
        assert!((normal_bias_world(10.0, 0.5, 512, 1.5) - 2.0 * base).abs() < 1e-6);
        assert!((normal_bias_world(10.0, 0.5, 1024, 3.0) - 2.0 * base).abs() < 1e-6);
    }
}
