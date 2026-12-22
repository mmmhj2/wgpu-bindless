use std::{cell::RefCell, collections::HashMap, num::{NonZero, NonZeroU32}};

use crate::{
    asset::asset_types::texture_asset::{TexelData, TextureAsset, TextureDimension, TextureFormat}, renderer::{resources::{bindless_handles::{SampledTextureHandle, SampledTextureType, SamplerHandle, ShadowmapTextureHandle, StorageBufferHandle}, sampler::SamplerDescription}, upload::texture::create_texture}, static_assert, util::slot_table::SlotTable,
};

/// Bindless sampled-texture and sampler array capacities.
pub const MAX_2D_TEXTURE_SLOTS: usize = 512;
pub const MAX_2D_ARRAY_TEXTURE_SLOTS: usize = 64;
pub const MAX_3D_TEXTURE_SLOTS: usize = 64;
pub const MAX_CUBE_TEXTURE_SLOTS: usize = 64;
pub const MAX_DEPTH_TEXTURE_SLOTS: usize = 64;
pub const MAX_TOTAL_TEXTURE_SLOTS: usize = MAX_2D_TEXTURE_SLOTS
    + MAX_2D_ARRAY_TEXTURE_SLOTS
    + MAX_3D_TEXTURE_SLOTS
    + MAX_CUBE_TEXTURE_SLOTS
    + MAX_DEPTH_TEXTURE_SLOTS;
pub const MAX_SAMPLER_SLOTS: usize = 128;

const TEXTURE_2D_BITFIELD_WORDS: usize = MAX_2D_TEXTURE_SLOTS / 64;
const TEXTURE_2D_ARRAY_BITFIELD_WORDS: usize = MAX_2D_ARRAY_TEXTURE_SLOTS / 64;
const TEXTURE_3D_BITFIELD_WORDS: usize = MAX_3D_TEXTURE_SLOTS / 64;
const TEXTURE_CUBE_BITFIELD_WORDS: usize = MAX_CUBE_TEXTURE_SLOTS / 64;
const TEXTURE_DEPTH_BITFIELD_WORDS: usize = MAX_DEPTH_TEXTURE_SLOTS / 64;
const SAMPLER_BITFIELD_WORDS: usize = MAX_SAMPLER_SLOTS / 64;

static_assert!(MAX_2D_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_2D_ARRAY_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_3D_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_CUBE_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_DEPTH_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_SAMPLER_SLOTS.is_multiple_of(64)
);

#[derive(Debug, thiserror::Error)]
pub enum BindlessError {
    #[error("bindless slot table is full")]
    TableFull,
    #[error("requested bindless resource is not allocated")]
    NotAllocated,
}

/// Owns the read-only sampled textures and samplers exposed to shaders.
///
/// Render targets *except shadowmaps* **must not** be inserted here.
/// 
/// Use the post-processing framebuffers (or another pass-owned target) for
/// anything that is written to.
pub struct BindlessResources {
    textures_2d: SlotTable<wgpu::TextureView, TEXTURE_2D_BITFIELD_WORDS>,
    textures_2d_array: SlotTable<wgpu::TextureView, TEXTURE_2D_ARRAY_BITFIELD_WORDS>,
    textures_3d: SlotTable<wgpu::TextureView, TEXTURE_3D_BITFIELD_WORDS>,
    textures_cube: SlotTable<wgpu::TextureView, TEXTURE_CUBE_BITFIELD_WORDS>,
    textures_depth_2d: SlotTable<wgpu::TextureView, TEXTURE_DEPTH_BITFIELD_WORDS>,
    samplers: SlotTable<wgpu::Sampler, SAMPLER_BITFIELD_WORDS>,
    sampler_by_desc: HashMap<SamplerDescription, SamplerHandle>,

    white_texture: SampledTextureHandle,
    default_bump_texture: SampledTextureHandle,
    default_mrao_texture: SampledTextureHandle,
    default_2d_array_texture: SampledTextureHandle,
    default_3d_texture: SampledTextureHandle,
    default_cube_texture: SampledTextureHandle,
    default_depth_texture: ShadowmapTextureHandle,
    default_sampler: SamplerHandle,

    bind_group_layout: wgpu::BindGroupLayout,

    // bind group is cached via interior mutability.
    // TODO: an explicit dirty flag checked when the bind group is bound
    // (e.g. in `SceneContext::bind_globals`) removes the interior mutability
    // while keeping the lazy rebuild, and is thread-ready without a mutex.
    cached_bind_group: RefCell<Option<wgpu::BindGroup>>,
}

impl BindlessResources {
    pub const BGL_BINDLESS: [wgpu::BindGroupLayoutEntry; 6] = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::all(),
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(MAX_2D_TEXTURE_SLOTS as u32).unwrap()),
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::all(),
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(MAX_2D_ARRAY_TEXTURE_SLOTS as u32).unwrap()),
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::all(),
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(MAX_3D_TEXTURE_SLOTS as u32).unwrap()),
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::all(),
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(MAX_CUBE_TEXTURE_SLOTS as u32).unwrap()),
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::all(),
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(MAX_DEPTH_TEXTURE_SLOTS as u32).unwrap()),
        },
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::all(),
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: Some(NonZeroU32::new(MAX_SAMPLER_SLOTS as u32).unwrap()),
        },
    ];

    pub const BGLD_BINDLESS: wgpu::BindGroupLayoutDescriptor<'static> = wgpu::BindGroupLayoutDescriptor {
        label: Some("Bindless resource descriptor set layout"),
        entries: &Self::BGL_BINDLESS,
    };

    /// Create the bindless resource manager and allocate default placeholder resources.
    ///
    /// Default placeholder resources must be uploaded manually and cannot go
    /// through the asset uploading routine, as asset uploader depends on the
    /// bindless manager. They therefore use [`create_texture`] directly and
    /// register their views here instead of going through
    /// [`crate::renderer::upload::UploadContext`].
    ///
    /// Panics
    /// ---
    /// Panics when the device does not accept the full-length arrays declared
    /// by [`Self::BGL_BINDLESS`]. Such cases should be really rare as
    /// `GpuContext::create_device` already requests these limits.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let limits = device.limits();
        assert!(
            limits.max_binding_array_elements_per_shader_stage
                >= (MAX_TOTAL_TEXTURE_SLOTS + MAX_SAMPLER_SLOTS) as u32
        );
        assert!(
            limits.max_binding_array_sampler_elements_per_shader_stage
                >= MAX_SAMPLER_SLOTS as u32
        );

        let mut ret = Self {
            textures_2d: SlotTable::new(),
            textures_2d_array: SlotTable::new(),
            textures_3d: SlotTable::new(),
            textures_cube: SlotTable::new(),
            textures_depth_2d: SlotTable::new(),
            samplers: SlotTable::new(),
            sampler_by_desc: HashMap::new(),
            white_texture: SampledTextureHandle::new(0, SampledTextureType::D2),
            default_bump_texture: SampledTextureHandle::new(0, SampledTextureType::D2),
            default_mrao_texture: SampledTextureHandle::new(0, SampledTextureType::D2),
            default_2d_array_texture: SampledTextureHandle::new(0, SampledTextureType::D2Array),
            default_3d_texture: SampledTextureHandle::new(0, SampledTextureType::D3),
            default_cube_texture: SampledTextureHandle::new(0, SampledTextureType::Cube),
            default_depth_texture: ShadowmapTextureHandle::new(0),
            default_sampler: SamplerHandle::new(0),
            bind_group_layout: device.create_bind_group_layout(&Self::BGLD_BINDLESS),
            cached_bind_group: RefCell::new(None),
        };

        let one = NonZero::new(1u32).unwrap();

        let white_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "White texture",
            &TextureAsset::from_single_color_texel(
                vec![255u8, 255, 255, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::d2(one, one),
            ),
            SampledTextureType::D2,
        );
        ret.white_texture = white_texture;

        let default_normal_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "Default normal texture",
            &TextureAsset::from_single_color_texel(
                // Texels are interpreted as signed 8-bit integers.
                vec![128u8, 128, 255, 0],
                TextureFormat::Rgba8Unorm,
                TextureDimension::d2(one, one),
            ),
            SampledTextureType::D2,
        );
        ret.default_bump_texture = default_normal_texture;

        let default_mrao_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "Default MRAO texture",
            &TextureAsset::from_single_color_texel(
                vec![0u8, 0, 0, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::d2(one, one),
            ),
            SampledTextureType::D2,
        );
        ret.default_mrao_texture = default_mrao_texture;

        let default_2d_array_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "Default 2D array texture",
            &TextureAsset::from_single_color_texel(
                vec![0u8, 0, 0, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::d2_array(one, one, one),
            ),
            SampledTextureType::D2Array,
        );
        ret.default_2d_array_texture = default_2d_array_texture;

        let default_3d_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "Default 3D texture",
            &TextureAsset::from_single_color_texel(
                vec![0u8, 0, 0, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::d3(one, one, one),
            ),
            SampledTextureType::D3,
        );
        ret.default_3d_texture = default_3d_texture;

        // A cube view needs width == height and exactly six layers. The
        // importer stores skybox slices as a 2D array, so this mirrors that
        // layout instead of inventing a cube-specific asset representation.
        let cube_placeholder = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureDimension::d2_array(one, one, NonZero::new(6u32).unwrap()),
            sampler: Default::default(),
            texels: TexelData::Plain(vec![255u8; 4 * 6].into_boxed_slice()),
        };
        let default_cube_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "Default cube texture",
            &cube_placeholder,
            SampledTextureType::Cube,
        );
        ret.default_cube_texture = default_cube_texture;

        let depth_placeholder = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Default depth texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_placeholder_view = depth_placeholder.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Default depth texture view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        ret.default_depth_texture = ret
            .register_shadowmap(depth_placeholder_view)
            .expect("failed to allocate the default bindless depth texture slot");

        let default_sampler = ret
            .create_sampler(device, Default::default())
            .expect("failed to allocate the default bindless sampler");
        ret.default_sampler = default_sampler;

        ret
    }

    /// Create a texture with `create_texture`, make a view of `view_type`, and
    /// reserve a bindless slot for it.
    fn add_placeholder(
        bindless: &mut Self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        asset: &TextureAsset,
        view_type: SampledTextureType,
    ) -> SampledTextureHandle {
        let texture = create_texture(device, queue, label, asset)
            .unwrap_or_else(|error| panic!("failed to create the {label}: {error}"));
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(view_type.into()),
            ..Default::default()
        });
        bindless
            .register_sampled_texture(view, view_type)
            .unwrap_or_else(|error| panic!("failed to allocate the {label} bindless slot: {error}"))
    }

    pub fn get_white_texture(&self) -> SampledTextureHandle { self.white_texture }
    pub fn get_default_bump_texture(&self) -> SampledTextureHandle { self.default_bump_texture }
    pub fn get_default_mrao_texture(&self) -> SampledTextureHandle { self.default_mrao_texture }
    pub fn get_default_sampler(&self) -> SamplerHandle { self.default_sampler }
    pub fn get_default_depth_texture(&self) -> ShadowmapTextureHandle { self.default_depth_texture }

    /// The placeholder registered at slot 0 of `view_type`'s table.
    pub fn get_default_texture(&self, view_type: SampledTextureType) -> SampledTextureHandle {
        match view_type {
            SampledTextureType::D2 => self.white_texture,
            SampledTextureType::D2Array => self.default_2d_array_texture,
            SampledTextureType::D3 => self.default_3d_texture,
            SampledTextureType::Cube => self.default_cube_texture,
        }
    }

    /// Register a sampled color texture view.
    ///
    /// This table is strictly read-only: do not pass views belonging to render
    /// targets, and never pass a depth view. Shadow maps belong in the separate
    /// depth table via [`Self::register_depth_texture`].
    pub fn register_sampled_texture(
        &mut self,
        view: wgpu::TextureView,
        view_type: SampledTextureType,
    ) -> Result<SampledTextureHandle, BindlessError> {
        let index = match view_type {
            SampledTextureType::D2 => self.textures_2d.insert(view),
            SampledTextureType::D2Array => self.textures_2d_array.insert(view),
            SampledTextureType::D3 => self.textures_3d.insert(view),
            SampledTextureType::Cube => self.textures_cube.insert(view),
        }
        .ok_or(BindlessError::TableFull)?;

        self.cached_bind_group.replace(None);
        Ok(SampledTextureHandle::new(index, view_type))
    }

    /// Remove a sampled texture from its type's table.
    ///
    /// Slot 0 of every table is the fallback used to fill holes in the bind
    /// group, so freeing it is refused.
    pub fn free_sampled_texture(&mut self, handle: SampledTextureHandle) {
        if handle == self.get_default_texture(handle.view_type()) {
            log::warn!("refusing to free the bindless fallback texture");
            return;
        }

        let removed = match handle.view_type() {
            SampledTextureType::D2 => self.textures_2d.remove(handle.index()),
            SampledTextureType::D2Array => self.textures_2d_array.remove(handle.index()),
            SampledTextureType::D3 => self.textures_3d.remove(handle.index()),
            SampledTextureType::Cube => self.textures_cube.remove(handle.index()),
        };

        if removed.is_some() {
            self.cached_bind_group.replace(None);
        }
    }

    /// Registers a 2D depth texture.
    /// 
    /// WGPU forbids using a texture as render targets and sampled textures at
    /// the same time. Therefore shadow map passes **must not** use the bindless
    /// bind group.
    /// 
    /// WGPU only supports binding depth texture as unfilterable texture,
    /// and unfilterable textures must be bound separately from filterable
    /// texture. Therefore depth textures must be handled separately.
    /// 
    /// If more unfilterable 2D textures are needed, we can convert this enum
    /// to `D2Unfilterable`.
    pub fn register_shadowmap(
        &mut self,
        view: wgpu::TextureView,
    ) -> Result<ShadowmapTextureHandle, BindlessError> {
        assert!(
            view.texture().usage().contains(
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            ),
            "a shadow map needs RENDER_ATTACHMENT | TEXTURE_BINDING usage"
        );
        assert!(view.texture().format().has_depth_aspect());

        let index = self
            .textures_depth_2d
            .insert(view)
            .ok_or(BindlessError::TableFull)?;
        self.cached_bind_group.replace(None);
        Ok(ShadowmapTextureHandle::new(index))
    }

    pub fn create_sampler(
        &mut self,
        device: &wgpu::Device,
        desc: SamplerDescription,
    ) -> Result<SamplerHandle, BindlessError> {
        if let Some(handle) = self.sampler_by_desc.get(&desc) {
            return Ok(*handle);
        }
        self.cached_bind_group.replace(None);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor::from(&desc));
        let index = self.samplers.insert(sampler).ok_or(BindlessError::TableFull)?;
        let handle = SamplerHandle::new(index);
        self.sampler_by_desc.insert(desc, handle);
        Ok(handle)
    }

    /// Remove a sampler from the manager.
    ///
    /// Removing samplers from the bindless manager should be rarely needed.
    /// Sampler slots should be more than enough unless you are trying to mess
    /// around with LOD clamps and bias, which is not supported yet nonetheless.
    ///
    /// The default sampler at slot 0 is the fallback used to fill holes in the
    /// bind group, so freeing it is refused.
    pub fn free_sampler(&mut self, handle: SamplerHandle) {
        if handle == self.default_sampler {
            log::warn!("refusing to free the bindless fallback sampler");
            return;
        }

        self.cached_bind_group.replace(None);
        self.samplers.remove(handle.index());
        self.sampler_by_desc.retain(|_, v| *v != handle);
    }

    pub fn sampled_texture(&self, handle: SampledTextureHandle) -> Result<&wgpu::TextureView, BindlessError> {
        let view = match handle.view_type() {
            SampledTextureType::D2 => self.textures_2d.get(handle.index()),
            SampledTextureType::D2Array => self.textures_2d_array.get(handle.index()),
            SampledTextureType::D3 => self.textures_3d.get(handle.index()),
            SampledTextureType::Cube => self.textures_cube.get(handle.index()),
        };
        view.ok_or(BindlessError::NotAllocated)
    }

    /// Resolve a handle from the dedicated depth table.
    ///
    /// See [`Self::register_depth_texture`] for the pass-ordering contract that
    /// makes reading a registered shadow map sound.
    pub fn shadowmap_texture(
        &self,
        handle: ShadowmapTextureHandle,
    ) -> Result<&wgpu::TextureView, BindlessError> {
        self.textures_depth_2d
            .get(handle.index())
            .ok_or(BindlessError::NotAllocated)
    }

    pub fn sampler(&self, handle: SamplerHandle) -> Result<&wgpu::Sampler, BindlessError> {
        self.samplers.get(handle.index()).ok_or(BindlessError::NotAllocated)
    }

    /// Total number of registered sampled textures, including placeholders.
    pub fn sampled_texture_count(&self) -> usize {
        self.textures_2d.len()
            + self.textures_2d_array.len()
            + self.textures_3d.len()
            + self.textures_cube.len()
    }

    /// Number of registered textures of one type, including its placeholder.
    pub fn sampled_texture_count_of(&self, view_type: SampledTextureType) -> usize {
        match view_type {
            SampledTextureType::D2 => self.textures_2d.len(),
            SampledTextureType::D2Array => self.textures_2d_array.len(),
            SampledTextureType::D3 => self.textures_3d.len(),
            SampledTextureType::Cube => self.textures_cube.len(),
        }
    }

    pub fn sampler_count(&self) -> usize { self.samplers.len() }

    /// Number of registered depth textures, including the slot-0 placeholder.
    pub fn depth_texture_count(&self) -> usize { self.textures_depth_2d.len() }

    pub fn get_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Build the bind group for the texture and sampler arrays.
    ///
    /// The color tables and sampler table are read-only. The depth table
    /// (binding 4) may contain shadow-map render targets. Callers must keep
    /// those maps read-only by pass order whenever this bind group is bound.
    ///
    /// Freed slots below the high-water mark are filled with the type-correct
    /// placeholder so there are no "holes" in the binding array, which is not
    /// supported by WGPU.
    /// (Apparently WGPU does not supports Vulkan null descriptor feature yet.)
    ///
    /// The bind group is cached (see `cached_bind_group`) and only rebuilt
    /// after a table mutation invalidates it, so frames without uploads do
    /// not pay a rebuild.
    pub fn get_bind_group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        if let Some(bind_group) = self.cached_bind_group.borrow().as_ref() {
            return bind_group.clone()
        }

        let texture_2d = dense_views(
            &self.textures_2d,
            self.sampled_texture(self.white_texture)
                .expect("white bindless texture disappeared"),
        );
        let texture_2d_array = dense_views(
            &self.textures_2d_array,
            self.sampled_texture(self.default_2d_array_texture)
                .expect("default 2D array bindless texture disappeared"),
        );
        let texture_3d = dense_views(
            &self.textures_3d,
            self.sampled_texture(self.default_3d_texture)
                .expect("default 3D bindless texture disappeared"),
        );
        let texture_cube = dense_views(
            &self.textures_cube,
            self.sampled_texture(self.default_cube_texture)
                .expect("default cube bindless texture disappeared"),
        );
        let depth_textures = dense_views(
            &self.textures_depth_2d,
            self.shadowmap_texture(self.default_depth_texture)
                .expect("default depth bindless texture disappeared"),
        );
        let sampler_fallback = self
            .sampler(self.default_sampler)
            .expect("default bindless sampler disappeared");
        let samplers = dense_samplers(&self.samplers, sampler_fallback);

        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureViewArray(&texture_2d),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureViewArray(&texture_2d_array),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureViewArray(&texture_3d),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureViewArray(&texture_cube),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureViewArray(&depth_textures),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::SamplerArray(&samplers),
            },
        ];

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: self.get_bind_group_layout(),
            entries: &entries,
        });

        self.cached_bind_group.replace(Some(bg.clone()));
        bg
    }

    /// Reserved for future bindless SSBO support.
    ///
    /// This intentionally does not add a storage binding to the bind group
    /// layout yet.
    pub fn create_storage_buffer(&mut self, _buffer: wgpu::Buffer) -> StorageBufferHandle {
        self.cached_bind_group.replace(None);
        todo!("bindless storage buffers are not implemented yet")
    }
}

fn dense_views<'a, const BITFIELD_WORDS: usize>(
    table: &'a SlotTable<wgpu::TextureView, BITFIELD_WORDS>,
    fallback: &'a wgpu::TextureView,
) -> Vec<&'a wgpu::TextureView> {
    let views: Vec<&wgpu::TextureView> = (0..table.high_water())
        .map(|index| table.get(index).unwrap_or(fallback))
        .collect();
    // WGPU rejects zero-length binding arrays even with partially bound arrays.
    assert!(!views.is_empty(), "Found empty array for texture views. This should not happen as default views should exist.");
    views
}
fn dense_samplers<'a, const BITFIELD_WORDS: usize>(
    table: &'a SlotTable<wgpu::Sampler, BITFIELD_WORDS>,
    fallback: &'a wgpu::Sampler,
) -> Vec<&'a wgpu::Sampler> {
    let mut samplers: Vec<&wgpu::Sampler> = (0..table.high_water())
        .map(|index| table.get(index).unwrap_or(fallback))
        .collect();
    if samplers.is_empty() {
        samplers.push(fallback);
    }
    samplers
}
