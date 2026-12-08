use std::{cell::RefCell, collections::HashMap, num::NonZeroU32};

use crate::{
    asset::asset_types::texture_asset::{TextureAsset, TextureDimension, TextureFormat}, renderer::{resources::sampler::SamplerDescription, upload::texture::create_texture}, static_assert, util::slot_table::SlotTable,
};

/// Bindless texture and sampler array capacities.
pub const MAX_2D_TEXTURE_SLOTS: usize = 512;
pub const MAX_2D_ARRAY_TEXTURE_SLOTS: usize = 64;
pub const MAX_3D_TEXTURE_SLOTS: usize = 64;
pub const MAX_CUBE_TEXTURE_SLOTS: usize = 64;
pub const MAX_TOTAL_TEXTURE_SLOTS: usize = MAX_2D_TEXTURE_SLOTS + MAX_2D_ARRAY_TEXTURE_SLOTS + MAX_3D_TEXTURE_SLOTS + MAX_CUBE_TEXTURE_SLOTS;
pub const MAX_SAMPLER_SLOTS: usize = 128;

static_assert!(MAX_TOTAL_TEXTURE_SLOTS.is_multiple_of(64));

const TEXTURE_BITFIELD_WORDS: usize = MAX_TOTAL_TEXTURE_SLOTS / 64;
const SAMPLER_BITFIELD_WORDS: usize = MAX_SAMPLER_SLOTS / 64;

/// TODO: generation-based handles. This is a bare slot index, so a freed slot
/// reused by a different texture silently aliases every stale handle (the
/// classic ABA problem). It is currently masked only by the fact that nothing
/// ever frees a slot. Pack `index + generation` into the `u32` (512 slots
/// need only 9 index bits), store a per-slot generation in `SlotTable` that
/// is bumped on removal, and resolve handles through a checked lookup
/// instead of trusting the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampledTextureHandle {
    index: usize,
    view_type: wgpu::TextureViewDimension
}

impl SampledTextureHandle {
    pub(crate) fn new(index: usize, view_type: wgpu::TextureViewDimension) -> Self {
        Self { index, view_type }
    }

    pub fn index(self) -> usize { self.index as usize }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerHandle(u32);

impl SamplerHandle {
    pub fn index(self) -> usize { self.0 as usize }
    fn from_index(index: usize) -> Self { Self(index as u32) }
}

/// Reserved for future bindless SSBO support.
///
/// No storage buffer binding is part of the bindless layout yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StorageBufferHandle {
    _private: (),
}

#[derive(Debug, thiserror::Error)]
pub enum BindlessError {
    #[error("bindless slot table is full")]
    TableFull,
    #[error("requested bindless resource is not allocated")]
    NotAllocated,
}

/// Owns the read-only sampled textures and samplers exposed to shaders.
///
/// Render targets must not be inserted here. Use the post-processing
/// framebuffers (or another pass-owned target) for anything that is written to.
pub struct BindlessResources {
    sampled_textures: SlotTable<wgpu::TextureView, TEXTURE_BITFIELD_WORDS>,
    samplers: SlotTable<wgpu::Sampler, SAMPLER_BITFIELD_WORDS>,
    sampler_by_desc: HashMap<SamplerDescription, SamplerHandle>,

    white_texture: SampledTextureHandle,
    default_bump_texture: SampledTextureHandle,
    default_mrao_texture: SampledTextureHandle,
    default_sampler: SamplerHandle,

    bind_group_layout: wgpu::BindGroupLayout,

    // bind group is cached via interior mutability.
    // TODO: an explicit dirty flag checked when the bind group is bound
    // (e.g. in `SceneContext::bind_globals`) removes the interior mutability
    // while keeping the lazy rebuild, and is thread-ready without a mutex.
    cached_bind_group: RefCell<Option<wgpu::BindGroup>>
}

impl BindlessResources {
    pub const BGL_BINDLESS: [wgpu::BindGroupLayoutEntry; 5] = [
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
        assert!(limits.max_binding_array_elements_per_shader_stage >= MAX_2D_TEXTURE_SLOTS as u32);
        assert!(limits.max_binding_array_sampler_elements_per_shader_stage >= MAX_SAMPLER_SLOTS as u32);

        let mut ret = Self {
            sampled_textures: SlotTable::new(),
            samplers: SlotTable::new(),
            sampler_by_desc: HashMap::new(),
            white_texture: SampledTextureHandle::new(0, wgpu::TextureViewDimension::D2),
            default_bump_texture: SampledTextureHandle::new(0, wgpu::TextureViewDimension::D2),
            default_mrao_texture: SampledTextureHandle::new(0, wgpu::TextureViewDimension::D2),
            default_sampler: SamplerHandle(0),
            bind_group_layout: device.create_bind_group_layout(&Self::BGLD_BINDLESS),
            cached_bind_group: RefCell::new(None)
        };

        let white_texture = create_texture(
            device,
            queue,
            "White texture",
            &TextureAsset::from_single_color_texel(
                vec![255u8, 255, 255, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::D2,
            ),
        )
        .expect("failed to create the white texture");
        ret.white_texture = ret
            .create_sampled_texture(white_texture.create_view(&Default::default()))
            .expect("failed to allocate the white bindless texture");

        let default_normal_texture = create_texture(
            device,
            queue,
            "Default normal texture",
            &TextureAsset::from_single_color_texel(
                // Texels are interpreted as signed 8-bit integers.
                vec![128u8, 128, 255, 0],
                TextureFormat::Rgba8Unorm,
                TextureDimension::D2,
            ),
        )
        .expect("failed to create the default normal texture");
        ret.default_bump_texture = ret
            .create_sampled_texture(default_normal_texture.create_view(&Default::default()))
            .expect("failed to allocate the default normal bindless texture");

        let default_mrao_texture = create_texture(
            device,
            queue,
            "Default MRAO texture",
            &TextureAsset::from_single_color_texel(
                vec![0u8, 0, 0, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::D2,
            ),
        )
        .expect("failed to create the default MRAO texture");
        ret.default_mrao_texture = ret
            .create_sampled_texture(default_mrao_texture.create_view(&Default::default()))
            .expect("failed to allocate the default MRAO bindless texture");

        ret.default_sampler = ret
            .create_sampler(device, Default::default())
            .expect("failed to allocate the default bindless sampler");

        ret
    }

    pub fn get_white_texture(&self) -> SampledTextureHandle { self.white_texture }
    pub fn get_default_bump_texture(&self) -> SampledTextureHandle { self.default_bump_texture }
    pub fn get_default_mrao_texture(&self) -> SampledTextureHandle { self.default_mrao_texture }
    pub fn get_default_sampler(&self) -> SamplerHandle { self.default_sampler }

    /// Register a sampled texture.
    ///
    /// The bindless resource manager is only supposed to handle read-only
    /// resources. Do not pass views belonging to render targets.
    pub fn create_sampled_texture(
        &mut self,
        view: wgpu::TextureView,
    ) -> Result<SampledTextureHandle, BindlessError> {
        self.cached_bind_group.replace(None);
        let index = self.sampled_textures.insert(view).ok_or(BindlessError::TableFull)?;
        Ok(SampledTextureHandle::new(index, wgpu::TextureViewDimension::D2))
    }

    pub fn free_sampled_texture(&mut self, handle: SampledTextureHandle) {
        self.cached_bind_group.replace(None);
        self.sampled_textures.remove(handle.index());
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
        let handle = SamplerHandle::from_index(index);
        self.sampler_by_desc.insert(desc, handle);
        Ok(handle)
    }

    /// Remove a sampler from the manager.
    /// 
    /// Removing samplers from the bindless manager should be rarely needed.
    /// Sampler slots should be more than enough unless you are trying to mess
    /// around with LOD clamps and bias, which is not supported yet nonetheless.
    pub fn free_sampler(&mut self, handle: SamplerHandle) {
        self.cached_bind_group.replace(None);
        self.samplers.remove(handle.index());
        self.sampler_by_desc.retain(|_, v| *v != handle);
    }

    pub fn sampled_texture(&self, handle: SampledTextureHandle) -> Result<&wgpu::TextureView, BindlessError> {
        self.sampled_textures.get(handle.index()).ok_or(BindlessError::NotAllocated)
    }

    pub fn sampler(&self, handle: SamplerHandle) -> Result<&wgpu::Sampler, BindlessError> {
        self.samplers.get(handle.index()).ok_or(BindlessError::NotAllocated)
    }

    pub fn sampled_texture_count(&self) -> usize { self.sampled_textures.len() }
    pub fn sampler_count(&self) -> usize { self.samplers.len() }

    pub fn get_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Build the bind group for the read-only texture/sampler arrays.
    ///
    /// Freed slots below the high-water mark are filled with the default white
    /// texture / default sampler so there are no "holes" in the binding array,
    /// which is not supported by WGPU.
    /// (Apparently WGPU does not supports Vulkan null descriptor feature yet.)
    /// 
    /// The bind group is cached (see `cached_bind_group`) and only rebuilt
    /// after a table mutation invalidates it, so frames without uploads do
    /// not pay a rebuild. Rebuilds still allocate the fallback-filled entry
    /// vectors every time.
    ///
    /// TODO: pre-reserve the entry vectors so invalidation bursts (e.g. a
    /// whole `prepare_scene`) do not reallocate per rebuild.
    pub fn get_bind_group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        assert!(self.sampled_textures.len() > 0);
        assert!(self.samplers.len() > 0);

        if self.cached_bind_group.borrow().is_some() {
            return self.cached_bind_group.borrow().as_ref().unwrap().clone()
        }

        let texture_fallback = self
            .sampled_textures
            .get(self.white_texture.index())
            .expect("white bindless texture disappeared");
        let sampler_fallback = self
            .samplers
            .get(self.default_sampler.index())
            .expect("default bindless sampler disappeared");

        let texture_views: Vec<&wgpu::TextureView> = (0..self.sampled_textures.high_water())
            .map(|i| self.sampled_textures.get(i).unwrap_or(texture_fallback))
            .collect();
        let sampler_views: Vec<&wgpu::Sampler> = (0..self.samplers.high_water())
            .map(|i| self.samplers.get(i).unwrap_or(sampler_fallback))
            .collect();

        // NOTE: currently zero sized view array breaks WGPU validation.
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureViewArray(&texture_views),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureViewArray(&[]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureViewArray(&[]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureViewArray(&[]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::SamplerArray(&sampler_views),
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
