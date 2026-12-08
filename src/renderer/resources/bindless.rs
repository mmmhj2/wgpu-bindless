use std::{cell::RefCell, collections::HashMap, num::{NonZero, NonZeroU32}};

use crate::{
    asset::asset_types::texture_asset::{TexelData, TextureAsset, TextureDimension, TextureFormat}, renderer::{resources::sampler::SamplerDescription, upload::texture::create_texture}, static_assert, util::slot_table::SlotTable,
};

/// Bindless sampled-texture and sampler array capacities.
pub const MAX_2D_TEXTURE_SLOTS: usize = 512;
pub const MAX_2D_ARRAY_TEXTURE_SLOTS: usize = 64;
pub const MAX_3D_TEXTURE_SLOTS: usize = 64;
pub const MAX_CUBE_TEXTURE_SLOTS: usize = 64;
pub const MAX_TOTAL_TEXTURE_SLOTS: usize = MAX_2D_TEXTURE_SLOTS
    + MAX_2D_ARRAY_TEXTURE_SLOTS
    + MAX_3D_TEXTURE_SLOTS
    + MAX_CUBE_TEXTURE_SLOTS;
pub const MAX_SAMPLER_SLOTS: usize = 128;

const TEXTURE_2D_BITFIELD_WORDS: usize = MAX_2D_TEXTURE_SLOTS / 64;
const TEXTURE_2D_ARRAY_BITFIELD_WORDS: usize = MAX_2D_ARRAY_TEXTURE_SLOTS / 64;
const TEXTURE_3D_BITFIELD_WORDS: usize = MAX_3D_TEXTURE_SLOTS / 64;
const TEXTURE_CUBE_BITFIELD_WORDS: usize = MAX_CUBE_TEXTURE_SLOTS / 64;
const SAMPLER_BITFIELD_WORDS: usize = MAX_SAMPLER_SLOTS / 64;

static_assert!(MAX_2D_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_2D_ARRAY_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_3D_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_CUBE_TEXTURE_SLOTS.is_multiple_of(64),
    MAX_SAMPLER_SLOTS.is_multiple_of(64)
);

/// The view dimension a sampled texture is registered under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampledTextureType {
    D2,
    D2Array,
    D3,
    Cube,
}

impl From<SampledTextureType> for wgpu::TextureViewDimension {
    fn from(v: SampledTextureType) -> Self {
        match v {
            SampledTextureType::D2 => wgpu::TextureViewDimension::D2,
            SampledTextureType::D2Array => wgpu::TextureViewDimension::D2Array,
            SampledTextureType::D3 => wgpu::TextureViewDimension::D3,
            SampledTextureType::Cube => wgpu::TextureViewDimension::Cube,
        }
    }
}

impl SampledTextureType {
    /// Number of slots this type owns in the bindless table.
    pub const fn max_slots(self) -> usize {
        match self {
            Self::D2 => MAX_2D_TEXTURE_SLOTS,
            Self::D2Array => MAX_2D_ARRAY_TEXTURE_SLOTS,
            Self::D3 => MAX_3D_TEXTURE_SLOTS,
            Self::Cube => MAX_CUBE_TEXTURE_SLOTS,
        }
    }

    /// Infer the natural bindless view type of an asset.
    ///
    /// Returns `None` for `D1`, which has no bindless binding array.
    pub fn for_asset(asset: &TextureAsset) -> Option<Self> {
        match asset.dimension {
            TextureDimension::D1 => None,
            TextureDimension::D3 => Some(Self::D3),
            TextureDimension::D2Array => Some(Self::D2Array),
            TextureDimension::D2 => Some(
                if asset.depth_or_array_slice.is_some_and(|layers| layers.get() > 1) {
                    Self::D2Array
                } else {
                    Self::D2
                },
            ),
        }
    }

    /// Whether `asset` can be viewed as this dimension.
    pub fn is_compatible_with(self, asset: &TextureAsset) -> bool {
        let layers = asset.depth_or_array_slice.map_or(1, |layers| layers.get());
        match self {
            Self::D2 => matches!(asset.dimension, TextureDimension::D2) && layers == 1,
            Self::D2Array => {
                matches!(asset.dimension, TextureDimension::D2 | TextureDimension::D2Array)
            },
            Self::D3 => matches!(asset.dimension, TextureDimension::D3),
            Self::Cube => {
                matches!(asset.dimension, TextureDimension::D2 | TextureDimension::D2Array)
                    && layers == 6
                    && asset.height.is_some_and(|height| height.get() == asset.width.get())
            },
        }
    }
}

/// A slot in one of the bindless sampled-texture tables.
///
/// TODO: generation-based handles. This is a bare slot index plus a type tag,
/// so a freed slot reused by a different texture silently aliases every stale
/// handle (the classic ABA problem). It is currently masked only by the fact
/// that nothing but tests ever frees a slot. Pack `index + generation` into the
/// handle, store a per-slot generation in `SlotTable` that is bumped on
/// removal, and resolve handles through a checked lookup instead of trusting
/// the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampledTextureHandle {
    index: usize,
    view_type: SampledTextureType,
}

impl SampledTextureHandle {
    pub(crate) fn new(index: usize, view_type: SampledTextureType) -> Self {
        Self { index, view_type }
    }

    /// Slot index within the table of [`Self::view_type`].
    pub fn index(self) -> usize { self.index }

    /// The binding array this handle belongs to.
    pub fn view_type(self) -> SampledTextureType { self.view_type }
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
    textures_2d: SlotTable<wgpu::TextureView, TEXTURE_2D_BITFIELD_WORDS>,
    textures_2d_array: SlotTable<wgpu::TextureView, TEXTURE_2D_ARRAY_BITFIELD_WORDS>,
    textures_3d: SlotTable<wgpu::TextureView, TEXTURE_3D_BITFIELD_WORDS>,
    textures_cube: SlotTable<wgpu::TextureView, TEXTURE_CUBE_BITFIELD_WORDS>,
    samplers: SlotTable<wgpu::Sampler, SAMPLER_BITFIELD_WORDS>,
    sampler_by_desc: HashMap<SamplerDescription, SamplerHandle>,

    white_texture: SampledTextureHandle,
    default_bump_texture: SampledTextureHandle,
    default_mrao_texture: SampledTextureHandle,
    default_2d_array_texture: SampledTextureHandle,
    default_3d_texture: SampledTextureHandle,
    default_cube_texture: SampledTextureHandle,
    default_sampler: SamplerHandle,

    bind_group_layout: wgpu::BindGroupLayout,

    // bind group is cached via interior mutability.
    // TODO: an explicit dirty flag checked when the bind group is bound
    // (e.g. in `SceneContext::bind_globals`) removes the interior mutability
    // while keeping the lazy rebuild, and is thread-ready without a mutex.
    cached_bind_group: RefCell<Option<wgpu::BindGroup>>,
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
            samplers: SlotTable::new(),
            sampler_by_desc: HashMap::new(),
            white_texture: SampledTextureHandle::new(0, SampledTextureType::D2),
            default_bump_texture: SampledTextureHandle::new(0, SampledTextureType::D2),
            default_mrao_texture: SampledTextureHandle::new(0, SampledTextureType::D2),
            default_2d_array_texture: SampledTextureHandle::new(0, SampledTextureType::D2Array),
            default_3d_texture: SampledTextureHandle::new(0, SampledTextureType::D3),
            default_cube_texture: SampledTextureHandle::new(0, SampledTextureType::Cube),
            default_sampler: SamplerHandle(0),
            bind_group_layout: device.create_bind_group_layout(&Self::BGLD_BINDLESS),
            cached_bind_group: RefCell::new(None),
        };

        let white_texture = Self::add_placeholder(
            &mut ret,
            device,
            queue,
            "White texture",
            &TextureAsset::from_single_color_texel(
                vec![255u8, 255, 255, 255],
                TextureFormat::Rgba8Unorm,
                TextureDimension::D2,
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
                TextureDimension::D2,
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
                TextureDimension::D2,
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
                TextureDimension::D2Array,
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
                TextureDimension::D3,
            ),
            SampledTextureType::D3,
        );
        ret.default_3d_texture = default_3d_texture;

        // A cube view needs width == height and exactly six layers. The
        // importer stores skybox slices as a 2D array, so this mirrors that
        // layout instead of inventing a cube-specific asset representation.
        let one = NonZero::new(1u32).unwrap();
        let cube_placeholder = TextureAsset {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureDimension::D2,
            width: one,
            height: Some(one),
            depth_or_array_slice: Some(NonZero::new(6u32).unwrap()),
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

    /// The placeholder registered at slot 0 of `view_type`'s table.
    pub fn get_default_texture(&self, view_type: SampledTextureType) -> SampledTextureHandle {
        match view_type {
            SampledTextureType::D2 => self.white_texture,
            SampledTextureType::D2Array => self.default_2d_array_texture,
            SampledTextureType::D3 => self.default_3d_texture,
            SampledTextureType::Cube => self.default_cube_texture,
        }
    }

    /// Register a sampled texture view.
    ///
    /// The bindless resource manager is only supposed to handle read-only
    /// resources. Do not pass views belonging to render targets.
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

    pub fn get_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Build the bind group for the read-only texture/sampler arrays.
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
