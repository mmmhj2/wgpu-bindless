use std::num::NonZero;

use crate::asset::asset_types::texture_asset::{TextureAsset, TextureDimension};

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

impl TryFrom<TextureDimension> for SampledTextureType {
    type Error = ();

    /// Converts [`TextureDimension`] from *assets* to [`SampledTextureType`].
    /// 
    /// **Note:** handles texture assets only. For render targets you might
    /// want to do the conversion yourself.
    fn try_from(v: TextureDimension) -> Result<Self, Self::Error> {
        match v {
            TextureDimension::D1 { .. } => Err(()),
            TextureDimension::D2 { array: Some(_), .. } => Ok(Self::D2Array),
            TextureDimension::D2 { array: None, .. } => Ok(Self::D2),
            TextureDimension::D3 { .. } => Ok(Self::D3),
        }
    }
}

impl SampledTextureType {
    /// Infer the natural bindless view type of an asset.
    ///
    /// `D2 { array: Some(..) }` is a 2D array, `D2 { array: None }` is a plain
    /// 2D texture. Returns `None` for `D1`, which has no bindless binding array.
    /// 
    /// Never returns Cube view, in which case you should manually create it.
    /// 
    /// # Example
    /// 
    /// ```
    /// use std::num::NonZero;
    ///
    /// use rust_renderer::asset::asset_types::texture_asset::{
    ///     TexelData, TextureAsset, TextureDimension, TextureFormat,
    /// };
    /// use rust_renderer::renderer::resources::bindless_handles::SampledTextureType;
    ///
    /// fn asset(dimension: TextureDimension) -> TextureAsset {
    ///     TextureAsset {
    ///         format: TextureFormat::Rgba8Unorm,
    ///         dimension,
    ///         sampler: Default::default(),
    ///         texels: TexelData::Plain(vec![0u8; 4].into_boxed_slice()),
    ///     }
    /// }
    ///
    /// let one = NonZero::new(1u32).unwrap();
    /// let six = NonZero::new(6u32).unwrap();
    ///
    /// // A plain 2D texture maps to the 2D table.
    /// assert_eq!(
    ///     SampledTextureType::for_asset(&asset(TextureDimension::d2(one, one))),
    ///     Some(SampledTextureType::D2)
    /// );
    /// // An array layer count above one maps to the 2D-array table.
    /// assert_eq!(
    ///     SampledTextureType::for_asset(&asset(TextureDimension::d2_array(one, one, six))),
    ///     Some(SampledTextureType::D2Array)
    /// );
    /// // A depth extent maps to the 3D table.
    /// assert_eq!(
    ///     SampledTextureType::for_asset(&asset(TextureDimension::d3(one, one, six))),
    ///     Some(SampledTextureType::D3)
    /// );
    /// // 1D textures have no bindless binding array.
    /// assert_eq!(
    ///     SampledTextureType::for_asset(&asset(TextureDimension::d1(one))),
    ///     None
    /// );
    /// ```
    /// 
    pub fn for_asset(asset: &TextureAsset) -> Option<Self> {
        asset.dimension.try_into().ok()
    }

    /// Whether `asset` can be viewed as this dimension.
    pub fn is_compatible_with(self, asset: &TextureAsset) -> bool {
        match (self, asset.dimension) {
            (Self::D2, TextureDimension::D2 { array, .. }) => {
                array.map_or(1, NonZero::get) == 1
            },
            (Self::D2Array, TextureDimension::D2 { .. }) => true,
            (Self::D3, TextureDimension::D3 { .. }) => true,
            (Self::Cube, TextureDimension::D2 { width, height, array }) => {
                array.is_some_and(|layers| layers.get() == 6) && width == height
            },
            _ => false,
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
pub struct ShadowmapTextureHandle {
    index: usize
}

impl ShadowmapTextureHandle {
    pub(crate) fn new(index: usize) -> Self {
        Self { index }
    }

    /// Slot index within the table of [`Self::view_type`].
    pub fn index(self) -> usize { self.index }
}


#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerHandle(u32);

impl SamplerHandle {
    pub fn index(self) -> usize { self.0 as usize }
    pub(crate) fn new(index: usize) -> Self { Self(index as u32) }
}

/// Reserved for future bindless SSBO support.
///
/// No storage buffer binding is part of the bindless layout yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StorageBufferHandle {
    _private: (),
}
