use std::num::NonZero;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    Rgba8Unorm,
    Rgba8Srgb,
    Rgba16Unorm,
    Rgba32Float,
    R8Unorm,
    Rg8Unorm,
    R16Unorm,
    Rg16Unorm,
    Rgba16Float
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
pub enum AddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
    ClampToBorder
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
pub enum FilterMode {
    Nearest,
    Linear
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Sampler {
    /// Address mode for u,v,w coordinates
    pub address_mode: (AddressMode, AddressMode, AddressMode),
    /// Filter mode for magnification, minification and mipmap
    pub filter      : (FilterMode, FilterMode, FilterMode)
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            address_mode: (AddressMode::ClampToEdge, AddressMode::ClampToEdge, AddressMode::ClampToEdge),
            filter: (FilterMode::Nearest, FilterMode::Nearest, FilterMode::Nearest)
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
pub enum TextureDimension {
    D1 { width: NonZero<u32> },
    D2 { width: NonZero<u32>, height: NonZero<u32>, array: Option<NonZero<u32>> },
    D3 { width: NonZero<u32>, height: NonZero<u32>, depth: NonZero<u32> }
}

impl TextureDimension {
    /// A 1D texture of `width` texels.
    pub const fn d1(width: NonZero<u32>) -> Self { Self::D1 { width } }

    /// A plain 2D texture.
    pub const fn d2(width: NonZero<u32>, height: NonZero<u32>) -> Self {
        Self::D2 { width, height, array: None }
    }

    /// A 2D array texture with `layers` slices.
    pub const fn d2_array(
        width: NonZero<u32>,
        height: NonZero<u32>,
        layers: NonZero<u32>,
    ) -> Self {
        Self::D2 { width, height, array: Some(layers) }
    }

    /// A 3D (volume) texture.
    pub const fn d3(
        width: NonZero<u32>,
        height: NonZero<u32>,
        depth: NonZero<u32>,
    ) -> Self {
        Self::D3 { width, height, depth }
    }

    /// Width of the texture in texels.
    pub const fn width(&self) -> NonZero<u32> {
        match self {
            Self::D1 { width } | Self::D2 { width, .. } | Self::D3 { width, .. } => *width,
        }
    }

    /// Height of the texture in texels; `None` for a 1D texture.
    pub const fn height(&self) -> Option<NonZero<u32>> {
        match self {
            Self::D1 { .. } => None,
            Self::D2 { height, .. } | Self::D3 { height, .. } => Some(*height),
        }
    }

    /// Array layer count of a 2D array texture, or depth of a 3D texture.
    pub const fn depth_or_array_layers(&self) -> Option<NonZero<u32>> {
        match self {
            Self::D1 { .. } => None,
            Self::D2 { array, .. } => *array,
            Self::D3 { depth, .. } => Some(*depth),
        }
    }

    /// Number of levels of a full mip chain for this dimension.
    /// 
    /// # Example
    /// 
    /// ```
    /// use rust_renderer::asset::asset_types::texture_asset::*;
    /// fn nz(value: u32) -> std::num::NonZero<u32> { std::num::NonZero::new(value).unwrap() }
    /// 
    /// assert_eq!(TextureDimension::d1(nz(8)).max_mip_levels(), 4, "8 -> 4 -> 2 -> 1");
    /// assert_eq!(TextureDimension::d2(nz(4), nz(1)).max_mip_levels(), 3, "4x1 -> 2x1 -> 1x1");
    /// assert_eq!(TextureDimension::d2(nz(5), nz(3)).max_mip_levels(), 3, "the longest axis decides");
    /// assert_eq!(TextureDimension::d2(nz(1), nz(1)).max_mip_levels(), 1, "1x1 has a single level");
    /// assert_eq!(
    ///     TextureDimension::d2_array(nz(4), nz(4), nz(6)).max_mip_levels(),
    ///     3,
    ///     "array layers do not add levels"
    /// );
    /// assert_eq!(TextureDimension::d3(nz(4), nz(4), nz(4)).max_mip_levels(), 3);
    /// assert_eq!(TextureDimension::d3(nz(1), nz(1), nz(8)).max_mip_levels(), 4);
    /// ```
    /// 
    pub const fn max_mip_levels(&self) -> u32 {
        let max_extent = match self {
            Self::D1 { width } => width.get(),
            Self::D2 { width, height, .. } => {
                if width.get() > height.get() { width.get() } else { height.get() }
            }
            Self::D3 { width, height, depth } => {
                let max = if width.get() > height.get() { width.get() } else { height.get() };
                if max > depth.get() { max } else { depth.get() }
            }
        };

        // Quicker `floor(log2(max_extent)) + 1`
        u32::BITS - max_extent.leading_zeros()
    }
}

/// serde_bytes does not support array of arrays of u8, this struct works around it.
#[derive(Serialize, Deserialize, Debug)]
pub struct MipmapLayerData {
    #[serde(with = "serde_bytes")]
    texels: Box<[u8]>
}

impl MipmapLayerData {
    /// Wrap the raw texel bytes of one mip level.
    pub fn new(texels: impl Into<Box<[u8]>>) -> Self {
        Self { texels: texels.into() }
    }

    /// Raw texel bytes of this mip level.
    ///
    /// The renderer needs this to upload the payload; the field stays private so
    /// the invariant (serde_bytes layout) is only enforced here.
    pub fn texels(&self) -> &[u8] { &self.texels }
}

#[derive(Serialize, Deserialize, Debug)]
pub enum TexelData {
    #[serde(with = "serde_bytes")]
    Plain(Box<[u8]>),
    /// For mipmapped textures with block compression, the data is assumed to
    /// be *correctly padded*. Which means that each mipmap level should contain
    /// at least one block of texels.
    Mipmapped(Box<[MipmapLayerData]>)
}

#[derive(Serialize, Deserialize, Debug)]
pub struct TextureAsset {
    pub format: TextureFormat,
    pub dimension: TextureDimension,
    pub sampler: Sampler,
    pub texels: TexelData,
}

impl TextureAsset {
    /// Build a texture asset that holds a single texel.
    ///
    /// This is useful for providing default fallback textures (white, flat
    /// normal, etc.). The sampler defaults to `Sampler::default()`.
    ///
    /// Panic
    /// ---
    /// Panicks if `dimension` does not describe a single texel (`1x1`, `1x1x1`, etc).
    pub fn from_single_color_texel(
        texel: impl Into<Box<[u8]>>,
        format: TextureFormat,
        dimension: TextureDimension
    ) -> Self {
        assert_eq!(dimension.width().get(), 1);
        assert_eq!(dimension.height().map_or(1, NonZero::get), 1);
        assert_eq!(dimension.depth_or_array_layers().map_or(1, NonZero::get), 1);

        Self {
            format,
            dimension,
            sampler: Sampler::default(),
            texels: TexelData::Plain(texel.into()),
        }
    }
}
