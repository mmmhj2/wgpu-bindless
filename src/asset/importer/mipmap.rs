//! CPU mipmap generation shared by the image importers.
//!
//! Mip levels are produced at import time so assets stay self-contained: the
//! renderer uploads every level it finds in [`TexelData`] without a separate
//! downsampling pass. Generation is a plain area-average (box) filter on the
//! CPU; no GPU invocation is involved, and no resampling kernel is
//! configurable (see [`ImageMipmapGenerationPolicy`] for what is selected).
//!
//! Filtering rules:
//! - sRGB textures are filtered in linear space: their RGB channels are
//!   linearized before averaging and encoded back afterwards, matching what
//!   hardware sRGB filtering does. Alpha always averages linearly.
//! - Unorm channels clamp to `[0, 1]` and round; float channels keep their
//!   range so HDR data survives.
//! - A 2D array filters every layer independently and keeps its layer count.
//!   A 3D texture also halves its depth.
//! - Odd dimensions use an area footprint: for 3 -> 1 every source texel is
//!   covered, while a naive 2x2 box with clamped edges would drop the last
//!   row / column.

use std::num::NonZero;

use serde::{Deserialize, Serialize};

use crate::asset::asset_types::texture_asset::{
    MipmapLayerData, TexelData, TextureDimension, TextureFormat,
};

/// Generation policy of mipmaps on import.
///
/// Some image files might support mipmap levels (e.g. KTX). Currently the image
/// decoders only produce the first level: [`PassThrough`] therefore behaves
/// like [`Discard`], and [`Overwrite`] generates from level 0 exactly like
/// [`GenerateIfMissing`].
///
/// Generation uses a classical CPU area filter and avoids GPU invocations. For
/// other algorithms (such as gaussian filters), do them manually.
///
/// [`PassThrough`]: Self::PassThrough
/// [`Discard`]: Self::Discard
/// [`Overwrite`]: Self::Overwrite
/// [`GenerateIfMissing`]: Self::GenerateIfMissing
#[derive(Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ImageMipmapGenerationPolicy {
    /// Discard mipmap levels in the image file (if exist), and import the first
    /// level only.
    Discard,
    /// Pass in mipmap levels in the image file as-is.
    PassThrough,
    /// Generate all applicable mipmap levels if the image file does not have
    /// them, or pass in as-is if they already present.
    #[default]
    GenerateIfMissing,
    /// Generate all mipmap levels and overwrite miplevels present in the file.
    Overwrite,
}

impl ImageMipmapGenerationPolicy {
    /// Whether this policy asks for a generated chain.
    ///
    /// Only [`Self::GenerateIfMissing`] and [`Self::Overwrite`] do; the other
    /// policies keep whatever the source provided.
    pub fn generates(self) -> bool {
        matches!(self, Self::GenerateIfMissing | Self::Overwrite)
    }
}

/// Errors produced while generating a mip chain.
#[derive(Debug, thiserror::Error)]
pub enum MipmapError {
    /// The level-0 payload does not match the declared dimension and format.
    #[error("texture payload is {actual} bytes, but {width}x{height}x{layers} {format:?} needs {expected}")]
    TexelSize {
        format: TextureFormat,
        width: u32,
        height: u32,
        layers: u32,
        expected: u64,
        actual: usize,
    },
}

/// Apply `policy` to the decoded level-0 texels of one texture.
///
/// The returned [`TexelData`] is either the untouched level 0 or a full mip
/// chain beginning with it. A texture whose dimension allows only one level
/// always stays [`TexelData::Plain`], even when the policy asks for generation.
///
/// TODO: Future decoders that expose multiple levels should extend this entry
/// point instead of bypassing it.
pub fn apply_policy(
    policy: ImageMipmapGenerationPolicy,
    format: TextureFormat,
    dimension: TextureDimension,
    level0: Box<[u8]>,
) -> Result<TexelData, MipmapError> {
    if !policy.generates() || dimension.max_mip_levels() == 1 {
        return Ok(TexelData::Plain(level0));
    }

    generate_chain(format, dimension, level0)
}

/// Build the full mip chain of `dimension`, starting with `level0`.
fn generate_chain(
    format: TextureFormat,
    dimension: TextureDimension,
    level0: Box<[u8]>,
) -> Result<TexelData, MipmapError> {
    let layout = FormatLayout::of(format);
    let base_extent = extent_of(dimension);
    let shrink_depth = matches!(dimension, TextureDimension::D3 { .. });

    let expected = base_extent[0] as u64
        * base_extent[1] as u64
        * base_extent[2] as u64
        * layout.bytes_per_texel() as u64;
    if expected != level0.len() as u64 {
        return Err(MipmapError::TexelSize {
            format,
            width: base_extent[0],
            height: base_extent[1],
            layers: base_extent[2],
            expected,
            actual: level0.len(),
        });
    }

    let level_count = dimension.max_mip_levels() as usize;
    let mut levels: Vec<MipmapLayerData> = Vec::with_capacity(level_count);
    levels.push(MipmapLayerData::new(level0));

    let mut source_extent = base_extent;
    for _ in 1..level_count {
        let target_extent = halved_extent(source_extent, shrink_depth);
        let source = levels[levels.len() - 1].texels();
        let target = downsample(layout, source, source_extent, target_extent);
        source_extent = target_extent;
        levels.push(MipmapLayerData::new(target));
    }

    Ok(TexelData::Mipmapped(levels.into_boxed_slice()))
}

/// How the channels of one [`TextureFormat`] are laid out in memory.
#[derive(Clone, Copy)]
struct FormatLayout {
    channels: usize,
    kind: ChannelKind,
    /// Whether the RGB channels are sRGB-encoded and must be linearized before
    /// filtering. Alpha is always linear.
    srgb: bool,
}

impl FormatLayout {
    fn of(format: TextureFormat) -> Self {
        use ChannelKind::{Float16, Float32, Unorm16, Unorm8};

        let (channels, kind, srgb) = match format {
            TextureFormat::Rgba8Unorm => (4, Unorm8, false),
            TextureFormat::Rgba8Srgb => (4, Unorm8, true),
            TextureFormat::Rgba16Unorm => (4, Unorm16, false),
            TextureFormat::Rgba32Float => (4, Float32, false),
            TextureFormat::R8Unorm => (1, Unorm8, false),
            TextureFormat::Rg8Unorm => (2, Unorm8, false),
            TextureFormat::R16Unorm => (1, Unorm16, false),
            TextureFormat::Rg16Unorm => (2, Unorm16, false),
            TextureFormat::Rgba16Float => (4, Float16, false),
        };

        Self { channels, kind, srgb }
    }

    fn bytes_per_texel(self) -> usize {
        self.channels * self.kind.bytes()
    }
}

/// Storage type of one texture channel.
#[derive(Clone, Copy)]
enum ChannelKind {
    Unorm8,
    Unorm16,
    Float16,
    Float32,
}

impl ChannelKind {
    fn bytes(self) -> usize {
        match self {
            Self::Unorm8 => 1,
            Self::Unorm16 | Self::Float16 => 2,
            Self::Float32 => 4,
        }
    }

    fn decode(self, texels: &[u8], offset: usize) -> f32 {
        match self {
            Self::Unorm8 => texels[offset] as f32 / u8::MAX as f32,
            Self::Unorm16 => {
                let value = u16::from_ne_bytes([texels[offset], texels[offset + 1]]);
                value as f32 / u16::MAX as f32
            }
            Self::Float16 => {
                let bits = u16::from_ne_bytes([texels[offset], texels[offset + 1]]);
                half::f16::from_bits(bits).to_f32()
            }
            Self::Float32 => {
                let value = [
                    texels[offset],
                    texels[offset + 1],
                    texels[offset + 2],
                    texels[offset + 3],
                ];
                f32::from_ne_bytes(value)
            }
        }
    }

    fn encode(self, texels: &mut [u8], offset: usize, value: f32) {
        match self {
            Self::Unorm8 => {
                texels[offset] = (value.clamp(0.0, 1.0) * u8::MAX as f32).round() as u8;
            }
            Self::Unorm16 => {
                let encoded = (value.clamp(0.0, 1.0) * u16::MAX as f32).round() as u16;
                texels[offset..offset + 2].copy_from_slice(&encoded.to_ne_bytes());
            }
            Self::Float16 => {
                let encoded = half::f16::from_f32(value).to_bits();
                texels[offset..offset + 2].copy_from_slice(&encoded.to_ne_bytes());
            }
            Self::Float32 => {
                texels[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
            }
        }
    }
}

/// Decode one sRGB-encoded channel value to linear space.
/// 
/// TODO: Use a better library instead of rewritting the wheel.
fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Encode one linear channel value back to sRGB space.
fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// Extent of a texture level as `[width, height, depth_or_layers]`.
fn extent_of(dimension: TextureDimension) -> [u32; 3] {
    [
        dimension.width().get(),
        dimension.height().map_or(1, NonZero::get),
        dimension.depth_or_array_layers().map_or(1, NonZero::get),
    ]
}

/// Extent of the next mip level; every axis shrinks towards 1.
fn halved_extent(extent: [u32; 3], shrink_depth: bool) -> [u32; 3] {
    let depth = if shrink_depth { (extent[2] >> 1).max(1) } else { extent[2] };
    [
        (extent[0] >> 1).max(1),
        (extent[1] >> 1).max(1),
        depth,
    ]
}

/// Source range `[start, end)` that one target texel covers on one axis.
///
/// The range is the exact area footprint, so shrinking an odd extent still
/// visits every source texel.
fn footprint(coord: u32, source: u32, target: u32) -> (u32, u32) {
    let start = (coord as u64 * source as u64 / target as u64) as u32;
    let end = (((coord as u64 + 1) * source as u64 + target as u64 - 1) / target as u64) as u32;
    (start, end.max(start + 1).min(source))
}

/// Byte offset of one texel inside a tightly packed level.
fn texel_offset(x: u32, y: u32, z: u32, extent: [u32; 3], bytes_per_texel: usize) -> usize {
    ((z as usize * extent[1] as usize + y as usize) * extent[0] as usize + x as usize)
        * bytes_per_texel
}

/// Area-average `source` down to `target_extent`.
/// 
/// TODO: find a better solution rather than doing all these manually.
fn downsample(
    layout: FormatLayout,
    source: &[u8],
    source_extent: [u32; 3],
    target_extent: [u32; 3],
) -> Box<[u8]> {
    let bytes_per_texel = layout.bytes_per_texel();
    let target_len = target_extent[0] as usize
        * target_extent[1] as usize
        * target_extent[2] as usize
        * bytes_per_texel;
    let mut target = vec![0u8; target_len];
    let mut accumulator = vec![0f32; layout.channels];

    for z in 0..target_extent[2] {
        let (z_start, z_end) = footprint(z, source_extent[2], target_extent[2]);
        for y in 0..target_extent[1] {
            let (y_start, y_end) = footprint(y, source_extent[1], target_extent[1]);
            for x in 0..target_extent[0] {
                let (x_start, x_end) = footprint(x, source_extent[0], target_extent[0]);

                accumulator.fill(0.0);
                let mut samples = 0u32;
                for source_z in z_start..z_end {
                    for source_y in y_start..y_end {
                        for source_x in x_start..x_end {
                            let offset = texel_offset(
                                source_x,
                                source_y,
                                source_z,
                                source_extent,
                                bytes_per_texel,
                            );
                            for (channel, sum) in accumulator.iter_mut().enumerate() {
                                let channel_offset = offset + channel * layout.kind.bytes();
                                let mut value = layout.kind.decode(source, channel_offset);
                                if layout.srgb && channel < 3 {
                                    value = srgb_to_linear(value);
                                }
                                *sum += value;
                            }
                            samples += 1;
                        }
                    }
                }

                let divisor = samples as f32;
                let offset = texel_offset(x, y, z, target_extent, bytes_per_texel);
                for (channel, sum) in accumulator.iter().enumerate() {
                    let mut value = *sum / divisor;
                    if layout.srgb && channel < 3 {
                        value = linear_to_srgb(value);
                    }
                    layout.kind.encode(&mut target, offset + channel * layout.kind.bytes(), value);
                }
            }
        }
    }

    target.into_boxed_slice()
}

#[cfg(test)]
mod test {
    use super::*;

    fn nz(value: u32) -> NonZero<u32> {
        NonZero::new(value).expect("test dimensions must be non-zero")
    }

    /// Generate a chain and return every level's texel bytes.
    fn generate(
        format: TextureFormat,
        dimension: TextureDimension,
        level0: Vec<u8>,
    ) -> Vec<Vec<u8>> {
        match apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            format,
            dimension,
            level0.into_boxed_slice(),
        )
        .expect("mip generation should succeed") {
            TexelData::Mipmapped(levels) => {
                levels.iter().map(|level| level.texels().to_vec()).collect()
            }
            TexelData::Plain(_) => panic!("a texture larger than 1x1 must generate a chain"),
        }
    }

    fn rgba8(pixels: &[[u8; 4]]) -> Vec<u8> {
        pixels.iter().flatten().copied().collect()
    }

    #[test]
    fn policies_choose_between_plain_and_generated_data() {
        let dimension = TextureDimension::d2(nz(2), nz(2));
        let level0 = rgba8(&[[1, 2, 3, 4]; 4]);

        for policy in [
            ImageMipmapGenerationPolicy::Discard,
            ImageMipmapGenerationPolicy::PassThrough,
        ] {
            match apply_policy(policy, TextureFormat::Rgba8Unorm, dimension, level0.clone().into_boxed_slice())
                .expect("keeping the source data cannot fail") {
                TexelData::Plain(texels) => assert_eq!(texels.as_ref(), level0.as_slice()),
                TexelData::Mipmapped(_) => panic!("{policy:?} must not generate a chain"),
            }
        }

        for policy in [
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            ImageMipmapGenerationPolicy::Overwrite,
        ] {
            match apply_policy(policy, TextureFormat::Rgba8Unorm, dimension, level0.clone().into_boxed_slice())
                .expect("generation should succeed") {
                TexelData::Mipmapped(levels) => assert_eq!(levels.len(), 2, "2x2 has two levels"),
                TexelData::Plain(_) => panic!("{policy:?} must generate a chain"),
            }
        }
    }

    #[test]
    fn single_texel_textures_stay_plain() {
        let texels = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2(nz(1), nz(1)),
            vec![255u8; 4].into_boxed_slice(),
        )
        .expect("a 1x1 texture needs no generation");

        assert!(matches!(texels, TexelData::Plain(_)), "there is nothing to halve");
    }

    #[test]
    fn mismatched_level_zero_length_is_an_error() {
        let error = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2(nz(4), nz(4)),
            vec![0u8; 3].into_boxed_slice(),
        )
        .expect_err("a short payload must be rejected");

        assert!(matches!(error, MipmapError::TexelSize { expected: 64, actual: 3, .. }));
    }

    #[test]
    fn averages_rgba8_blocks() {
        let level0 = rgba8(&[
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 255],
        ]);
        let levels = generate(TextureFormat::Rgba8Unorm, TextureDimension::d2(nz(2), nz(2)), level0);

        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1], vec![128, 128, 128, 255], "127.5 rounds up");
    }

    #[test]
    fn srgb_filters_in_linear_space() {
        let level0 = rgba8(&[
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 255],
        ]);
        let levels = generate(TextureFormat::Rgba8Srgb, TextureDimension::d2(nz(2), nz(2)), level0);

        // Halfway in linear space encodes to 188 in sRGB, not to 128.
        assert_eq!(levels[1], vec![188, 188, 188, 255]);
    }

    #[test]
    fn odd_dimensions_cover_every_source_texel() {
        // 3x3 with a ramp on red: a dropped edge would change the mean.
        let pixels: Vec<[u8; 4]> = (0..9).map(|i| [(i * 10) as u8, 0, 0, 255]).collect();
        let levels = generate(
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2(nz(3), nz(3)),
            rgba8(&pixels),
        );

        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1], vec![40, 0, 0, 255], "the mean of 0..80 is 40");
        assert_eq!(levels[1].len(), 4);
    }

    #[test]
    fn single_row_textures_halve_along_width_only() {
        let level0 = rgba8(&[[10, 0, 0, 255], [20, 0, 0, 255], [30, 0, 0, 255], [40, 0, 0, 255]]);
        let levels = generate(TextureFormat::Rgba8Unorm, TextureDimension::d2(nz(4), nz(1)), level0);

        assert_eq!(levels.len(), 3, "4x1 -> 2x1 -> 1x1");
        assert_eq!(levels[1], rgba8(&[[15, 0, 0, 255], [35, 0, 0, 255]]));
        assert_eq!(levels[2], rgba8(&[[25, 0, 0, 255]]));
    }

    #[test]
    fn array_layers_are_filtered_independently() {
        let level0 = [vec![0u8; 16], vec![255u8; 16]].concat();
        let dimension = TextureDimension::d2_array(nz(2), nz(2), nz(2));
        let levels = generate(TextureFormat::Rgba8Unorm, dimension, level0);

        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1].len(), 8, "1x1 x 2 layers");
        assert_eq!(&levels[1][..4], &[0, 0, 0, 0], "layer 0 must not bleed into layer 1");
        assert_eq!(&levels[1][4..], &[255, 255, 255, 255]);
    }

    #[test]
    fn volume_textures_halve_their_depth() {
        let mut level0 = vec![0u8; 4 * 4 * 4 * 4];
        level0[..4].copy_from_slice(&[255, 0, 0, 0]);
        let dimension = TextureDimension::d3(nz(4), nz(4), nz(4));
        let levels = generate(TextureFormat::Rgba8Unorm, dimension, level0);

        assert_eq!(levels.len(), 3);
        assert_eq!(levels[1].len(), 2 * 2 * 2 * 4, "depth halves as well");
        assert_eq!(levels[1][0], 32, "255 / 8 samples rounds to 32");
        assert_eq!(levels[2].len(), 4);
    }

    #[test]
    fn one_dimensional_textures_shrink_along_width() {
        let level0 = rgba8(&[[0, 0, 0, 0], [255, 0, 0, 0], [0, 0, 0, 0], [255, 0, 0, 0]]);
        let levels = generate(TextureFormat::Rgba8Unorm, TextureDimension::d1(nz(4)), level0);

        assert_eq!(levels.len(), 3);
        assert_eq!(levels[1].len(), 2 * 4);
        assert_eq!(levels[2], vec![128, 0, 0, 0]);
    }

    #[test]
    fn unorm16_rounds_to_the_full_range() {
        let mut level0 = Vec::new();
        for value in [0u16, u16::MAX] {
            for channel in [value, 0, 0, u16::MAX] {
                level0.extend_from_slice(&channel.to_ne_bytes());
            }
        }
        let levels = generate(TextureFormat::Rgba16Unorm, TextureDimension::d2(nz(2), nz(1)), level0);

        let red = u16::from_ne_bytes([levels[1][0], levels[1][1]]);
        assert_eq!(red, 0x8000, "32767.5 rounds to 32768");
    }

    #[test]
    fn float16_preserves_its_range() {
        let mut level0 = Vec::new();
        for value in [0.25f32, 0.75] {
            for channel in [value, 0.0, 0.0, 1.0] {
                level0.extend_from_slice(&half::f16::from_f32(channel).to_bits().to_ne_bytes());
            }
        }
        let levels = generate(TextureFormat::Rgba16Float, TextureDimension::d2(nz(2), nz(1)), level0);

        let red = half::f16::from_bits(u16::from_ne_bytes([levels[1][0], levels[1][1]])).to_f32();
        assert!((red - 0.5).abs() < 1e-6);
    }

    #[test]
    fn float32_hdr_values_are_not_clamped() {
        let mut level0 = Vec::new();
        for value in [2.0f32, 4.0] {
            for channel in [value, 0.0, 0.0, 1.0] {
                level0.extend_from_slice(&channel.to_ne_bytes());
            }
        }
        let levels = generate(TextureFormat::Rgba32Float, TextureDimension::d2(nz(2), nz(1)), level0);

        let red = f32::from_ne_bytes([levels[1][0], levels[1][1], levels[1][2], levels[1][3]]);
        assert_eq!(red, 3.0);
    }

    #[test]
    fn single_and_double_channel_formats_average_their_channels() {
        let r8 = generate(
            TextureFormat::R8Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            vec![10, 20],
        );
        assert_eq!(r8[1], vec![15]);

        let rg8 = generate(
            TextureFormat::Rg8Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            vec![10, 20, 30, 40],
        );
        assert_eq!(rg8[1], vec![20, 30]);

        let r16 = generate(
            TextureFormat::R16Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            [100u16, 300].iter().flat_map(|v| v.to_ne_bytes()).collect(),
        );
        let value = u16::from_ne_bytes([r16[1][0], r16[1][1]]);
        assert_eq!(value, 200);

        let rg16 = generate(
            TextureFormat::Rg16Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            [100u16, 200, 300, 400].iter().flat_map(|v| v.to_ne_bytes()).collect(),
        );
        let values: Vec<u16> = rg16[1]
            .chunks_exact(2)
            .map(|bytes| u16::from_ne_bytes([bytes[0], bytes[1]]))
            .collect();
        assert_eq!(values, vec![200, 300]);
    }
}
