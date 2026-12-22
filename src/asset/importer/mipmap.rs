//! CPU mipmap generation shared by the image importers.
//!
//! Mip levels are generated with the linear filtering model specified for
//! [`vkCmdBlitImage`](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBlitImage.html)
//! with `VK_FILTER_LINEAR`: each destination texel maps to a source coordinate
//! and blends 2 (1D), 4 (2D), or 8 (3D) source texels. sRGB RGB channels are
//! linearized before filtering, alpha stays linear, and 2D array layers are
//! filtered independently. Exact GPU results remain implementation-dependent
//! because of rounding and allowed differences in coordinate generation.
//!
//! TODO: Add the optional true area/box filter.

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
/// Generation uses the [`vkCmdBlitImage`](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBlitImage.html)
/// linear filtering model on the CPU and avoids GPU invocations. For other
/// algorithms (such as gaussian filters), do them manually.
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

/// The two source taps and their linear weights for one destination coordinate.
#[derive(Clone, Copy)]
struct AxisTaps {
    i0: u32,
    i1: u32,
    w0: f32,
    w1: f32,
}

impl AxisTaps {
    fn iter(self) -> [(u32, f32); 2] {
        [(self.i0, self.w0), (self.i1, self.w1)]
    }
}

/// Apply the `vkCmdBlitImage` + `VK_FILTER_LINEAR` coordinate mapping on one axis.
///
/// For a destination texel `coord`, the unnormalized source coordinate is
/// `u = (coord + 0.5) * source / target`. Conventional linear filtering uses
/// `shift = 0.5`, so the first tap is `floor(u - 0.5)` and the fraction is
/// `frac(u - 0.5)`. The arithmetic is kept rational until the weights are
/// converted to `f32`, which avoids off-by-one tap selection at exact integers.
/// 
/// Note: Coordinates are stored as u32. May overflow under extreme conditions.
fn axis_taps(coord: u32, source: u32, target: u32) -> AxisTaps {
    assert!(target > 0 && source >= target);

    let numerator = (2 * coord + 1) * source - target;
    let denominator = 2 * target;
    let i0 = numerator / denominator;
    let alpha = (numerator % denominator) as f32 / denominator as f32;
    let i1 = (i0 + 1).min(source - 1);

    AxisTaps { i0, i1, w0: 1.0 - alpha, w1: alpha }
}

/// Byte offset of one texel inside a tightly packed level.
fn texel_offset(x: u32, y: u32, z: u32, extent: [u32; 3], bytes_per_texel: usize) -> usize {
    ((z as usize * extent[1] as usize + y as usize) * extent[0] as usize + x as usize)
        * bytes_per_texel
}

/// Linearly filter `source` down to `target_extent` using the
/// `vkCmdBlitImage` + `VK_FILTER_LINEAR` sampling model.
///
/// Both regions cover the whole levels. For 2D arrays `source_extent[2]` and
/// `target_extent[2]` are equal, so the layer axis resolves to an identity tap
/// and every layer is filtered independently. For 3D textures the depth axis
/// participates in the trilinear filter just like x and y.
/// 
/// Note: Accumulators are stored as f32 for performance. Might overflow under
/// extreme conditions (e.g. HDR).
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
    let mut accumulator = vec![0.0; layout.channels];

    for z in 0..target_extent[2] {
        let z_taps = axis_taps(z, source_extent[2], target_extent[2]);
        for y in 0..target_extent[1] {
            let y_taps = axis_taps(y, source_extent[1], target_extent[1]);
            for x in 0..target_extent[0] {
                let x_taps = axis_taps(x, source_extent[0], target_extent[0]);

                accumulator.fill(0.0);
                let mut weight_sum = 0.0;
                for (source_x, weight_x) in x_taps.iter() {
                    if weight_x == 0.0 {
                        continue;
                    }
                    for (source_y, weight_y) in y_taps.iter() {
                        if weight_y == 0.0 {
                            continue;
                        }
                        for (source_z, weight_z) in z_taps.iter() {
                            let weight = weight_x * weight_y * weight_z;
                            if weight == 0.0 {
                                continue;
                            }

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
                                    value = srgb_to_linear(value as f32);
                                }
                                *sum += value * weight;
                            }
                            weight_sum += weight;
                        }
                    }
                }

                let offset = texel_offset(x, y, z, target_extent, bytes_per_texel);
                for (channel, sum) in accumulator.iter().enumerate() {
                    let mut value = (*sum / weight_sum) as f32;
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
        .expect("mip generation should succeed")
        {
            TexelData::Mipmapped(levels) => {
                levels.iter().map(|level| level.texels().to_vec()).collect()
            }
            TexelData::Plain(_) => panic!("a texture larger than 1x1 must generate a chain"),
        }
    }

    fn rgba8(pixels: &[[u8; 4]]) -> Vec<u8> {
        pixels.iter().flatten().copied().collect()
    }

    fn u16_bytes(values: impl IntoIterator<Item = u16>) -> Vec<u8> {
        values.into_iter().flat_map(u16::to_ne_bytes).collect()
    }

    fn as_u16s(bytes: &[u8]) -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|bytes| u16::from_ne_bytes([bytes[0], bytes[1]]))
            .collect()
    }

    #[test]
    fn policies_choose_between_plain_and_generated_data() {
        let dimension = TextureDimension::d2(nz(2), nz(2));
        let level0 = rgba8(&[[1, 2, 3, 4]; 4]);

        for policy in [
            ImageMipmapGenerationPolicy::Discard,
            ImageMipmapGenerationPolicy::PassThrough,
        ] {
            match apply_policy(
                policy,
                TextureFormat::Rgba8Unorm,
                dimension,
                level0.clone().into_boxed_slice(),
            )
            .expect("keeping the source data cannot fail")
            {
                TexelData::Plain(texels) => assert_eq!(texels.as_ref(), level0.as_slice()),
                TexelData::Mipmapped(_) => panic!("{policy:?} must not generate a chain"),
            }
        }

        for policy in [
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            ImageMipmapGenerationPolicy::Overwrite,
        ] {
            match apply_policy(
                policy,
                TextureFormat::Rgba8Unorm,
                dimension,
                level0.clone().into_boxed_slice(),
            )
            .expect("generation should succeed")
            {
                TexelData::Mipmapped(levels) => assert_eq!(levels.len(), 2, "2x2 has two levels"),
                TexelData::Plain(_) => panic!("{policy:?} must generate a chain"),
            }
        }

        let single = apply_policy(
            ImageMipmapGenerationPolicy::GenerateIfMissing,
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2(nz(1), nz(1)),
            vec![255u8; 4].into_boxed_slice(),
        )
        .expect("a 1x1 texture needs no generation");

        assert!(matches!(single, TexelData::Plain(_)), "there is nothing to halve");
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
    fn linear_filter_weights_follow_vulkan_blit() {
        // 3 -> 1: u = 1.5, hence floor(u - 0.5) = 1 and alpha = 0: center texel only.
        let levels = generate(TextureFormat::R8Unorm, TextureDimension::d1(nz(3)), vec![255, 0, 0]);
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1], vec![0]);

        // 5 -> 2: dst 0 = 0.25*s0 + 0.75*s1, dst 1 = 0.75*s3 + 0.25*s4; s2 is skipped.
        let levels = generate(
            TextureFormat::R8Unorm,
            TextureDimension::d1(nz(5)),
            vec![0, 40, 80, 120, 160],
        );
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[1], vec![30, 130]);
        assert_eq!(levels[2], vec![80]);

        // 7 -> 3: the middle destination coordinate lands exactly on source texel 3.
        let levels = generate(
            TextureFormat::R8Unorm,
            TextureDimension::d1(nz(7)),
            vec![0, 30, 60, 90, 120, 150, 180],
        );
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[1], vec![20, 90, 160]);
        assert_eq!(levels[2], vec![90]);

        // 9 -> 4: per-axis weights 0.625, 0.875, 0.125, 0.375; source texel 4 is skipped.
        let levels = generate(
            TextureFormat::R8Unorm,
            TextureDimension::d1(nz(9)),
            (0..9).map(|value| value * 8).collect(),
        );
        assert_eq!(levels.len(), 4);
        assert_eq!(levels[1], vec![5, 23, 41, 59]);
        assert_eq!(levels[2], vec![14, 50]);
        assert_eq!(levels[3], vec![32]);
    }

    #[test]
    fn linear_filter_uses_separable_weights_for_2d_and_3d() {
        // 2D 5x3 -> 2x1: the 3 -> 1 y mapping selects only the middle row.
        let mut level0 = vec![0u8; 5 * 3];
        level0[..5].copy_from_slice(&[100, 100, 100, 100, 100]);
        level0[5..10].copy_from_slice(&[0, 40, 80, 120, 160]);
        level0[10..15].copy_from_slice(&[200, 200, 200, 200, 200]);
        let levels = generate(TextureFormat::R8Unorm, TextureDimension::d2(nz(5), nz(3)), level0);
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[1], vec![30, 130]);
        assert_eq!(levels[2], vec![80]);

        // 3D 3x3x3 -> 1x1x1: only the center texel participates in the trilinear filter.
        let mut level0 = vec![255u8; 3 * 3 * 3];
        level0[(1 * 3 + 1) * 3 + 1] = 123;
        let levels = generate(
            TextureFormat::R8Unorm,
            TextureDimension::d3(nz(3), nz(3), nz(3)),
            level0,
        );
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1], vec![123]);
    }

    #[test]
    fn mip_chain_dimensions_shrink_axes_independently() {
        // D1 4 and D2 4x1 both halve width only and produce the same chain.
        let data = vec![0, 40, 80, 120];
        for dimension in [
            TextureDimension::d1(nz(4)),
            TextureDimension::d2(nz(4), nz(1)),
        ] {
            let levels = generate(TextureFormat::R8Unorm, dimension, data.clone());
            assert_eq!(levels.len(), 3, "4 -> 2 -> 1");
            assert_eq!(levels[1], vec![20, 100]);
            assert_eq!(levels[2], vec![60]);
        }

        // D3 4x4x4 -> 2x2x2 -> 1x1x1: depth shrinks with width and height.
        let mut level0 = vec![0u8; 4 * 4 * 4 * 4];
        level0[..4].copy_from_slice(&[255, 0, 0, 0]);
        let levels = generate(
            TextureFormat::Rgba8Unorm,
            TextureDimension::d3(nz(4), nz(4), nz(4)),
            level0,
        );
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[1].len(), 2 * 2 * 2 * 4);
        assert_eq!(levels[1][0], 32, "255 / 8 samples rounds to 32");
        assert_eq!(levels[2].len(), 4);
        assert_eq!(&levels[2][..4], &[4, 0, 0, 0], "32 / 8 samples is 4");
    }

    #[test]
    fn array_layers_are_filtered_independently() {
        let level0 = [vec![0u8; 16], vec![255u8; 16]].concat();
        let levels = generate(
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2_array(nz(2), nz(2), nz(2)),
            level0,
        );

        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1].len(), 8, "1x1 x 2 layers");
        assert_eq!(&levels[1][..4], &[0, 0, 0, 0], "layer 0 must not bleed into layer 1");
        assert_eq!(&levels[1][4..], &[255, 255, 255, 255]);
    }

    #[test]
    fn srgb_filters_in_linear_space_and_keeps_alpha_linear() {
        let level0 = rgba8(&[
            [0, 0, 0, 0],
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 0],
        ]);
        let levels = generate(
            TextureFormat::Rgba8Srgb,
            TextureDimension::d2(nz(2), nz(2)),
            level0,
        );

        // RGB averages to 0.5 in linear space, which re-encodes to sRGB 188.
        // Alpha is linear and averages (0 + 255 + 255 + 0) / 4 to 128.
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[1], vec![188, 188, 188, 128]);
    }

    #[test]
    fn unorm_formats_average_and_round() {
        let levels = generate(
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2(nz(2), nz(2)),
            rgba8(&[
                [0, 0, 0, 255],
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]),
        );
        assert_eq!(levels[1], vec![128, 128, 128, 255], "127.5 rounds up");

        let levels = generate(TextureFormat::R8Unorm, TextureDimension::d2(nz(2), nz(1)), vec![10, 20]);
        assert_eq!(levels[1], vec![15]);

        let levels = generate(
            TextureFormat::Rg8Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            vec![10, 20, 30, 40],
        );
        assert_eq!(levels[1], vec![20, 30]);

        let levels = generate(
            TextureFormat::R16Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            u16_bytes([100, 300]),
        );
        assert_eq!(as_u16s(&levels[1]), vec![200]);

        let levels = generate(
            TextureFormat::Rg16Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            u16_bytes([100, 200, 300, 400]),
        );
        assert_eq!(as_u16s(&levels[1]), vec![200, 300]);

        // 0x0000 and 0xffff average to 0x8000; alpha stays 0xffff.
        let levels = generate(
            TextureFormat::Rgba16Unorm,
            TextureDimension::d2(nz(2), nz(1)),
            u16_bytes([0, 0, 0, u16::MAX, u16::MAX, 0, 0, u16::MAX]),
        );
        assert_eq!(as_u16s(&levels[1]), vec![0x8000, 0, 0, u16::MAX]);
    }
}
