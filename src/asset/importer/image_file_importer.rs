use std::{num::NonZero, path::{Path, PathBuf}};

use crate::asset::{
    asset_types::{
        Asset, AssetMetadata,
        texture_asset::{TextureAsset, TextureDimension, TextureFormat},
    },
    error::ImportError,
    importer::{AssetImporter, ColorSpace},
};

use super::mipmap;

/// Generation policy of mipmaps on import.
///
/// Defined in [`super::mipmap`], which also owns the CPU generation; re-exported
/// here because image files are the importer that applies it.
pub use super::mipmap::ImageMipmapGenerationPolicy;

/// Errors produced while importing one or more image files.
#[derive(Debug, thiserror::Error)]
pub enum ImageImportError {
    #[error("cannot open image file '{path}'")]
    Open {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("cannot decode image file '{path}'")]
    Decode {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },

    #[error("unsupported image color type {0:?}")]
    UnsupportedFormat(image::ColorType),

    #[error("image '{0}' has a zero dimension")]
    ZeroDimension(PathBuf),

    #[error("image source path '{0}' has no file name")]
    MissingFileName(PathBuf),

    #[error("image name is not valid UTF-8")]
    NonUtf8Name,

    #[error("an image array importer requires at least one source")]
    EmptyArray,

    #[error("all slices of an image array must share width, height and texel format")]
    SliceMismatch,

    #[error(transparent)]
    Mipmap(#[from] mipmap::MipmapError),
}

/// An image decoded into 4-channel texel data.
///
/// RGB images are expanded to RGBA by the underlying decoder, so the texel
/// format is always one of the 4-channel formats.
/// 
/// Decoding yields a single level, and the mipmap policy decides whether a
/// chain is generated from it (see [`ImageMipmapGenerationPolicy`]).
struct DecodedImage {
    format: TextureFormat,
    width: NonZero<u32>,
    height: NonZero<u32>,
    texels: Box<[u8]>,
}

/// Decode a single image file into texel data.
fn decode_image(path: &Path, color_space: ColorSpace) -> Result<DecodedImage, ImageImportError> {
    let reader = image::ImageReader::open(path)
        .map_err(|source| ImageImportError::Open { path: path.to_path_buf(), source })?;
    let image = reader.decode()
        .map_err(|source| ImageImportError::Decode { path: path.to_path_buf(), source })?;
    let width = image.width();
    let height = image.height();

    let format = match image.color() {
        image::ColorType::Rgb8 | image::ColorType::Rgba8 => match color_space {
            ColorSpace::Srgb => TextureFormat::Rgba8Srgb,
            ColorSpace::Linear => TextureFormat::Rgba8Unorm,
        },
        image::ColorType::Rgb16 | image::ColorType::Rgba16 => TextureFormat::Rgba16Unorm,
        image::ColorType::Rgb32F | image::ColorType::Rgba32F => TextureFormat::Rgba32Float,
        other => return Err(ImageImportError::UnsupportedFormat(other)),
    };

    let texels = match image.color() {
        image::ColorType::Rgb8 | image::ColorType::Rgba8 => image.into_rgba8().into_raw().into_boxed_slice(),
        image::ColorType::Rgb16 | image::ColorType::Rgba16 =>
            bytemuck::cast_slice_box(image.into_rgba16().into_raw().into_boxed_slice()),
        image::ColorType::Rgb32F | image::ColorType::Rgba32F =>
            bytemuck::cast_slice_box(image.into_rgba32f().into_raw().into_boxed_slice()),
        other => return Err(ImageImportError::UnsupportedFormat(other)),
    };

    log::info!("Decoded image {} ({}x{}), format {:?}, texel size {}", path.to_string_lossy(), width, height, format, texels.len());

    Ok(DecodedImage {
        format,
        width: width.try_into().map_err(|_| ImageImportError::ZeroDimension(path.to_path_buf()))?,
        height: height.try_into().map_err(|_| ImageImportError::ZeroDimension(path.to_path_buf()))?,
        texels,
    })
}

/// Derive the asset name from a source path.
///
/// The extension is stripped, e.g. `resource/skybox/back.jpg` -> `back`.
fn asset_name_from_path(path: &Path) -> Result<String, ImageImportError> {
    path.with_extension("").file_name()
        .ok_or_else(|| ImageImportError::MissingFileName(path.to_path_buf()))?
        .to_str()
        .ok_or(ImageImportError::NonUtf8Name)
        .map(str::to_string)
}

fn insert_texture_asset(
    context: &mut super::ImporterContext,
    asset_name: String,
    asset_file_path: Box<Path>,
    texture: TextureAsset,
) {
    context.queue(Asset::new(
        AssetMetadata::new(asset_name, Some(asset_file_path)),
        texture,
    ));
}

/// Import a single image file into a `TextureAsset`.
pub struct ImageFileImporter {
    source: Box<Path>,
    color_space: ColorSpace,
    mipmap_policy: ImageMipmapGenerationPolicy,
}

impl ImageFileImporter {
    /// Import with the default mipmap policy ([`ImageMipmapGenerationPolicy::GenerateIfMissing`]).
    pub fn new(source: impl AsRef<Path>, color_space: ColorSpace) -> Self {
        Self::with_mipmap_policy(source, color_space, ImageMipmapGenerationPolicy::default())
    }

    /// Import with an explicit mipmap policy.
    pub fn with_mipmap_policy(
        source: impl AsRef<Path>,
        color_space: ColorSpace,
        mipmap_policy: ImageMipmapGenerationPolicy,
    ) -> Self {
        Self { source: source.as_ref().into(), color_space, mipmap_policy }
    }
}

impl AssetImporter for ImageFileImporter {
    const IMPORTER_ID: &'static str = "image_file";
    /// 3: generates the mip chain selected by the mipmap policy.
    /// 4: generates the mip chain with the Vulkan linear blit filtering model.
    const IMPORTER_VERSION: u32 = 4;

    fn import(self, context: &mut super::ImporterContext) -> Result<(), ImportError> {
        context.record_source(&self.source);
        let image = decode_image(&self.source, self.color_space)?;
        let asset_name = asset_name_from_path(&self.source)?;
        let asset_file_path = self.source.with_added_extension("asset").into_boxed_path();

        let format = image.format;
        let dimension = TextureDimension::d2(image.width, image.height);
        let texels = mipmap::apply_policy(self.mipmap_policy, format, dimension, image.texels)?;

        insert_texture_asset(
            context,
            asset_name,
            asset_file_path,
            TextureAsset {
                format,
                dimension,
                sampler: Default::default(),
                texels,
            },
        );

        Ok(())
    }
}

/// Import a collection of images as a 2D texture array (e.g. a cubemap).
///
/// All slices must share the same dimensions and texel format.
pub struct ImageArrayImporter {
    /// Optional name of the resulting texture asset.
    /// If `None`, the name is derived from the first source path.
    name: Option<String>,
    sources: Vec<Box<Path>>,
    color_space: ColorSpace,
    mipmap_policy: ImageMipmapGenerationPolicy,
}

impl ImageArrayImporter {
    /// Import with the default mipmap policy ([`ImageMipmapGenerationPolicy::GenerateIfMissing`]).
    pub fn new<P: AsRef<Path>>(
        name: Option<String>,
        sources: impl IntoIterator<Item = P>,
        color_space: ColorSpace,
    ) -> Self {
        Self::with_mipmap_policy(name, sources, color_space, ImageMipmapGenerationPolicy::default())
    }

    /// Import with an explicit mipmap policy.
    pub fn with_mipmap_policy<P: AsRef<Path>>(
        name: Option<String>,
        sources: impl IntoIterator<Item = P>,
        color_space: ColorSpace,
        mipmap_policy: ImageMipmapGenerationPolicy,
    ) -> Self {
        Self {
            name,
            sources: sources.into_iter().map(|source| source.as_ref().into()).collect(),
            color_space,
            mipmap_policy,
        }
    }
}

impl AssetImporter for ImageArrayImporter {
    const IMPORTER_ID: &'static str = "image_array";
    /// 3: generates the mip chain selected by the mipmap policy.
    /// 4: generates the mip chain with the Vulkan linear blit filtering model.
    const IMPORTER_VERSION: u32 = 4;

    fn import(self, context: &mut super::ImporterContext) -> Result<(), ImportError> {
        if self.sources.is_empty() {
            return Err(Box::new(ImageImportError::EmptyArray));
        }

        for source in &self.sources {
            context.record_source(source);
        }

        let decoded: Vec<DecodedImage> = self.sources.iter()
            .map(|source| decode_image(source, self.color_space))
            .collect::<Result<_, _>>()?;

        let format = decoded[0].format;
        let width = decoded[0].width;
        let height = decoded[0].height;
        for image in &decoded {
            if image.width != width || image.height != height || image.format != format {
                return Err(Box::new(ImageImportError::SliceMismatch));
            }
        }

        let slice_count = NonZero::new(decoded.len() as u32)
            .ok_or(ImageImportError::EmptyArray)?;
        let mut texels: Vec<u8> = Vec::new();
        for image in decoded {
            texels.extend_from_slice(&image.texels);
        }

        let asset_name = match self.name {
            Some(name) => name,
            None => format!("{}.array", asset_name_from_path(&self.sources[0])?),
        };
        let asset_file_path = self.sources[0].with_file_name(&asset_name).with_added_extension("asset").into_boxed_path();

        let dimension = TextureDimension::d2_array(width, height, slice_count);
        let texels = mipmap::apply_policy(self.mipmap_policy, format, dimension, texels.into_boxed_slice())?;

        insert_texture_asset(
            context,
            asset_name,
            asset_file_path,
            TextureAsset {
                format,
                dimension,
                sampler: Default::default(),
                texels,
            },
        );

        Ok(())
    }
}
