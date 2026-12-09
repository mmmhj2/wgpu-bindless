use crate::{
    asset::{
        asset_types::texture_asset::TextureDimension,
        error::AssetError,
    },
    renderer::resources::{
        bindless::BindlessError,
        bindless_handles::SampledTextureType
    },
};

#[derive(Debug, thiserror::Error)]
pub enum UploadError {
    /// Looking up the asset an upload needs failed (missing or wrong kind).
    #[error(transparent)]
    Asset(#[from] AssetError),

    #[error("texture '{name}': payload is {actual} bytes, but the layout needs {expected}")]
    TexelSize {
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("buffer '{label}' needs {needed} bytes, exceeding max_buffer_size ({limit})")]
    BufferTooLarge {
        label: String,
        needed: u64,
        limit: u64,
    },

    #[error("buffer '{label}' needs {needed} bytes, exceeding max_storage_buffer_binding_size ({limit})")]
    StorageBindingTooLarge {
        label: String,
        needed: u64,
        limit: u64,
    },

    #[error("buffer '{0}' has no data")]
    EmptyBuffer(String),

    #[error("mesh batch has {count} instances, which does not fit in the u32 instance range")]
    TooManyInstances { count: usize },

    #[error("morph target asset '{name}' has {count} targets, but the supported range is 1..={max}")]
    MorphTargetCount {
        name: String,
        count: usize,
        max: usize,
    },

    #[error("mesh '{name}' has {positions} positions, but the {attribute} column has {actual} entries")]
    VertexCountMismatch {
        name: String,
        attribute: &'static str,
        positions: usize,
        actual: usize,
    },

    #[error("skinned mesh '{name}' has {vertices} vertices but {skinning} skinning entries")]
    SkinningCountMismatch {
        name: String,
        vertices: usize,
        skinning: usize,
    },

    #[error("texture '{name}' declares more mip levels than its size allows (mip {level})")]
    MipChainTooLong { name: String, level: u32 },

    #[error("texture '{name}' declares an empty mip chain")]
    EmptyMipChain { name: String },

    #[error("texture '{name}' has dimension {dimension:?}, which has no bindless sampled-texture view")]
    UnsupportedTextureDimension {
        name: String,
        dimension: TextureDimension,
    },

    #[error("texture '{name}' cannot be uploaded as a {view_type:?} bindless sampled texture")]
    IncompatibleTextureView {
        name: String,
        view_type: SampledTextureType,
    },

    #[error(transparent)]
    Bindless(#[from] BindlessError),
}
