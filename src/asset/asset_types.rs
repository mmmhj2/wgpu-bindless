pub mod animation_asset;
pub mod scene_asset;
pub mod static_mesh_asset;
pub mod skin_asset;
pub mod deformable_mesh_asset;
pub mod texture_asset;

use std::{fs::File, io::{Read, Write}, path::Path};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::asset::{
    asset_types::{
        animation_asset::{AnimationAsset, VertexMorphTargetAsset}, deformable_mesh_asset::DeformableMeshAsset, scene_asset::SceneAsset, skin_asset::SkinAsset, static_mesh_asset::StaticMeshAsset, texture_asset::TextureAsset
    }, error::AssetIoError, provenance::ImportProvenance
};

/// Name of the ZIP entry holding the serialized [`AssetMetadata`].
const METADATA_ENTRY: &str = "metadata";
/// Name of the ZIP entry holding the serialized [`AssetPayload`].
const PAYLOAD_ENTRY: &str = "payload";

#[derive(Serialize, Deserialize, Debug)]
pub struct AssetMetadata {
    pub asset_name: String,
    pub asset_file_path: Option<Box<std::path::Path>>,
    /// How this asset was produced. `None` for legacy or hand-built assets,
    /// which the loader always treats as stale.
    #[serde(default)]
    pub provenance: Option<ImportProvenance>
}

impl AssetMetadata {
    pub fn new(asset_name: String, asset_file_path: Option<Box<std::path::Path>>) -> Self {
        Self { asset_name, asset_file_path, provenance: None }
    }

    /// Read only the metadata entry of an on-disk asset container.
    ///
    /// The payload entry is never opened, so this stays cheap regardless of how
    /// large the asset is. Callers that tolerate corrupt or legacy files can
    /// ignore the error.
    pub fn peek(path: &std::path::Path) -> Result<Self, AssetIoError> {
        let file = File::open(path).map_err(|source| AssetIoError::Open { path: path.to_path_buf(), source })?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|source| AssetIoError::Container { path: path.to_path_buf(), source })?;
        read_asset_entry(&mut archive, path, METADATA_ENTRY)
    }
}

/// Declares every concrete asset type, the single place to add a new one.
///
/// Each row generates:
/// - the [`AssetPayload`] variant that is serialized into the container,
/// - the matching [`AssetKind`] variant (same name, so kind and payload can
///   never drift apart),
/// - the `AssetKind::current_schema_version` arm,
/// - the [`ConcreteAssetType`] impl for the Rust type.
///
/// The variant names are serialized and acts as the on-disk identity.
/// Renaming one invalidates every container written by an older build, 
/// which the loader treats as stale and re-imports.
macro_rules! asset_types {
    ($(
        $variant:ident($ty:ty) : $version:expr,
    )*) => {
        /// The deserialized `payload` entry of an asset container.
        ///
        /// This is a serialization detail: consumers read assets through
        /// [`AssetDatabase::get`](crate::asset::asset_database::AssetDatabase::get)
        /// and never match on this enum.
        #[doc(hidden)]
        #[derive(Serialize, Deserialize, Debug)]
        #[non_exhaustive]
        pub enum AssetPayload {
            $($variant($ty),)*
        }

        /// The persisted identity of a concrete asset type.
        ///
        /// Used to stamp provenance and to report kind mismatches. It is
        /// generated from the same table as [`AssetPayload`], so the two
        /// always agree.
        #[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[non_exhaustive]
        pub enum AssetKind {
            $($variant,)*
        }

        impl AssetKind {
            /// Every known kind, in declaration order.
            pub const ALL: &'static [AssetKind] = &[$(Self::$variant,)*];

            /// The schema version currently compiled for this asset kind.
            pub fn current_schema_version(self) -> u32 {
                match self {
                    $(Self::$variant => <$ty as ConcreteAssetType>::SCHEMA_VERSION,)*
                }
            }
        }

        impl AssetPayload {
            /// The concrete kind of asset this payload holds.
            pub(crate) fn kind(&self) -> AssetKind {
                match self {
                    $(Self::$variant(_) => AssetKind::$variant,)*
                }
            }
        }

        $(
            impl ConcreteAssetType for $ty {
                const KIND: AssetKind = AssetKind::$variant;
                const SCHEMA_VERSION: u32 = $version;

                fn from_payload(payload: &AssetPayload) -> Option<&Self> {
                    match payload {
                        AssetPayload::$variant(value) => Some(value),
                        _ => None,
                    }
                }

                fn into_payload(self) -> AssetPayload {
                    AssetPayload::$variant(self)
                }
            }
        )*
    };
}

asset_types! {
    // 2: one column per attribute replaces the interleaved `vp`/`va` pair.
    // 3: remove the `VertexBufferPosition` wrapper struct.
    StaticMesh(StaticMeshAsset) : 3,
    // 2: added `TextureFormat::Rgba16Float`.
    // 3: dimensions moved into `TextureDimension`.
    Texture(TextureAsset) : 3,
    // 2: node arena plus explicit roots.
    Scene(SceneAsset) : 2,
    // 2: Added morph target.
    // 3: `animation: Vec` became `skinning: Option<Vec>`; morph-only meshes
    //    store `None` instead of an empty sentinel stream.
    // 4: the embedded rest pose (`StaticMeshAsset` schema 2) stores one column
    //    per attribute instead of the interleaved `vp`/`va` pair.
    // 5: `skinning` became the plain `(bone indices, bone weights)` column
    //    pair, replacing the `VertexBufferSkinning` wrapper struct.
    // 6: refactor skinning from tuple to new struct.
    DeformableMesh(DeformableMeshAsset) : 6,
    Animation(AnimationAsset) : 1,
    Skin(SkinAsset) : 1,
    VertexMorphTarget(VertexMorphTargetAsset) : 1,
}

pub trait ConcreteAssetType: Serialize + DeserializeOwned + Sized {
    /// The persisted identity of this concrete type.
    const KIND: AssetKind;

    /// Version of this asset type's serialized layout and semantics.
    ///
    /// Bump whenever the layout or meaning of the type changes; every serialized
    /// asset of this kind then becomes stale and is re-imported.
    const SCHEMA_VERSION: u32;

    /// Borrow this type out of a decoded payload.
    #[doc(hidden)]
    fn from_payload(payload: &AssetPayload) -> Option<&Self>;

    /// Wrap this type into the payload that gets serialized.
    #[doc(hidden)]
    fn into_payload(self) -> AssetPayload;
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Asset {
    metadata: AssetMetadata,
    payload: AssetPayload
}

impl Asset {
    pub fn new<T: ConcreteAssetType>(metadata: AssetMetadata, payload: T) -> Self {
        Self { metadata, payload: payload.into_payload() }
    }

    pub fn metadata(&self) -> &AssetMetadata { &self.metadata }
    pub(crate) fn metadata_mut(&mut self) -> &mut AssetMetadata { &mut self.metadata }

    pub fn get_asset_file_path(&self) -> Option<&Path> {
        match &self.metadata.asset_file_path {
            Some(p) => Some(p.as_ref()),
            None => None
        }
    }

    /// The concrete kind of asset this container holds.
    pub(crate) fn kind(&self) -> AssetKind { self.payload.kind() }

    /// Borrow the payload as `T`, or `None` when the kind does not match.
    pub(crate) fn payload_as<T: ConcreteAssetType>(&self) -> Option<&T> {
        T::from_payload(&self.payload)
    }

    /// Serialize the asset into its on-disk ZIP container.
    ///
    /// Metadata and payload are stored as two separate, uncompressed entries so
    /// that metadata can later be read without touching the payload.
    pub fn save_to_disk(&self) -> Result<(), AssetIoError> {
        let disk_path = self.metadata.asset_file_path.as_deref()
            .ok_or_else(|| AssetIoError::MissingFilePath(self.metadata.asset_name.clone()))?;
        write_asset_container(disk_path, self)
    }

    /// Load a full asset from its on-disk ZIP container.
    ///
    /// Callers that must tolerate corrupt or legacy files (e.g. directory
    /// scans) can handle the error themselves.
    pub fn load_from_disk(path: &std::path::Path) -> Result<Self, AssetIoError> {
        read_asset_container(path)
    }
}

/// Write an asset to `path` as a ZIP container with `metadata` / `payload` entries.
fn write_asset_container(path: &std::path::Path, asset: &Asset) -> Result<(), AssetIoError> {
    let file = File::create(path).map_err(|source| AssetIoError::Create { path: path.to_path_buf(), source })?;
    let mut archive = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored);

    let metadata = flexbuffers::to_vec(&asset.metadata)
        .map_err(|source| AssetIoError::Serialize { what: "asset metadata", source })?;
    archive.start_file(METADATA_ENTRY, options)
        .map_err(|source| AssetIoError::Entry { path: path.to_path_buf(), entry: METADATA_ENTRY.to_string(), source })?;
    archive.write_all(&metadata)
        .map_err(|source| AssetIoError::EntryWrite { path: path.to_path_buf(), entry: METADATA_ENTRY, source })?;

    let payload = flexbuffers::to_vec(&asset.payload)
        .map_err(|source| AssetIoError::Serialize { what: "asset payload", source })?;
    archive.start_file(PAYLOAD_ENTRY, options)
        .map_err(|source| AssetIoError::Entry { path: path.to_path_buf(), entry: PAYLOAD_ENTRY.to_string(), source })?;
    archive.write_all(&payload)
        .map_err(|source| AssetIoError::EntryWrite { path: path.to_path_buf(), entry: PAYLOAD_ENTRY, source })?;

    archive.finish()
        .map_err(|source| AssetIoError::Finalize { path: path.to_path_buf(), source })?;
    Ok(())
}

/// Read and deserialize a single named entry from an asset container.
fn read_asset_entry<T: DeserializeOwned>(
    archive: &mut zip::ZipArchive<File>,
    path: &std::path::Path,
    name: &'static str,
) -> Result<T, AssetIoError> {
    let mut entry = archive.by_name(name)
        .map_err(|source| AssetIoError::Entry { path: path.to_path_buf(), entry: name.to_string(), source })?;
    let mut buffer = Vec::new();
    entry.read_to_end(&mut buffer)
        .map_err(|source| AssetIoError::EntryRead { path: path.to_path_buf(), entry: name.to_string(), source })?;
    flexbuffers::from_slice(buffer.as_slice())
        .map_err(|source| AssetIoError::Deserialize { what: name, path: path.to_path_buf(), source })
}

/// Load a full asset from its on-disk ZIP container.
fn read_asset_container(path: &std::path::Path) -> Result<Asset, AssetIoError> {
    let file = File::open(path).map_err(|source| AssetIoError::Open { path: path.to_path_buf(), source })?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|source| AssetIoError::Container { path: path.to_path_buf(), source })?;
    let metadata: AssetMetadata = read_asset_entry(&mut archive, path, METADATA_ENTRY)?;
    let payload: AssetPayload = read_asset_entry(&mut archive, path, PAYLOAD_ENTRY)?;
    Ok(Asset { metadata, payload })
}
