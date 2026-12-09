//! The read side of the asset pipeline: a frozen, typed database.
//!
//! Assets are registered by [`AssetLoader`](crate::asset::asset_loader::AssetLoader)
//! and never mutated afterwards, so reads need no lock. Any number of threads may
//! hold `&AssetDatabase`, and every lookup hands out an owned [`AssetRef`] backed
//! by an [`Arc`].

use std::{
    collections::HashMap,
    ops::Deref,
    path::Path,
    sync::Arc,
};

use crate::asset::{
    asset_types::{Asset, AssetKind, AssetMetadata, ConcreteAssetType},
    error::AssetError,
};

/// Every registered asset, keyed by name, in its immutable final form.
///
/// The database only grows during loading, and is read-only for rendering.
#[derive(Default)]
pub struct AssetDatabase {
    assets: HashMap<String, Arc<Asset>>,
}

impl AssetDatabase {
    /// Look up one asset by name and borrow its payload as `T`.
    ///
    /// Fails with [`AssetError::Missing`] when no asset carries that name, and
    /// with [`AssetError::WrongKind`] when it holds another concrete type.
    pub fn get<T: ConcreteAssetType>(&self, name: &str) -> Result<AssetRef<T>, AssetError> {
        let asset = self.assets.get(name)
            .ok_or_else(|| AssetError::Missing(name.to_string()))?;

        if asset.kind() != T::KIND {
            return Err(AssetError::WrongKind {
                name: name.to_string(),
                actual: asset.kind(),
                expected: T::KIND,
            });
        }

        Ok(AssetRef { asset: asset.clone(), _marker: std::marker::PhantomData })
    }

    /// Concrete kind of the asset registered under `name`.
    pub fn kind(&self, name: &str) -> Result<AssetKind, AssetError> {
        self.assets.get(name)
            .map(|asset| asset.kind())
            .ok_or_else(|| AssetError::Missing(name.to_string()))
    }

    /// Whether an asset is registered under `name`, regardless of its kind.
    pub fn contains(&self, name: &str) -> bool { self.assets.contains_key(name) }
    /// Number of registered assets.
    pub fn len(&self) -> usize { self.assets.len() }
    pub fn is_empty(&self) -> bool { self.assets.is_empty() }

    /// Every asset of type `T` unordered.
    pub fn iter<T: ConcreteAssetType>(&self) -> impl Iterator<Item = AssetRef<T>> {
        let assets: Vec<Arc<Asset>> = self.assets.values().cloned().collect();
        assets.into_iter().filter_map(AssetRef::try_new)
    }

    /// Register an asset. Returns the asset it replaced, if the name was taken.
    pub(crate) fn insert(&mut self, asset: Arc<Asset>) -> Option<Arc<Asset>> {
        self.assets.insert(asset.metadata().asset_name.clone(), asset)
    }
}

/// An owned, shared handle to one registered asset.
///
/// Basically a wrapper around Arc<Asset>, providing runtime lifetime management.
///
/// The handle is `Send + Sync` regardless of `T`, so it can move to worker threads.
pub struct AssetRef<T: ConcreteAssetType> {
    asset: Arc<Asset>,
    /// `fn() -> T` is always `Send + Sync`, so the marker adds no auto-trait
    /// bounds that the payload did not already have.
    _marker: std::marker::PhantomData<fn() -> T>,
}

impl<T: ConcreteAssetType> AssetRef<T> {
    /// Wrap `asset` after checking that it holds a `T`.
    fn try_new(asset: Arc<Asset>) -> Option<Self> {
        if asset.kind() != T::KIND {
            return None;
        }
        Some(Self { asset, _marker: std::marker::PhantomData })
    }

    /// The asset name this handle was registered under.
    pub fn name(&self) -> &str { &self.asset.metadata().asset_name }
    /// The container metadata, including provenance and the on-disk path.
    pub fn metadata(&self) -> &AssetMetadata { self.asset.metadata() }
    /// The on-disk container path, if this asset was persisted.
    pub fn path(&self) -> Option<&Path> { self.asset.get_asset_file_path() }
    /// The concrete kind of this asset, i.e. `T::KIND`.
    pub fn kind(&self) -> AssetKind { T::KIND }
}

impl<T: ConcreteAssetType> Clone for AssetRef<T> {
    fn clone(&self) -> Self {
        Self { asset: self.asset.clone(), _marker: std::marker::PhantomData }
    }
}

impl<T: ConcreteAssetType> Deref for AssetRef<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.asset.payload_as::<T>()
            .expect("AssetRef should validate the payload kind at construction")
    }
}

impl<T: ConcreteAssetType> std::fmt::Debug for AssetRef<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetRef")
            .field("name", &self.name())
            .field("kind", &T::KIND)
            .finish()
    }
}

#[cfg(test)]
mod test {
    use std::num::NonZero;

    use super::*;
    use crate::asset::{
        asset_types::{
            AssetKind,
            scene_asset::SceneAsset,
            texture_asset::{TextureAsset, TextureDimension, TextureFormat},
        },
    };

    fn texture() -> TextureAsset {
        let one = NonZero::new(1).unwrap();
        TextureAsset::from_single_color_texel(
            [255u8; 4],
            TextureFormat::Rgba8Unorm,
            TextureDimension::d2(one, one),
        )
    }

    fn empty_scene() -> SceneAsset {
        SceneAsset { nodes: Vec::new(), roots: Vec::new() }
    }

    fn database() -> AssetDatabase {
        let mut database = AssetDatabase::default();
        for name in ["tex_b", "tex_a"] {
            database.insert(Arc::new(Asset::new(
                AssetMetadata::new(name.to_string(), None),
                texture(),
            )));
        }
        database.insert(Arc::new(Asset::new(
            AssetMetadata::new("scene".to_string(), None),
            empty_scene(),
        )));
        database
    }

    #[test]
    fn get_returns_typed_payload() {
        let database = database();
        let texture = database.get::<TextureAsset>("tex_a").expect("texture should resolve");
        assert_eq!(texture.dimension.width().get(), 1);
        assert_eq!(texture.name(), "tex_a");
        assert_eq!(texture.kind(), AssetKind::Texture);
    }

    #[test]
    fn missing_asset_reports_name() {
        let database = database();
        match database.get::<TextureAsset>("nope") {
            Err(AssetError::Missing(name)) => assert_eq!(name, "nope"),
            other => panic!("expected Missing, got {other:?}"),
        }
    }

    #[test]
    fn wrong_kind_reports_actual_and_expected() {
        let database = database();
        match database.get::<SceneAsset>("tex_a") {
            Err(AssetError::WrongKind { name, actual, expected }) => {
                assert_eq!(name, "tex_a");
                assert_eq!(actual, AssetKind::Texture);
                assert_eq!(expected, AssetKind::Scene);
            }
            other => panic!("expected WrongKind, got {other:?}"),
        }
    }

    #[test]
    fn kind_and_contains_agree_with_lookup() {
        let database = database();
        assert_eq!(database.kind("scene").expect("scene exists"), AssetKind::Scene);
        assert!(database.contains("scene"));
        assert!(!database.contains("nope"));
        assert_eq!(database.len(), 3);
        assert!(!database.is_empty());
    }

    #[test]
    fn handles_are_send_sync_and_static() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AssetDatabase>();
        assert_send_sync::<Asset>();
        assert_send_sync::<AssetRef<TextureAsset>>();
        assert_send_sync::<AssetKind>();

        // The handle must be movable to a non-scoped thread.
        let handle = database().get::<TextureAsset>("tex_b").expect("texture should resolve");
        let width = std::thread::spawn(move || handle.dimension.width().get())
            .join()
            .expect("worker thread should not panic");
        assert_eq!(width, 1);
    }

    #[test]
    fn concurrent_reads_are_lock_free() {
        let database = database();

        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..64 {
                        for texture in database.iter::<TextureAsset>() {
                            assert_eq!(texture.dimension.width().get(), 1);
                        }
                        assert!(database.get::<TextureAsset>("tex_a").is_ok());
                        assert!(database.get::<SceneAsset>("tex_a").is_err());
                        assert_eq!(database.len(), 3);
                    }
                });
            }
        });
    }
}
