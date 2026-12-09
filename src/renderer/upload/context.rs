use crate::{
    asset::asset_types::texture_asset::TextureAsset,
    renderer::{
        resources::{
            bindless::BindlessResources,
            bindless_handles::{SampledTextureType, SamplerHandle},
            sampler::SamplerDescription,
        },
        upload::{
            buffer::upload_buffer, error::UploadError, gpu_type::GpuAssetType,
            texture::TextureBinding,
        },
    },
};

/// Borrowed handle to the GPU resources an upload needs.
pub struct UploadContext<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    bindless: &'a mut BindlessResources,
}

impl<'a> UploadContext<'a> {
    pub fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        bindless: &'a mut BindlessResources,
    ) -> Self {
        Self {
            device,
            queue,
            bindless,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        self.queue
    }

    /// Read only access to bindless tables this context allocates from.
    ///
    /// Writes to the tables should be delegated to
    /// [`Self::upload_texture`]/[`Self::upload_sampler`] so that slot bookkeeping
    /// and bind-group invalidation stay in one place.
    pub fn bindless(&self) -> &BindlessResources {
        self.bindless
    }

    /// Upload a one-shot buffer. See [`upload_buffer`] for the rationale.
    pub fn upload_buffer<T: bytemuck::Pod>(
        &self,
        label: &str,
        usage: wgpu::BufferUsages,
        data: &[T],
    ) -> Result<wgpu::Buffer, UploadError> {
        upload_buffer(self.device, self.queue, label, usage, data)
    }

    /// Register a sampler in the bindless table.
    ///
    /// Identical descriptions return the same handle, so passes that need the
    /// same filtering share one GPU sampler.
    pub fn upload_sampler(
        &mut self,
        desc: SamplerDescription,
    ) -> Result<SamplerHandle, UploadError> {
        Ok(self.bindless.create_sampler(self.device, desc)?)
    }

    /// Upload a texture asset and register it (and its sampler) in the bindless
    /// table.
    ///
    /// The bindless view type is inferred from the asset:
    /// - a `D3` asset binds as a 3D view;
    /// - a `D2 { array: None }` asset binds as a simple 2D texture;
    /// - a `D2 { array: Some(..) }` asset binds as a 2D array view;
    /// - `D1` assets have no bindless binding array and return
    /// [`UploadError::UnsupportedTextureDimension`].
    ///
    /// Use [`Self::upload_texture_with_view`] when a specific view is needed,
    /// such as a cube map.
    pub fn upload_texture(
        &mut self,
        name: &str,
        asset: &TextureAsset,
    ) -> Result<TextureBinding, UploadError> {
        let view_type = SampledTextureType::for_asset(asset).ok_or_else(|| {
            UploadError::UnsupportedTextureDimension {
                name: name.to_string(),
                dimension: asset.dimension,
            }
        })?;
        self.upload_texture_with_view(name, asset, view_type)
    }

    /// Upload a texture asset with an explicit bindless view type.
    ///
    /// The view is created with `view_type`'s dimension and registered in that
    /// type's bindless table. `view_type` must be compatible with the asset
    /// (see [`SampledTextureType::is_compatible_with`]). Otherwise
    /// [`UploadError::IncompatibleTextureView`] is returned before any GPU
    /// resource is created.
    pub fn upload_texture_with_view(
        &mut self,
        name: &str,
        asset: &TextureAsset,
        view_type: SampledTextureType,
    ) -> Result<TextureBinding, UploadError> {
        if !view_type.is_compatible_with(asset) {
            return Err(UploadError::IncompatibleTextureView {
                name: name.to_string(),
                view_type,
            });
        }

        let texture = asset.upload(name, self)?;

        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(name),
            dimension: Some(view_type.into()),
            ..Default::default()
        });

        let handle = self
            .bindless
            .register_sampled_texture(view.clone(), view_type)?;
        let sampler = self
            .bindless
            .create_sampler(self.device, asset.sampler.clone().into())?;

        Ok(TextureBinding {
            texture,
            view,
            handle,
            sampler,
        })
    }
}
