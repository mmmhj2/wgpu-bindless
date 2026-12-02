use crate::{
    asset::asset_types::{deformable_mesh_asset::DeformableMeshAsset, static_mesh_asset::StaticMeshAsset}, renderer::{
        pipeline::vertex_streams::{VertexAttribute, VertexStreamsDescriptor},
        upload::{
            GpuSkinnedMesh, context::UploadContext, error::UploadError, gpu_mesh::GpuStaticMesh, gpu_type::GpuAssetType,
        },
    },
};

fn streams_of(asset: &StaticMeshAsset) -> VertexStreamsDescriptor {
    let columns: [(VertexAttribute, bool); 4] = [
        (VertexAttribute::Color, asset.color.is_some()),
        (VertexAttribute::Normal, asset.normal.is_some()),
        (VertexAttribute::Tangent, asset.tangent.is_some()),
        (VertexAttribute::Texcoord0, asset.uv0.is_some()),
    ];
    columns
        .iter()
        .filter(|(_, present)| *present)
        .fold(
            VertexStreamsDescriptor::from_attributes([VertexAttribute::Position]),
            |streams, &(attribute, _)| streams.with(attribute),
        )
}

fn validate_lengths(name: &str, asset: &StaticMeshAsset) -> Result<(), UploadError> {
    let positions = asset.position.len();
    let columns: [(&'static str, Option<usize>); 4] = [
        ("color", asset.color.as_ref().map(Vec::len)),
        ("normal", asset.normal.as_ref().map(Vec::len)),
        ("tangent", asset.tangent.as_ref().map(Vec::len)),
        ("uv0", asset.uv0.as_ref().map(Vec::len)),
    ];
    for (attribute, actual) in columns {
        if let Some(actual) = actual {
            if actual != positions {
                return Err(UploadError::VertexCountMismatch {
                    name: name.to_string(),
                    attribute,
                    positions,
                    actual,
                });
            }
        }
    }
    Ok(())
}

fn upload_column_or_default<T: bytemuck::Pod>(
    ctx: &mut UploadContext<'_>,
    stream_prefix: &str,
    attribute: VertexAttribute,
    usage: wgpu::BufferUsages,
    column: Option<&[T]>,
) -> Result<wgpu::Buffer, UploadError> {
    match column {
        Some(data) => ctx.upload_buffer(
            &format!("{stream_prefix}.{attribute:?}"),
            usage,
            data,
        ),
        None => {
            let default_value = [attribute.default_value()];
            ctx.upload_buffer(
                &format!("{stream_prefix}.{attribute:?}.default"),
                usage,
                default_value.as_slice(),
            )
        }
    }
}

impl GpuAssetType for StaticMeshAsset {
    type GpuObjectType = GpuStaticMesh;

    /// Upload the per-attribute vertex and index buffers onto the GPU device.
    ///
    /// Vertex data is written directly from the asset's own columns, so no
    /// intermediate copy of the vertex buffers is made. Attributes the mesh
    /// lacks are uploaded as small default-value dummies, so every attribute
    /// slot owns a buffer afterwards. The vertex data is expected to be final
    /// (see [`StaticMeshAsset::recondition`]), and the asset will not be
    /// further altered.
    fn upload(
        &self,
        name: &str,
        ctx: &mut UploadContext<'_>,
    ) -> Result<Self::GpuObjectType, UploadError> {
        let streams = streams_of(self);
        validate_lengths(name, self)?;

        let position_buffer = ctx.upload_buffer(
            &format!("{name}.position"),
            wgpu::BufferUsages::VERTEX,
            self.position.as_slice(),
        )?;
        let color_buffer = upload_column_or_default(ctx, name, VertexAttribute::Color, wgpu::BufferUsages::VERTEX, self.color.as_deref())?;
        let normal_buffer = upload_column_or_default(ctx, name, VertexAttribute::Normal, wgpu::BufferUsages::VERTEX, self.normal.as_deref())?;
        let tangent_buffer = upload_column_or_default(ctx, name, VertexAttribute::Tangent, wgpu::BufferUsages::VERTEX, self.tangent.as_deref())?;
        let uv0_buffer = upload_column_or_default(ctx, name, VertexAttribute::Texcoord0, wgpu::BufferUsages::VERTEX, self.uv0.as_deref())?;

        let index_buffer = self
            .vi
            .as_ref()
            .map(|indices| {
                ctx.upload_buffer(
                    &format!("{name}.index"),
                    wgpu::BufferUsages::INDEX,
                    indices.as_slice(),
                )
            })
            .transpose()?;

        Ok(GpuStaticMesh {
            streams,
            slot_buffers: [position_buffer, color_buffer, normal_buffer, tangent_buffer, uv0_buffer],
            index_buffer,
            vertex_draw_count: self.vertex_draw_count,
        })
    }
}

impl GpuAssetType for DeformableMeshAsset {
    type GpuObjectType = GpuSkinnedMesh;

    /// Upload the per-attribute rest-pose vertex buffers and the skinning
    /// attributes.
    ///
    /// In case of an animated mesh, each instance of the mesh must allocate
    /// separate buffers to store the intermediate vertex attributes calculated
    /// by the compute shader. Those are managed by [`AnimatedMesh`] instead.
    ///
    /// Rest pose vertex buffers are additionally flagged as `STORAGE` so the
    /// skinning compute shader can read them as typed storage buffers.
    /// 
    /// [`AnimatedMesh`]: crate::renderer::drawable::skinned_mesh::AnimatedMesh
    ///
    /// Panic
    /// ---
    /// Panics if animated meshes does not carry every attribute.
    fn upload(
        &self,
        name: &str,
        ctx: &mut UploadContext<'_>,
    ) -> Result<Self::GpuObjectType, UploadError> {
        let restpose = &self.restpose;
        let streams = streams_of(restpose);
        assert!(
            streams.is_full(),
            "deformable mesh '{name}' must carry every attribute. The importer should have materialized missing columns"
        );

        validate_lengths(name, restpose)?;
        // A morph-only mesh carries no skinning columns at all. A mesh that
        // does carry them must have exactly one entry per rest-pose vertex.
        if let Some((bone_indices, bone_weights)) = &self.skinning {
            if restpose.position.len() != bone_indices.len() {
                return Err(UploadError::SkinningCountMismatch {
                    name: name.to_string(),
                    vertices: restpose.position.len(),
                    skinning: bone_indices.len(),
                });
            }
            if restpose.position.len() != bone_weights.len() {
                return Err(UploadError::SkinningCountMismatch {
                    name: name.to_string(),
                    vertices: restpose.position.len(),
                    skinning: bone_weights.len(),
                });
            }
        }

        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let restpose_prefix = format!("{name}.restpose");
        let position_buffer = ctx.upload_buffer(
            &format!("{restpose_prefix}.position"),
            usage,
            restpose.position.as_slice(),
        )?;
        let color_buffer = upload_column_or_default(ctx, &restpose_prefix, VertexAttribute::Color, usage, restpose.color.as_deref())?;
        let normal_buffer = upload_column_or_default(ctx, &restpose_prefix, VertexAttribute::Normal, usage, restpose.normal.as_deref())?;
        let tangent_buffer = upload_column_or_default(ctx, &restpose_prefix, VertexAttribute::Tangent, usage, restpose.tangent.as_deref())?;
        let uv0_buffer = upload_column_or_default(ctx, &restpose_prefix, VertexAttribute::Texcoord0, usage, restpose.uv0.as_deref())?;

        // A morph-only mesh has no skinning columns and no buffers to bind.
        let (skinning_indices_buffer, skinning_weights_buffer) = match &self.skinning {
            Some((bone_indices, bone_weights)) => (
                Some(ctx.upload_buffer(
                    &format!("{name}.skinning.indices"),
                    wgpu::BufferUsages::STORAGE,
                    bone_indices.as_slice(),
                )?),
                Some(ctx.upload_buffer(
                    &format!("{name}.skinning.weights"),
                    wgpu::BufferUsages::STORAGE,
                    bone_weights.as_slice(),
                )?),
            ),
            None => {
                if self.skin.is_some() {
                    log::warn!(
                        "Skinned mesh {name} has no skinning attributes; the asset is malformed and skinning is disabled."
                    );
                } else {
                    log::info!("Mesh {name} has no skinning attributes; it is a morph-only mesh.");
                }
                (None, None)
            }
        };

        let index_buffer = restpose
            .vi
            .as_ref()
            .map(|indices| {
                ctx.upload_buffer(
                    &format!("{name}.index"),
                    wgpu::BufferUsages::INDEX,
                    indices.as_slice(),
                )
            })
            .transpose()?;

        Ok(GpuSkinnedMesh {
            streams,
            restpose_slot_buffers: [position_buffer, color_buffer, normal_buffer, tangent_buffer, uv0_buffer],
            skinning_indices_buffer,
            skinning_weights_buffer,
            index_buffer,
            vertex_count: restpose.position.len() as u32,
            vertex_draw_count: restpose.vertex_draw_count,
        })
    }
}
