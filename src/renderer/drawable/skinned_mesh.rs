use std::{num::NonZero, sync::Arc};

use crate::{
    renderer::{
        animation::{PlayerId, ResolvedTracks, TrackSample},
        drawable::drawable_mesh_traits::{ensure_binding_plan, DrawableMesh, Mesh},
        pipeline::{
            compute_library::{ComputeDispatchBindingSource, ComputePipelineKey, ComputePipelineLibrary},
            key::PipelineKey,
            library::PipelineLibrary,
            pbr_material::PBRMaterial,
            vertex_streams::{SlotBuffers, VertexAttribute, VertexBindingPlan, VertexStreamsDescriptor},
        },
        resources::{
            mesh_layout::ModelMatrixBindingSource,
            rig_plan::{FinalBuffer, RigStages},
        },
        upload::{
            buffer::upload_buffer,
            error::UploadError,
            gpu_mesh::{GpuMorphTargets, GpuSkinnedMesh},
        },
    },
};

/// Workgroup size declared by both deformation compute shaders.
const DEFORMATION_WORKGROUP_SIZE: u32 = 64;

/// Group-1 binding offset of the output streams in the deformation shaders.
///
/// Both deformation shaders bind five per-attribute input streams (bindings
/// 0..4), then five output streams, then (skinning only) the bones buffer. The
/// binding table must stay in sync with `gpu_vertex_morph.wgsl` and
/// `gpu_skinning.wgsl`.
const OUTPUT_BINDING_OFFSET: u32 = VertexAttribute::ATTRIBUTE_COUNT as u32;
/// Group-1 binding of the bone attributes in the skinning shader.
///
/// Both deformation shaders bind five per-attribute input streams (bindings
/// 0..4), then five output streams, then (skinning only) the bone indices
/// (10) and bone weights (11).
const BONES_BINDING: u32 = OUTPUT_BINDING_OFFSET * 2;

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct UnifiedMorphShaderImmediate {
    tex: u32,
    frame: f32,
    channels: u32,
    attribute_slot: u32,
    components: u32,
    flags: u32
}

impl UnifiedMorphShaderImmediate {
    pub fn new(tex: u32, frame: f32, channels: u32, attribute_type: VertexAttribute) -> Self {
        Self {
            tex,
            frame,
            channels,
            attribute_slot: todo!(),
            components: todo!(),
            flags: todo!()
        }
    }
}

/// Per-instance GPU state of an animated mesh.
///
/// Every buffer here is written by a deformation compute shader, so it cannot be
/// shared between instances of the same mesh.
#[derive(Debug)]
struct AnimationState {
    /// Morphing output streams, per attribute, in canonical slot order.
    morph_out: Option<SlotBuffers>,
    /// Skinning output streams, per attribute, in canonical slot order.
    skin_out: Option<SlotBuffers>,

    /// Group 1 and 2 of the morphing pipeline.
    ///
    /// Materialized by [`AnimatedMesh::ensure_deformation_bound`], because the
    /// dispatch layouts belong to the compute pipelines and do not exist when
    /// the mesh is created.
    morph_dispatch_bg: Option<[wgpu::BindGroup; 2]>,
    /// Group 1 of the skinning pipeline.
    skin_dispatch_bg: Option<wgpu::BindGroup>,
}

/// Animated mesh.
///
/// Deformable meshes store both a rest-pose reference mesh in `geometry` and
/// the per-instance intermediate vertex streams produced by the deformation
/// compute shaders.
///
/// Contrary to static meshes, animated meshes are *never* instanced: every
/// instance owns its own deformed vertex buffers and its own model matrix.
/// They must also carry every attribute, because the deformation stages read
/// and write each per-attribute stream (see `pipeline::vertex_streams`).
///
/// Bind groups are deferred.  Mesh creation therefore needs no pipeline layout.
/// - the model-matrix group is created by [`Self::ensure_bound`]
/// - the dispatch groups by [`Self::ensure_deformation_bound`].
/// - the draw binding plan by [`Self::ensure_pipelines`].
#[derive(Debug)]
pub struct AnimatedMesh {
    geometry: Arc<GpuSkinnedMesh>,
    /// Stage set and final vertex stream, decided during `prepare_scene`.
    stages: RigStages,
    /// The player that drives this mesh, assigned during `prepare_scene`.
    player: PlayerId,
    /// Morph targets of this mesh, shared with every instance.
    morph_targets: Option<Arc<GpuMorphTargets>>,
    material: PBRMaterial,
    /// `None` when the rig has no deformation stage.
    animation: Option<AnimationState>,

    model_matrix_buffer: wgpu::Buffer,
    model_matrix_bg: Option<wgpu::BindGroup>,
    /// Draw state materialized by `DrawList::ensure_pipelines`.
    binding_plan: Option<VertexBindingPlan>,
}

impl AnimatedMesh {

    /// Create an animated mesh.
    ///
    /// `stages` decides which deformation stages exist and which vertex stream
    /// is drawn. `morph_targets` must be present when the stages contain the
    /// morph stage, which is shared between every instance of the mesh.
    ///
    /// The actual clip is selected by the
    /// [`crate::renderer::animation::AnimationManager`] at draw time, and this
    /// constructor does not keep any playback state.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        geometry: Arc<GpuSkinnedMesh>,
        material: PBRMaterial,
        world_matrix: [[f32; 4]; 4],
        player: PlayerId,
        stages: RigStages,
        morph_targets: Option<Arc<GpuMorphTargets>>,
    ) -> Result<Self, UploadError> {
        let model_matrix_buffer = upload_buffer(
            device,
            queue,
            "skinned mesh model matrix",
            wgpu::BufferUsages::STORAGE,
            world_matrix.as_slice(),
        )?;

        let animation = Self::create_stages(device, &geometry, stages);

        Ok(Self {
            geometry,
            stages,
            player,
            morph_targets,
            material,
            animation,
            model_matrix_buffer,
            model_matrix_bg: None,
            binding_plan: None,
        })
    }

    /// Materialize the group-3 model-matrix bind group on first use.
    ///
    /// Idempotent. Must run before the mesh is drawn.
    ///
    /// [`crate::renderer::drawable::draw_list::DrawList::ensure_bound`] is the
    /// normal entry point.
    pub(crate) fn ensure_bound(
        &mut self,
        device: &wgpu::Device,
        bindings: &impl ModelMatrixBindingSource,
    ) {
        if self.model_matrix_bg.is_some() {
            return;
        }
        self.model_matrix_bg = Some(bindings.create_model_matrix_bind_group(
            device,
            "skinned mesh model matrix bind group",
            &self.model_matrix_buffer,
        ));
    }

    /// Materialize the deformation dispatch bind groups on first use.
    ///
    /// Idempotent. No-op for rigs without a deformation stage.
    ///
    /// Must run before the compute pass records [`Self::record_deformation`].
    ///
    /// Panic
    /// ---
    /// Panics if animated meshes does not carry every attribute, because the
    /// deformation stages read and write each per-attribute stream.
    pub(crate) fn ensure_deformation_bound(
        &mut self,
        device: &wgpu::Device,
        bindings: &impl ComputeDispatchBindingSource,
    ) {
        let Some(animation) = &mut self.animation else { return };

        assert!(
            self.geometry.streams.is_full(),
            "creating a deformation bind group requires a full vertex streams descriptor"
        );

        if self.stages.morphs() && animation.morph_dispatch_bg.is_none() {
            let target = self
                .morph_targets
                .as_ref()
                .expect("a morphing plan requires a morph target asset");
            let morph_out = animation
                .morph_out
                .as_ref()
                .expect("a morphing plan allocates morph output buffers");

            // Group 1: rest-pose streams in (bindings 0..4), morph outputs
            // (bindings 5..9).
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = VertexAttribute::ALL
                .iter()
                .enumerate()
                .map(|(slot, _)| Self::storage_entry(slot as u32, &self.geometry.restpose_slot_buffers[slot]))
                .collect();
            entries.extend(
                morph_out.iter().enumerate().map(|(slot, buffer)| {
                    Self::storage_entry(OUTPUT_BINDING_OFFSET + slot as u32, buffer)
                }),
            );

            let group1 = bindings.create_dispatch_bind_group(
                device,
                ComputePipelineKey::GpuVertexMorphing,
                "morphing dispatch bind group 1",
                0,
                &entries,
            );
            let group2 = bindings.create_dispatch_bind_group(
                device,
                ComputePipelineKey::GpuVertexMorphing,
                "morphing dispatch bind group 2",
                1,
                &[
                    Self::storage_entry(0, &target.layout),
                    Self::storage_entry(1, &target.deltas),
                ],
            );
            animation.morph_dispatch_bg = Some([group1, group2]);
        }

        if self.stages.skins() && animation.skin_dispatch_bg.is_none() {
            let skin_out = animation
                .skin_out
                .as_ref()
                .expect("a skinning plan allocates skin output buffers");
            let skinning_indices = self
                .geometry
                .skinning_indices_buffer
                .as_ref()
                .expect("a skinning plan requires per-vertex bone indices");
            let skinning_weights = self
                .geometry
                .skinning_weights_buffer
                .as_ref()
                .expect("a skinning plan requires per-vertex bone weights");

            let input: &SlotBuffers = match &animation.morph_out {
                Some(morph_out) => morph_out,
                None => &self.geometry.restpose_slot_buffers,
            };

            // Group 1: input streams (bindings 0..4), skin outputs (5..9),
            // bone indices (10), bone weights (11).
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = VertexAttribute::ALL
                .iter()
                .enumerate()
                .map(|(slot, _)| Self::storage_entry(slot as u32, &input[slot]))
                .collect();
            entries.extend(
                skin_out.iter().enumerate().map(|(slot, buffer)| {
                    Self::storage_entry(OUTPUT_BINDING_OFFSET + slot as u32, buffer)
                }),
            );
            entries.push(Self::storage_entry(BONES_BINDING, skinning_indices));
            entries.push(Self::storage_entry(BONES_BINDING + 1, skinning_weights));

            animation.skin_dispatch_bg = Some(bindings.create_dispatch_bind_group(
                device,
                ComputePipelineKey::GpuSkinning,
                "skinning dispatch bind group",
                0,
                &entries,
            ));
        }
    }

    /// Allocate the per-instance deformed buffers of every planned stage.
    fn create_stages(
        device: &wgpu::Device,
        geometry: &GpuSkinnedMesh,
        stages: RigStages,
    ) -> Option<AnimationState> {
        if stages.is_empty() {
            return None;
        }

        Some(AnimationState {
            morph_out: stages.morphs().then(|| {
                Self::create_deformed_buffers(device, geometry.vertex_count, "morph")
            }),
            skin_out: stages.skins().then(|| {
                Self::create_deformed_buffers(device, geometry.vertex_count, "skin")
            }),
            morph_dispatch_bg: None,
            skin_dispatch_bg: None,
        })
    }

    /// Allocate the per-attribute deformed buffers of one stage.
    ///
    /// Every stage output is a complete stream set (one buffer per attribute,
    /// sized by the attribute), so the rasterizer binds whichever stage ran
    /// last as a whole (see [`FinalBuffer`]).
    fn create_deformed_buffers(
        device: &wgpu::Device,
        vertex_count: u32,
        stage: &str,
    ) -> SlotBuffers {
        let vertex_count = u64::from(vertex_count);
        std::array::from_fn(|slot| {
            let attribute = VertexAttribute::ALL[slot];
            let label = format!("{stage} deformed {attribute:?}");
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&label),
                size: vertex_count * attribute.size(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        })
    }

    fn storage_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZero::new(buffer.size()),
            }),
        }
    }

    /// Whether this mesh runs at least one deformation stage.
    pub fn is_animated(&self) -> bool { !self.stages.is_empty() }

    /// Stage set decided during `prepare_scene`.
    pub fn stages(&self) -> RigStages { self.stages }

    /// The player that drives this mesh, assigned during `prepare_scene`.
    pub fn player(&self) -> PlayerId { self.player }

    /// Vertex stream the rasterizer reads.
    pub fn final_buffer(&self) -> FinalBuffer { self.stages.final_buffer() }

    /// Rest-pose per-attribute streams, for read-only inspection and tests.
    pub fn restpose_slot_buffers(&self) -> &SlotBuffers {
        &self.geometry.restpose_slot_buffers
    }

    /// Number of per-instance deformed buffers allocated by this mesh.
    ///
    /// Five per stage: one per attribute slot.
    pub fn deformed_buffer_count(&self) -> usize {
        const SLOT_COUNT: usize = VertexAttribute::ATTRIBUTE_COUNT;
        self.animation.as_ref().map_or(0, |animation| {
            animation.morph_out.as_ref().map_or(0, |_| SLOT_COUNT)
                + animation.skin_out.as_ref().map_or(0, |_| SLOT_COUNT)
        })
    }

    /// Record the morphing dispatch, if the rig has a morph stage.
    ///
    /// The caller must already have bound group 0 (bindless resources). A
    /// missing clip track uses the target's base weights, or the `channels = 0`
    /// rest-pose copy when the target has no base weights.
    pub fn morph_with(&self, cp: &mut wgpu::ComputePass, frame: Option<TrackSample>) {
        let Some(animation) = &self.animation else { return };
        if !self.stages.morphs() {
            return;
        }
        let target = self
            .morph_targets
            .as_ref()
            .expect("a morphing plan requires a morph target asset");
        let dispatch_bg = animation.morph_dispatch_bg.as_ref().expect(
            "morph dispatch bind group is not initialized: call `DrawList::ensure_deformation_bound` before the deformation pass",
        );

        let (texture, frame, channels) = match frame {
            Some(frame) => (frame.texture().index() as u32, frame.frame(), target.channel_count),
            None => match (target.base_weights, target.base_channels) {
                (Some(texture), Some(channels)) => (texture.index() as u32, 0.0, channels.get()),
                // No weight track and no static base: the shader copies the
                // rest pose without reading the texture.
                _ => (0, 0.0, 0),
            },
        };

        cp.set_bind_group(1, Some(&dispatch_bg[0]), &[]);
        cp.set_bind_group(2, &dispatch_bg[1], &[]);

        // Layout must stay in sync with `Immediate` in `gpu_vertex_morph.wgsl`.
        let mut immediates = [0u8; 12];
        immediates[..4].copy_from_slice(&texture.to_ne_bytes());
        immediates[4..8].copy_from_slice(&frame.to_le_bytes());
        immediates[8..].copy_from_slice(&channels.to_le_bytes());
        cp.set_immediates(0, &immediates);

        cp.dispatch_workgroups(self.geometry.vertex_count.div_ceil(DEFORMATION_WORKGROUP_SIZE), 1, 1);
    }

    /// Record the skinning dispatch, if the rig has a skin stage.
    ///
    /// A missing joints track is encoded as `frame = -1`, which makes the shader
    /// copy its input to the output before reading any joint data.
    pub fn skin_with(&self, cp: &mut wgpu::ComputePass, frame: Option<TrackSample>) {
        let Some(animation) = &self.animation else { return };
        if !self.stages.skins() {
            return;
        }
        let dispatch_bg = animation.skin_dispatch_bg.as_ref().expect(
            "skinning dispatch bind group is not initialized: call `DrawList::ensure_deformation_bound` before the deformation pass",
        );

        cp.set_bind_group(1, Some(dispatch_bg), &[]);
        cp.set_immediates(0, &Self::skin_immediates(frame));

        cp.dispatch_workgroups(self.geometry.vertex_count.div_ceil(DEFORMATION_WORKGROUP_SIZE), 1, 1);
    }

    /// Encode the skinning immediates. `None` is the identity sentinel.
    ///
    /// Layout must stay in sync with `Immediate` in `gpu_skinning.wgsl`.
    fn skin_immediates(frame: Option<TrackSample>) -> [u8; 8] {
        let (texture, frame) = match frame {
            Some(frame) => (frame.texture().index() as u32, frame.frame()),
            None => (0, -1.0),
        };

        let mut immediates = [0u8; 8];
        immediates[..4].copy_from_slice(&texture.to_ne_bytes());
        immediates[4..].copy_from_slice(&frame.to_le_bytes());
        immediates
    }

    /// Record every dispatch of this mesh in the required order.
    ///
    /// Morphing runs first and feeds skinning when both stages exist. A missing
    /// track is deformed with netural values, such that stages are never skipped.
    pub fn record_deformation(
        &self,
        cp: &mut wgpu::ComputePass,
        pipelines: &ComputePipelineLibrary,
        tracks: Option<ResolvedTracks>,
    ) {
        let (joints, weights) = match tracks {
            Some(tracks) => (tracks.joints, tracks.weights),
            None => (None, None),
        };

        if self.stages.morphs() {
            let pipeline = pipelines
                .get_pipeline(ComputePipelineKey::GpuVertexMorphing)
                .expect("the GPU vertex morphing pipeline should be registered");
            cp.set_pipeline(pipeline);
            self.morph_with(cp, weights);
        }
        if self.stages.skins() {
            let pipeline = pipelines
                .get_pipeline(ComputePipelineKey::GpuSkinning)
                .expect("the GPU skinning pipeline should be registered");
            cp.set_pipeline(pipeline);
            self.skin_with(cp, joints);
        }
    }

    pub fn get_material(&self) -> &PBRMaterial { &self.material }
}

impl Mesh for AnimatedMesh {
    fn vertex_streams(&self) -> VertexStreamsDescriptor { self.geometry.streams }
    fn slot_buffers(&self) -> &[wgpu::Buffer] {
        match self.stages.final_buffer() {
            FinalBuffer::Restpose => self.geometry.restpose_slot_buffers.as_slice(),
            FinalBuffer::MorphOut => self
                .animation
                .as_ref()
                .and_then(|animation| animation.morph_out.as_ref())
                .expect("a morphing plan has morph output buffers")
                .as_slice(),
            FinalBuffer::SkinOut => self
                .animation
                .as_ref()
                .and_then(|animation| animation.skin_out.as_ref())
                .expect("a skinning plan has skin output buffers")
                .as_slice(),
        }
    }
    fn get_vertex_draw_count(&self) -> u32 { self.geometry.vertex_draw_count }
    fn get_index_buffer(&self) -> Option<&wgpu::Buffer> { self.geometry.index_buffer.as_ref() }
}

impl DrawableMesh for AnimatedMesh {
    fn get_model_matrix_bind_group(&self) -> &wgpu::BindGroup {
        self.model_matrix_bg.as_ref().expect(
            "model matrix bind group is not initialized: call `DrawList::ensure_bound` before drawing",
        )
    }
    fn get_instance_range(&self) -> std::ops::Range<u32> { 0..1 }
    fn get_material(&self) -> &PBRMaterial { &self.material }

    fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        library: &mut PipelineLibrary,
        program: PipelineKey,
    ) {
        if self.binding_plan.as_ref().is_some_and(|plan| plan.program == program) {
            return;
        }
        let plan = ensure_binding_plan(self, device, library, program);
        self.binding_plan = Some(plan);
    }

    fn binding_plan(&self) -> &VertexBindingPlan {
        self.binding_plan.as_ref().expect(
            "binding plan is not initialized: call `DrawList::ensure_pipelines` before drawing",
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::renderer::resources::bindless::SampledTextureHandle;

    #[test]
    fn missing_joints_encode_the_identity_sentinel() {
        let immediates = AnimatedMesh::skin_immediates(None);
        assert_eq!(u32::from_ne_bytes(immediates[..4].try_into().unwrap()), 0);
        assert_eq!(
            f32::from_le_bytes(immediates[4..].try_into().unwrap()),
            -1.0,
            "a missing joints track must disable joint reads"
        );
    }

    #[test]
    fn present_joints_encode_the_texture_and_frame() {
        let frame = TrackSample::new(SampledTextureHandle::from_index(7), 1.5);
        let immediates = AnimatedMesh::skin_immediates(Some(frame));
        assert_eq!(u32::from_ne_bytes(immediates[..4].try_into().unwrap()), 7);
        assert_eq!(f32::from_le_bytes(immediates[4..].try_into().unwrap()), 1.5);
    }
}
