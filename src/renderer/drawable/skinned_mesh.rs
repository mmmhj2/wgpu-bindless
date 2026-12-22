use std::{collections::HashMap, num::NonZero, sync::Arc};

use crate::renderer::{
        animation::{PlayerId, ResolvedTracks, TrackSample}, drawable::drawable_mesh_traits::{DrawableMesh, Mesh, ensure_binding_plan}, pipeline::{
            compute_library::{ComputeDispatchBindingSource, ComputePipelineKey, ComputePipelineLibrary}, key::PipelineKey, library::PipelineLibrary, pbr_material::PBRMaterial, vertex_streams::{VertexAttribute, VertexBindingPlan, VertexSlotArray, VertexSlotBuffers, VertexStreamsDescriptor},
        }, resources::{
            mesh_layout::ModelMatrixBindingSource,
            rig_resolution::{FinalBuffer, RigStages},
        }, upload::{
            buffer::upload_buffer,
            error::UploadError,
            gpu_mesh::{GpuMorphTargets, GpuSkinnedMesh},
        },
    };

/// Workgroup size declared by both deformation compute shaders.
const DEFORMATION_WORKGROUP_SIZE: u32 = 64;

/// Attributes that are mutated by the skinning phase.
const SKINNING_ATTRIBUTES: [VertexAttribute; 3] = [
    VertexAttribute::Position,
    VertexAttribute::Normal,
    VertexAttribute::Tangent
];

/// One morphing dispatch's immediate block.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct UnifiedMorphShaderImmediate {
    /// Bindless index of the baked weight texture or the base-weight texture.
    tex: u32,
    /// Fractional row the weights are sampled at.
    frame: f32,
    /// Number of weights to consume. Zero means "copy the rest pose".
    channels: u32,
    /// Canonical slot ([`VertexAttribute::index`]) this dispatch deforms.
    attribute_slot: u32,
    /// Packed component counts: `components | (delta_components << 16)`.
    ///
    /// Mirrors `components_and_delta_components` in the shader, where the low
    /// half is the stream stride and the high half the delta stride (the
    /// tangent delta stores three components even though its stream has four).
    components: u32,
    /// Behavioral flags, see [`FLAG_NORMALIZE3`] and [`FLAG_PRESERVE_LANE3`].
    flags: u32,
}

impl UnifiedMorphShaderImmediate {
    pub const FLAG_NORMALIZE3: u32 = 1 << 0;
    pub const FLAG_PRESERVE_LANE3: u32 = 1 << 1;
    /// Build the immediate block of one attribute class.
    ///
    /// The `(components, delta_components, flags)` table below is the host-side
    /// description of every class the morph shader knows about.
    pub fn new(tex: u32, frame: f32, channels: u32, attribute_type: VertexAttribute) -> Self {
        let (components, delta_components, flags) = match attribute_type {
            VertexAttribute::Position => (3, 3, 0),
            VertexAttribute::Color => (4, 4, 0),
            VertexAttribute::Normal => (3, 3, Self::FLAG_NORMALIZE3),
            VertexAttribute::Tangent => (4, 3, Self::FLAG_NORMALIZE3 | Self::FLAG_PRESERVE_LANE3),
            VertexAttribute::Texcoord0 => (2, 2, 0),
        };
        debug_assert_eq!(
            u64::from(components) * 4,
            attribute_type.size(),
            "the stream stride must match the attribute format"
        );

        Self {
            tex,
            frame,
            channels,
            attribute_slot: attribute_type.index() as u32,
            components: components | (delta_components << 16),
            flags,
        }
    }

    /// Stream stride of this dispatch, in `f32` components.
    pub fn components(&self) -> u32 { self.components & 0xFFFF }

    /// Delta stride of this dispatch, in `f32` components.
    pub fn delta_components(&self) -> u32 { self.components >> 16 }
}

/// Per-instance GPU state of an animated mesh.
///
/// Every buffer here is written by a deformation compute shader, so it cannot be
/// shared between instances of the same mesh.
#[derive(Debug)]
struct AnimationState {
    /// Morphing output streams, per attribute, in canonical slot order.
    morph_out: Option<[Option<wgpu::Buffer>; VertexAttribute::ATTRIBUTE_COUNT]>,
    /// Source for the next stage after morphing, in canonical slot order.
    /// 
    /// Constructed with [`morph_out`] and defaulted to the rest pose if an
    /// attribute is untouched by the morphing.
    morph_source: VertexSlotBuffers,
    /// Skinning output streams, if exists.
    /// 
    /// As of now, only three attributes: position, normal and tangent are
    /// modified by the skinning shader. Buffers for these attributes are
    /// always allocated independently. Other attributes reuses input buffers
    /// instead.
    skin_out: Option<VertexSlotBuffers>,

    /// Group 1 and 2 of the morphing pipeline.
    ///
    /// Group 1 is materialized once per touched attribute class, in canonical
    /// slot order, because the morphing shader takes its semantics from the
    /// immediates rather than from the bindings. Untouched classes get no bind
    /// group at all.
    ///
    /// Materialized by [`AnimatedMesh::ensure_deformation_bound`], because the
    /// dispatch layouts belong to the compute pipelines and do not exist when
    /// the mesh is created.
    morph_dispatch_bg: Option<(VertexSlotArray<Option<wgpu::BindGroup>>, wgpu::BindGroup)>,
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
/// They must also carry every attribute: the skinning stage reads and writes
/// each per-attribute stream, and the rasterizer binds a complete stream set
/// from whichever stage ran last (see [`pipeline::vertex_streams`]). The morphing
/// stage itself only touches the classes its target carries, and aliases the
/// rest pose for the others.
///
/// Bind groups are deferred.  Mesh creation therefore needs no pipeline layout.
/// - the model-matrix group is created by [`Self::ensure_bound`]
/// - the dispatch groups by [`Self::ensure_deformation_bound`].
/// - the draw binding plan by [`Self::ensure_pipelines`].
#[derive(Debug)]
pub struct AnimatedMesh {
    geometry: Arc<GpuSkinnedMesh>,
    /// Stage set and final vertex stream, decided by the rig resolver.
    stages: RigStages,
    /// The player that drives this mesh, assigned during scene preparation.
    player: PlayerId,
    /// Morph targets of this mesh, shared with every instance.
    morph_targets: Option<Arc<GpuMorphTargets>>,
    material: PBRMaterial,
    /// `None` when the rig has no deformation stage.
    animation: Option<AnimationState>,

    model_matrix_buffer: wgpu::Buffer,
    model_matrix_bg: Option<wgpu::BindGroup>,
    /// Draw state per program, materialized by `DrawList::ensure_pipelines`.
    binding_plans: HashMap<PipelineKey, VertexBindingPlan>,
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
    /// 
    /// TODO: reduce parameter counts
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

        let animation = Self::create_stages(device, &geometry, stages, morph_targets.as_deref());

        Ok(Self {
            geometry,
            stages,
            player,
            morph_targets,
            material,
            animation,
            model_matrix_buffer,
            model_matrix_bg: None,
            binding_plans: HashMap::new(),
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
    /// skinning stage indexes each per-attribute stream and the rasterizer binds
    /// a complete stream set.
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

            // Group 1: one bind group per touched attribute class, in canonical
            // slot order. Untouched classes own no output buffer and therefore no bind group.
            let class_groups: [Option<wgpu::BindGroup>; VertexAttribute::ATTRIBUTE_COUNT] =
                std::array::from_fn(|slot| {
                    let output = morph_out[slot].as_ref()?;
                    let label = format!(
                        "morphing dispatch bind group 1 ({:?})",
                        VertexAttribute::ALL[slot]
                    );
                    Some(bindings.create_dispatch_bind_group(
                        device,
                        ComputePipelineKey::GpuVertexMorphing,
                        &label,
                        0,
                        &[
                            Self::storage_entry(0, &self.geometry.restpose_slot_buffers[slot]),
                            Self::storage_entry(1, output),
                        ],
                    ))
                });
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
            animation.morph_dispatch_bg = Some((class_groups, group2));
        }

        if self.stages.skins() && animation.skin_dispatch_bg.is_none() {
            let skin_out = animation
                .skin_out
                .as_ref()
                .expect("a skinning plan should allocate skin output buffers, but no output buffer is found");
            let skinning_indices = self
                .geometry
                .skinning_indices_buffer
                .as_ref()
                .expect("a skinning plan requires per-vertex bone indices, but no index buffer is found");
            let skinning_weights = self
                .geometry
                .skinning_weights_buffer
                .as_ref()
                .expect("a skinning plan requires per-vertex bone weights, but no weight buffer is found");

            let input: &VertexSlotBuffers = &animation.morph_source;

            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::new();
            log::debug!("binding buffer {:?} to slot 0", input[VertexAttribute::Position.index()]);
            entries.push(Self::storage_entry(0, &input[VertexAttribute::Position.index()]));
            entries.push(Self::storage_entry(1, &input[VertexAttribute::Normal.index()]));
            entries.push(Self::storage_entry(2, &input[VertexAttribute::Tangent.index()]));
            entries.push(Self::storage_entry(3, &skin_out[VertexAttribute::Position.index()]));
            entries.push(Self::storage_entry(4, &skin_out[VertexAttribute::Normal.index()]));
            entries.push(Self::storage_entry(5, &skin_out[VertexAttribute::Tangent.index()]));
            entries.push(Self::storage_entry(6, skinning_indices));
            entries.push(Self::storage_entry(7, skinning_weights));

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
        morph_targets: Option<&GpuMorphTargets>,
    ) -> Option<AnimationState> {
        if stages.is_empty() {
            return None;
        }

        let morph_out: Option<[Option<wgpu::Buffer>; VertexAttribute::ATTRIBUTE_COUNT]> =
            stages.morphs().then(|| {
                let touched = morph_targets
                    .expect("a morphing plan requires a morph target asset")
                    .touched;
                std::array::from_fn(|slot| {
                    let attribute = VertexAttribute::ALL[slot];
                    touched.contains(attribute).then(|| {
                        Self::create_deformed_buffer(device, geometry.vertex_count, "morph", attribute)
                    })
                })
            });
        
        // Takes in morph_out and replace None with restpose buffers
        let morph_source: VertexSlotBuffers = std::array::from_fn(|slot| {
            morph_out
                .as_ref()
                .and_then(|morph_out| morph_out[slot].as_ref())
                .unwrap_or(&geometry.restpose_slot_buffers[slot])
                .clone()
        });

        let skin_out = stages.skins().then(|| {
            let mut ret = morph_source.clone();
            SKINNING_ATTRIBUTES.iter().for_each(|&attribute| {
                ret[attribute.index()] = Self::create_deformed_buffer(
                        device,
                        geometry.vertex_count,
                        "skinning",
                        attribute);
            });
            ret
        });

        Some(AnimationState {
            morph_out,
            morph_source,
            skin_out,
            morph_dispatch_bg: None,
            skin_dispatch_bg: None,
        })
    }

    /// Allocate one per-stage deformed buffer holding `attribute`.
    fn create_deformed_buffer(
        device: &wgpu::Device,
        vertex_count: u32,
        stage: &str,
        attribute: VertexAttribute,
    ) -> wgpu::Buffer {
        let label = format!("{stage} deformed {attribute:?}");
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&label),
            size: u64::from(vertex_count) * attribute.size(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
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

    /// Stage set decided by the rig resolver.
    pub fn stages(&self) -> RigStages { self.stages }

    /// The player that drives this mesh, assigned during scene preparation.
    pub fn player(&self) -> PlayerId { self.player }

    /// Vertex stream the rasterizer reads.
    pub fn final_buffer(&self) -> FinalBuffer { self.stages.final_buffer() }

    /// Rest-pose per-attribute streams, for read-only inspection and tests.
    pub fn restpose_slot_buffers(&self) -> &VertexSlotBuffers {
        &self.geometry.restpose_slot_buffers
    }

    /// Number of per-instance deformed buffers allocated by this mesh.
    ///
    /// One per attribute class the morph target touches, plus a full set of
    /// five when the rig also skins.
    pub fn deformed_buffer_count(&self) -> usize {
        self.animation.as_ref().map_or(0, |animation| {
            let morph = animation.morph_out.as_ref().map_or(0, |morph_out| {
                morph_out.iter().filter(|buffer| buffer.is_some()).count()
            });
            let skin = animation
                .skin_out
                .as_ref()
                .map_or(0, |_| VertexAttribute::ATTRIBUTE_COUNT);
            morph + skin
        })
    }

    /// Record the morphing dispatches, if the rig has a morph stage.
    ///
    /// The caller must already have bound group 0 (bindless resources). A
    /// missing clip track uses the target's base weights, or the `channels = 0`
    /// rest-pose copy when the target has no base weights.
    ///
    /// One dispatch per *touched* attribute. A target that touches no class at
    /// all records no dispatch.
    pub fn morph_with(&self, cp: &mut wgpu::ComputePass, frame: Option<TrackSample>) {
        let Some(animation) = &self.animation else { return };
        if !self.stages.morphs() {
            return;
        }
        let target = self
            .morph_targets
            .as_ref()
            .expect("a morphing plan requires a morph target asset");
        let (class_groups, shared_group) = animation.morph_dispatch_bg.as_ref().expect(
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

        // Group 2 is shared by every class: the layout table and the deltas.
        cp.set_bind_group(2, shared_group, &[]);

        let workgroups = self.geometry.vertex_count.div_ceil(DEFORMATION_WORKGROUP_SIZE);
        for attribute in VertexAttribute::ALL {
            // No channel touches this class, so its morph output would be a
            // verbatim copy of the rest pose, which `morph_source` already
            // aliases. Skip the dispatch instead of copying.
            let Some(class_group) = &class_groups[attribute.index()] else { continue };

            let immediates = UnifiedMorphShaderImmediate::new(texture, frame, channels, attribute);
            cp.set_bind_group(1, Some(class_group), &[]);
            cp.set_immediates(0, bytemuck::bytes_of(&immediates));
            cp.dispatch_workgroups(workgroups, 1, 1);
        }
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
        immediates[4..].copy_from_slice(&frame.to_ne_bytes());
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
                .expect("animation state should be ready before rendering")
                .morph_source.as_slice(),
            FinalBuffer::SkinOut => self
                .animation
                .as_ref()
                .expect("animation state should be ready before rendering")
                .skin_out
                .as_ref()
                .expect("a skinning animation should have skinning buffers ready")
                .as_slice()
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
        if !self.binding_plans.contains_key(&program) {
            let plan = ensure_binding_plan(self, device, library, program);
            self.binding_plans.insert(program, plan);
        }
    }

    fn binding_plan(&self, program: PipelineKey) -> &VertexBindingPlan {
        self.binding_plans.get(&program).unwrap_or_else(|| {
            panic!(
                "binding plan for program {program:?} is not initialized: \
                 call `DrawList::ensure_pipelines` for this program before drawing"
            )
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::renderer::resources::bindless_handles::SampledTextureHandle;

    #[test]
    fn missing_joints_encode_the_identity_sentinel() {
        let immediates = AnimatedMesh::skin_immediates(None);
        assert_eq!(u32::from_ne_bytes(immediates[..4].try_into().unwrap()), 0);
        assert_eq!(
            f32::from_ne_bytes(immediates[4..].try_into().unwrap()),
            -1.0,
            "a missing joints track must disable joint reads"
        );
    }

    #[test]
    fn present_joints_encode_the_texture_and_frame() {
        let frame = TrackSample::new(
            SampledTextureHandle::new(
                42,
                crate::renderer::resources::bindless_handles::SampledTextureType::D2,
            ),
            1.5,
        );
        let immediates = AnimatedMesh::skin_immediates(Some(frame));
        assert_eq!(u32::from_ne_bytes(immediates[..4].try_into().unwrap()), 42);
        assert_eq!(f32::from_ne_bytes(immediates[4..].try_into().unwrap()), 1.5);
    }
}
