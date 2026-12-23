use crate::renderer::{
    animation::AnimationManager, drawable::{
        drawable_mesh_traits::DrawableMesh,
        skinned_mesh::AnimatedMesh,
        static_mesh_batch::StaticMeshBatch,
    }, pipeline::{
        compute_library::{ComputeDispatchBindingSource, ComputePipelineLibrary}, key::{MainPassPipelineKey, PipelineKey}, library::PipelineLibrary,
    }, resources::mesh_layout::ModelMatrixBindingSource,
};

#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum DrawableType {
    OpaqueStatic,
    OpaqueSkinned
}

/// List of assorted drawables that can be sent to draw directly.
#[derive(Debug)]
pub struct DrawList {
    static_opaque_batch: Vec<StaticMeshBatch>,
    skinned_opaque: Vec<AnimatedMesh>,
    animations: AnimationManager,
}

impl DrawList {
    pub(crate) fn new(
        static_opaque_batch: Vec<StaticMeshBatch>,
        skinned_opaque: Vec<AnimatedMesh>,
        animations: AnimationManager,
    ) -> Self {
        debug_assert!(
            skinned_opaque
                .iter()
                .all(|mesh| mesh.player().index() < animations.player_count()),
            "every skinned mesh must own a player of the same manager"
        );
        Self { static_opaque_batch, skinned_opaque, animations }
    }

    /// CPU animation state of this draw list.
    pub fn animations(&self) -> &AnimationManager { &self.animations }
    pub fn animations_mut(&mut self) -> &mut AnimationManager { &mut self.animations }

    /// Record every deformation dispatch of every animated mesh.
    ///
    /// Morphing runs before skinning for each mesh. Missing clip tracks are
    /// deformed with a netural value. No stage is skipped because of a missing
    /// track. The caller must already have bound the global bindless bind group
    /// (group 0).
    pub fn record_deformation(
        &self,
        cp: &mut wgpu::ComputePass,
        pipelines: &ComputePipelineLibrary,
    ) -> &Self {
        for mesh in &self.skinned_opaque {
            mesh.record_deformation(cp, pipelines, self.animations.frame(mesh.player()));
        }

        self
    }

    /// Materialize every mesh's group-3 (model matrix) bind group.
    ///
    /// Idempotent: calling this once after
    /// [`crate::renderer::orchestrator::RenderOrchestrator::prepare_scene`]
    /// is enough, and calling it every frame is cheap.
    ///
    /// Must run before [`Self::draw`]. Drawing an unbound mesh panics.
    /// 
    /// TODO: return a token for safe drawing after bound, and make the panicking
    /// unreachable. The other way around is the frame rework (see the TODO in
    /// `orchestrator.rs`), which plans to use callback-scoped passes that ensure
    /// bound state internally, which achieves the same guarantee without a token type.
    pub fn ensure_bound(
        &mut self,
        device: &wgpu::Device,
        bindings: &impl ModelMatrixBindingSource,
    ) -> &mut Self {
        for batch in &mut self.static_opaque_batch {
            batch.ensure_bound(device, bindings);
        }
        for mesh in &mut self.skinned_opaque {
            mesh.ensure_bound(device, bindings);
        }
        self
    }

    /// Materialize the deformation dispatch bind groups.
    ///
    /// Must run before the compute pass records
    /// [`Self::record_deformation`]. A no-op for static-only lists and for rigs
    /// without a deformation stage.
    pub fn ensure_deformation_bound(
        &mut self,
        device: &wgpu::Device,
        bindings: &impl ComputeDispatchBindingSource,
    ) -> &mut Self {
        for mesh in &mut self.skinned_opaque {
            mesh.ensure_deformation_bound(device, bindings);
        }
        self
    }

    /// Materialize every drawable's binding plan under `program`.
    ///
    /// Walks both lists, looks up (or creates) the pipeline each mesh's
    /// streams need, and collects one buffer binding per pipeline slot.
    ///
    /// Idempotent per program. Must run before [`Self::draw`]. Drawing a mesh
    /// without a plan panics.
    /// 
    /// TODO: sort and bucket draw calls and produce a `DrawableList` instead of
    /// mutating the draw list.
    pub fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        library: &mut PipelineLibrary,
        program: PipelineKey,
    ) -> &mut Self {
        for batch in &mut self.static_opaque_batch {
            batch.ensure_pipelines(device, library, program);
        }
        for mesh in &mut self.skinned_opaque {
            mesh.ensure_pipelines(device, library, program);
        }
        self
    }

    /// Issue main-scene draw calls using `program`.
    ///
    /// Every drawable selects the binding plan cached for `program`, binds its
    /// pipeline, model-matrix group (group 3) and material immediate and then
    /// records its geometry. See [`Self::ensure_pipelines`].
    /// 
    /// This method is used specifically for the main pass. For depth-only pass
    /// use [`Self::draw_shadow_pass`] instead.
    ///
    /// TODO: no culling of any kind happens before recording: every batch and
    /// every skinned mesh is drawn regardless of visibility. Add CPU frustum
    /// culling against the camera planes; this needs per-mesh bounds, which
    /// the importer should compute.
    /// 
    /// Panic
    /// ---
    /// Panics if any draw calls panic. Drawing meshes that are not bound, or
    /// drawing without a binding plan, will panic.
    pub fn draw_main_pass_with_program(
        &self,
        draw_type: DrawableType,
        rp: &mut wgpu::RenderPass,
        program: MainPassPipelineKey,
    ) {
        match draw_type {
            DrawableType::OpaqueStatic => {
                for m in &self.static_opaque_batch {
                    m.draw_with_program(rp, program.into());
                }
            },
            DrawableType::OpaqueSkinned => {
                for m in &self.skinned_opaque {
                    m.draw_with_program(rp, program.into());
                }
            },
        }
    }

    /// Record every static and deformable shadow caster with the depth-only
    /// shadow program.
    ///
    /// The caller must have bound the shadow-pass uniform to group 0; the
    /// `shadow_index` identifies the `ShadowData` slot of this pass and is
    /// written as the 4-byte immediate after each drawable binds its pipeline.
    /// Every drawable binds its `PipelineKey::Shadow` pipeline, group-1 model
    /// matrices and geometry.
    /// Each drawable needs a `PipelineKey::Shadow` binding plan from
    /// [`Self::ensure_pipelines`] and its model-matrix bind group from
    /// [`Self::ensure_bound`].
    pub fn draw_shadow_pass(&self, rp: &mut wgpu::RenderPass, shadow_index: u32) {
        for m in &self.static_opaque_batch {
            m.draw_shadow(rp, shadow_index);
        }
        for m in &self.skinned_opaque {
            m.draw_shadow(rp, shadow_index);
        }
    }

    /// Get the number of draw calls in this list.
    /// 
    /// Multiple instanced meshes may be grouped into a single instanced draw
    /// call. This count therefore does not reflect the number of actual
    /// instances.
    pub fn count(&self, draw_type: DrawableType) -> usize {
        match draw_type {
            DrawableType::OpaqueStatic => self.static_opaque_batch.len(),
            DrawableType::OpaqueSkinned => self.skinned_opaque.len(),
        }
    }

    /// Get the skinned meshes in this draw call.
    ///
    /// Escape hatch to get all skinned meshes. Prefer to use other methods when
    /// available.
    pub fn get_skinned_meshes(&self) -> &[AnimatedMesh] {
        &self.skinned_opaque
    }
}
