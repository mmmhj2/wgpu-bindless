use std::{collections::HashSet, path::Path};

use crate::{
    asset::importer::{
        ColorSpace, gltf_importer::{
            GltfImportError, common::{ImportDegradationError, resolve_color_space}, naming::{MraoKey, SubAssetRef, SubAssetType}, plan::{AnimationClassification, Placement, PlannedAnimation, PlannedDeformable, PlannedJointTrack, PlannedMaterial, PlannedMesh, PlannedMorphTarget, PlannedMrao, PlannedPrimitive, PlannedScene, PlannedSceneNode, PlannedSkin, PlannedTexture, PlannedWeightTrack, SceneArena, SkinAttributes, WeightChannel, has_morph_targets}
        }
    }, renderer::upload::MAX_MORPH_TARGETS
};

/// Clip identity of one glTF animation inside one glTF scene.
fn clip_source(scene: usize, animation: usize) -> String {
    format!("scene{scene}/anim{animation}")
}

/// Whether a primitive carries the skinning attributes the compute shader
/// consumes.
fn skin_attributes(primitive: &gltf::Primitive) -> SkinAttributes {
    let mut joints = false;
    let mut weights = false;
    for (semantic, _) in primitive.attributes() {
        match semantic {
            gltf::Semantic::Joints(0) => joints = true,
            gltf::Semantic::Weights(0) => weights = true,
            _ => {}
        }
    }
    match (joints, weights) {
        (true, true) => SkinAttributes::Complete,
        (false, false) => SkinAttributes::None,
        _ => SkinAttributes::Partial,
    }
}

/// Incremental plan builder.
pub(crate) struct PlanBuilder<'a> {
    pub document: &'a gltf::Document,
    pub source: &'a Path,
    /// Decoded format of every glTF image, in document order.
    pub image_formats: &'a [gltf::image::Format],
    pub notes: Vec<ImportDegradationError>,
    pub textures: Vec<PlannedTexture>,
    pub mraos: Vec<PlannedMrao>,
    pub warned_materials: HashSet<usize>,
}

impl PlanBuilder<'_> {
    pub(crate) fn plan_meshes(&mut self, placement: &Placement) -> Result<Vec<PlannedMesh>, GltfImportError> {
        let document = self.document;
        let source = self.source;
        let mut planned_meshes = Vec::with_capacity(document.meshes().len());

        for mesh in document.meshes() {
            let mesh_placement = placement.mesh(mesh.index());
            let mut primitives = Vec::with_capacity(mesh.primitives().len());

            for primitive in mesh.primitives() {
                let material = self.plan_material(&primitive.material())?;
                let attributes = skin_attributes(&primitive);
                let has_morph = has_morph_targets(&primitive);

                // A primitive with morph targets is always referenced through its
                // deformable asset, so a static variant would be orphaned and
                // duplicate the geometry. A primitive without skinning attributes
                // on a skinned node still needs its static variant.
                let needs_static = mesh_placement.bound_skin.is_none()
                    || mesh_placement.has_skinless_placement;
                let static_variant = if (needs_static || !attributes.is_complete()) && !has_morph {
                    Some(SubAssetType::Primitive { mesh: mesh.index(), primitive: primitive.index() }
                        .resolve(source)?)
                } else {
                    None
                };

                // A primitive is deformable when it has morph targets, or when
                // its mesh is bound to a skin and it can actually be skinned.
                let deformable = if has_morph
                    || (mesh_placement.bound_skin.is_some() && attributes.is_complete())
                {
                    let asset = SubAssetType::SkinnedPrimitive {
                        mesh: mesh.index(),
                        primitive: primitive.index(),
                    }
                    .resolve(source)?;
                    let skin = match mesh_placement.bound_skin {
                        Some(skin_index) => {
                            let usage = placement.first_usage(skin_index)
                                .ok_or(GltfImportError::IndexOutOfRange(skin_index))?;
                            Some(SubAssetType::Skin { scene: usage.scene, skin: skin_index }
                                .resolve(source)?)
                        }
                        None => None,
                    };
                    let morph = if has_morph {
                        Some(self.plan_morph_target(&mesh, &primitive)?)
                    } else {
                        None
                    };
                    Some(PlannedDeformable { asset, skin, morph })
                } else {
                    None
                };

                debug_assert!(
                    static_variant.is_some() || deformable.is_some(),
                    "plan invariant: every primitive has a variant"
                );

                primitives.push(PlannedPrimitive {
                    mesh: mesh.index(),
                    primitive: primitive.index(),
                    skin_attributes: attributes,
                    material,
                    static_variant,
                    deformable,
                });
            }

            planned_meshes.push(PlannedMesh {
                index: mesh.index(),
                bound_skin: mesh_placement.bound_skin,
                has_skinless_placement: mesh_placement.has_skinless_placement,
                primitives,
            });
        }

        Ok(planned_meshes)
    }

    pub(crate) fn plan_morph_target(
        &mut self,
        mesh: &gltf::Mesh,
        primitive: &gltf::Primitive,
    ) -> Result<PlannedMorphTarget, GltfImportError> {
        let declared = primitive.morph_targets().len();
        let target_count = declared.min(MAX_MORPH_TARGETS);
        if declared > MAX_MORPH_TARGETS {
            self.notes.push(ImportDegradationError::MorphTargetsTruncated {
                mesh: mesh.index(),
                primitive: primitive.index(),
                declared,
                imported: target_count,
            });
        }

        // `mesh.weights` is the static base shape; a `node.weights` override is
        // reported by [`Placement`] and ignored.
        let base_weights = mesh.weights().map(|weights| {
            if weights.len() != target_count {
                self.notes.push(ImportDegradationError::MorphBaseWeightCountMismatch {
                    mesh: mesh.index(),
                    expected: target_count,
                    actual: weights.len(),
                });
            }
            let mut padded = weights.to_vec();
            padded.resize(target_count, 0.0);
            padded
        });

        Ok(PlannedMorphTarget {
            asset: SubAssetType::MorphTarget { mesh: mesh.index(), primitive: primitive.index() }
                .resolve(self.source)?,
            target_count,
            base_weights,
        })
    }

    pub(crate) fn plan_scenes(
        &mut self,
        meshes: &[PlannedMesh],
        arenas: &[SceneArena],
    ) -> Result<Vec<PlannedScene>, GltfImportError> {
        let document = self.document;
        let source = self.source;
        let mut planned_scenes = Vec::with_capacity(arenas.len());

        for arena in arenas {
            let mut nodes = Vec::with_capacity(arena.order.len());
            for &gltf_index in &arena.order {
                let node = document.nodes().nth(gltf_index)
                    .ok_or(GltfImportError::IndexOutOfRange(gltf_index))?;
                let mut primitive_refs = Vec::new();

                if let Some(mesh) = node.mesh() {
                    let planned_mesh = meshes.get(mesh.index())
                        .ok_or(GltfImportError::IndexOutOfRange(mesh.index()))?;

                    if let (Some(node_skin), Some(bound)) = (node.skin(), planned_mesh.bound_skin) {
                        if node_skin.index() != bound {
                            self.notes.push(ImportDegradationError::NodeSkinDiffersFromMeshBinding {
                                node: node.index(),
                                mesh: mesh.index(),
                                node_skin: node_skin.index(),
                                bound,
                            });
                        }
                    }

                    for primitive in mesh.primitives() {
                        let planned = planned_mesh.primitives.get(primitive.index())
                            .ok_or(GltfImportError::IndexOutOfRange(primitive.index()))?;
                        primitive_refs.push(planned.variant_for(node.skin().is_some()).name.clone());
                    }
                }

                let children = node.children()
                    .map(|child| arena.index_of.get(&child.index()).copied()
                        .ok_or(GltfImportError::IndexOutOfRange(child.index())))
                    .collect::<Result<Vec<_>, _>>()?;

                nodes.push(PlannedSceneNode { gltf_index, primitive_refs, children });
            }

            planned_scenes.push(PlannedScene {
                index: arena.index,
                asset: SubAssetType::Scene(arena.index).resolve(source)?,
                nodes,
                roots: arena.roots.clone(),
            });
        }

        // Scene nodes resolve their variant from their own skin and the planned
        // primitive; the mesh-level binding is only reported, never re-decided.

        Ok(planned_scenes)
    }

    pub(crate) fn plan_skins(
        &self,
        placement: &Placement,
        arenas: &[SceneArena],
    ) -> Result<Vec<PlannedSkin>, GltfImportError> {
        let document = self.document;
        let source = self.source;
        let mut skins = Vec::new();

        for skin_index in 0..document.skins().len() {
            let Some(usage) = placement.first_usage(skin_index) else { continue };
            let skin = document.skins().nth(skin_index)
                .ok_or(GltfImportError::IndexOutOfRange(skin_index))?;
            let arena = arenas.get(usage.scene)
                .ok_or(GltfImportError::IndexOutOfRange(usage.scene))?;
            debug_assert_eq!(arena.index, usage.scene);

            // Joints address the owning scene's node arena. A joint outside that
            // arena cannot be expressed, so it is rejected here rather than
            // surfacing as an out-of-range index during execution.
            let mut joints = Vec::with_capacity(skin.joints().len());
            for joint in skin.joints() {
                let scene_node = arena.index_of.get(&joint.index()).copied()
                    .ok_or(GltfImportError::SkinJointOutsideScene {
                        skin: skin_index,
                        joint: joint.index(),
                    })?;
                joints.push(scene_node);
            }

            skins.push(PlannedSkin {
                index: skin_index,
                scene: usage.scene,
                node: usage.node,
                asset: SubAssetType::Skin { scene: usage.scene, skin: skin_index }.resolve(source)?,
                joints,
            });
        }

        Ok(skins)
    }

    pub(crate) fn plan_animations(
        &mut self,
        placement: &Placement,
        meshes: &[PlannedMesh],
        skins: &[PlannedSkin],
    ) -> Result<Vec<PlannedAnimation>, GltfImportError> {
        let document = self.document;
        let source = self.source;
        let planned_skins: HashSet<usize> = skins.iter().map(|skin| skin.index).collect();
        let mut animations = Vec::new();

        for animation in document.animations() {
            let classification = self.classify_animation(&animation, placement);

            // One animation asset can be indexed by exactly one skin in the
            // runtime catalog, so only the first imported driven skin is baked.
            let joint = match classification.skins.iter().copied()
                .find(|skin| planned_skins.contains(skin))
            {
                Some(skin_index) => {
                    let usage = placement.first_usage(skin_index)
                        .ok_or(GltfImportError::IndexOutOfRange(skin_index))?;
                    if classification.skins.len() > 1 {
                        let ignored = classification.skins.iter().copied()
                            .filter(|skin| *skin != skin_index)
                            .collect();
                        self.notes.push(ImportDegradationError::AnimationDrivesMultipleSkins {
                            animation: animation.index(),
                            baked: skin_index,
                            ignored,
                        });
                    }
                    Some(PlannedJointTrack {
                        skin: SubAssetType::Skin { scene: usage.scene, skin: skin_index }
                            .resolve(source)?,
                        skin_index,
                        mesh_node: usage.node,
                    })
                }
                None => {
                    if let Some(&skin) = classification.skins.first() {
                        self.notes.push(ImportDegradationError::AnimationSkinNotImported {
                            animation: animation.index(),
                            skin,
                        });
                    }
                    None
                }
            };

            // Every morph primitive of every animated mesh gets its own weight
            // track: the targets and the vertex counts live on the primitive.
            let mut weights = Vec::new();
            for channel in &classification.weight_channels {
                let planned_mesh = meshes.get(channel.mesh)
                    .ok_or(GltfImportError::IndexOutOfRange(channel.mesh))?;
                for primitive in &planned_mesh.primitives {
                    let Some(deformable) = &primitive.deformable else { continue };
                    let Some(morph) = &deformable.morph else { continue };
                    weights.push(PlannedWeightTrack {
                        channel: channel.channel,
                        mesh: channel.mesh,
                        primitive: primitive.primitive,
                        mesh_asset: deformable.asset.clone(),
                        target_asset: morph.asset.clone(),
                        target_count: morph.target_count,
                    });
                }
            }

            if joint.is_none() && weights.is_empty() {
                self.notes.push(ImportDegradationError::AnimationWithoutTrack { animation: animation.index() });
                continue;
            }

            // Both tracks of one animation must share one `source`, so the scene
            // is resolved once: from the first driven skin when there is one,
            // otherwise from the node carrying the morph weights.
            let scene = classification.skins.first()
                .and_then(|skin| placement.first_usage(*skin).map(|usage| usage.scene))
                .or(classification.weight_scene)
                .unwrap_or_else(|| {
                    self.notes.push(ImportDegradationError::AnimationScopedToSceneZero {
                        animation: animation.index(),
                    });
                    0
                });

            animations.push(PlannedAnimation {
                index: animation.index(),
                scene,
                asset: SubAssetType::Animation { scene, animation: animation.index() }
                    .resolve(source)?,
                source: clip_source(scene, animation.index()),
                joint,
                weights,
            });
        }

        Ok(animations)
    }

    /// Decide what an animation drives, without reading any buffer.
    pub(crate) fn classify_animation(
        &mut self,
        animation: &gltf::Animation,
        placement: &Placement,
    ) -> AnimationClassification {
        let mut animated_nodes = HashSet::new();
        let mut weight_channels = Vec::new();
        let mut seen_meshes = HashSet::new();

        for (channel_index, channel) in animation.channels().enumerate() {
            // glTF channels always target a node; `Target::node` panics otherwise.
            let node = channel.target().node();
            if !matches!(channel.target().property(), gltf::animation::Property::MorphTargetWeights) {
                animated_nodes.insert(node.index());
                continue;
            }

            let Some(mesh) = node.mesh() else {
                self.notes.push(ImportDegradationError::AnimationWeightNodeWithoutMesh {
                    animation: animation.index(),
                    node: node.index(),
                });
                continue;
            };
            if !seen_meshes.insert(mesh.index()) {
                self.notes.push(ImportDegradationError::AnimationRepeatedWeightChannel {
                    animation: animation.index(),
                    mesh: mesh.index(),
                });
                continue;
            }

            weight_channels.push(WeightChannel {
                channel: channel_index,
                mesh: mesh.index(),
                node: node.index(),
            });
        }

        // A glTF animation may drive joints of more than one skin.
        let skins = self.document.skins()
            .filter(|skin| skin.joints().any(|joint| animated_nodes.contains(&joint.index())))
            .map(|skin| skin.index())
            .collect();

        let weight_scene = weight_channels.first()
            .and_then(|channel| placement.scene_of_node(channel.node));

        AnimationClassification { skins, weight_channels, weight_scene }
    }

    /// Plan one texture in the color space its source format can actually store.
    pub(crate) fn texture(&mut self, index: usize, requested: ColorSpace) -> Result<SubAssetRef, GltfImportError> {
        let color_space = self.effective_color_space(index, requested)?;

        if let Some(existing) = self.textures.iter()
            .find(|planned| planned.index == index && planned.color_space == color_space)
        {
            return Ok(existing.asset.clone());
        }

        let asset = SubAssetType::Texture { index, color_space }.resolve(self.source)?;
        self.textures.push(PlannedTexture { index, color_space, asset: asset.clone() });
        Ok(asset)
    }

    fn effective_color_space(
        &self,
        texture_index: usize,
        requested: ColorSpace,
    ) -> Result<ColorSpace, GltfImportError> {
        let texture = self.document.textures().nth(texture_index)
            .ok_or(GltfImportError::IndexOutOfRange(texture_index))?;
        let image_index = texture.source().index();
        let format = self.image_formats.get(image_index).copied()
            .ok_or(GltfImportError::IndexOutOfRange(image_index))?;
        Ok(resolve_color_space(requested, format))
    }

    fn mrao(&mut self, key: MraoKey) -> Result<SubAssetRef, GltfImportError> {
        if let Some(existing) = self.mraos.iter().find(|planned| planned.key == key) {
            return Ok(existing.asset.clone());
        }

        let asset = SubAssetType::MraoTexture(key).resolve(self.source)?;
        self.mraos.push(PlannedMrao { key, asset: asset.clone() });
        Ok(asset)
    }

    pub(crate) fn plan_material(&mut self, material: &gltf::Material<'_>) -> Result<PlannedMaterial, GltfImportError> {
        self.warn_unsupported_material_factors(material);

        let pbr = material.pbr_metallic_roughness();

        let diffuse = match pbr.base_color_texture() {
            Some(info) => Some(self.texture(info.texture().index(), ColorSpace::Srgb)?),
            None => None,
        };
        let normal = match material.normal_texture() {
            Some(info) => Some(self.texture(info.texture().index(), ColorSpace::Linear)?),
            None => None,
        };

        let mr_texture = pbr.metallic_roughness_texture()
            .map(|info| (info.texture().index(), info.tex_coord()));
        let ao_texture = material.occlusion_texture()
            .map(|info| (info.texture().index(), info.tex_coord()));

        for (label, tex_coord) in [
            ("metallic-roughness", mr_texture.map(|(_, tex_coord)| tex_coord)),
            ("occlusion", ao_texture.map(|(_, tex_coord)| tex_coord)),
        ] {
            if let Some(tex_coord) = tex_coord {
                if tex_coord != 0 {
                    log::warn!(
                        "{} texture uses TEXCOORD_{}; the renderer only supports TEXCOORD_0",
                        label,
                        tex_coord
                    );
                }
            }
        }

        let (mr_index, ao_index) = match (mr_texture, ao_texture) {
            (Some((mr_index, mr_tex_coord)), Some((ao_index, ao_tex_coord))) => {
                if mr_tex_coord == ao_tex_coord {
                    (Some(mr_index), Some(ao_index))
                } else {
                    self.notes.push(ImportDegradationError::OcclusionTexCoordMismatch {
                        material: material.index(),
                    });
                    (Some(mr_index), None)
                }
            }
            (Some((mr_index, _)), None) => (Some(mr_index), None),
            (None, Some((ao_index, _))) => (None, Some(ao_index)),
            (None, None) => (None, None),
        };

        let mrao = if mr_index.is_some() || ao_index.is_some() {
            Some(self.mrao(MraoKey { mr: mr_index, ao: ao_index })?)
        } else {
            None
        };

        Ok(PlannedMaterial { diffuse, normal, mrao })
    }

    fn warn_unsupported_material_factors(&mut self, material: &gltf::Material<'_>) {
        const EPSILON: f32 = 1e-6;

        let material_key = material.index().unwrap_or(usize::MAX);
        if !self.warned_materials.insert(material_key) {
            return;
        }

        let material_index = material.index()
            .map(|index| index.to_string())
            .unwrap_or_else(|| String::from("<default>"));
        let material_name = material.name().unwrap_or("<unnamed>");
        let pbr = material.pbr_metallic_roughness();

        let metallic_factor = pbr.metallic_factor();
        if (metallic_factor - 1.0).abs() > EPSILON {
            log::warn!(
                "glTF material {} (name: {}) uses unsupported metallicFactor {}; the value will be ignored",
                material_index,
                material_name,
                metallic_factor
            );
        }

        let roughness_factor = pbr.roughness_factor();
        if (roughness_factor - 1.0).abs() > EPSILON {
            log::warn!(
                "glTF material {} (name: {}) uses unsupported roughnessFactor {}; the value will be ignored",
                material_index,
                material_name,
                roughness_factor
            );
        }

        if let Some(occlusion_texture) = material.occlusion_texture() {
            let occlusion_strength = occlusion_texture.strength();
            if (occlusion_strength - 1.0).abs() > EPSILON {
                log::warn!(
                    "glTF material {} (name: {}) uses unsupported occlusion strength {}; the value will be ignored",
                    material_index,
                    material_name,
                    occlusion_strength
                );
            }
        }
    }
}
