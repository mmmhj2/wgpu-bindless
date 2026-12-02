//! Primitive import: geometry streams, skinning attributes and material slots.

use crate::asset::asset_types::{
    animation_asset::{MorphTarget, VertexMorphTargetAsset, MAX_MORPH_TARGETS},
    deformable_mesh_asset::DeformableMeshAsset,
    static_mesh_asset::{StaticMeshAsset, StaticMeshMaterial},
};
use crate::asset::importer::vertex_reconditioner::{NormalRecalculator, TangentRecalculator};

use super::common::GltfImportError;
use super::importer::GltfImporter;
use super::naming::SubAssetType;
use super::texture::MraoKey;

/// glTF attribute names of the morph target slots, in layout order.
const MORPH_ATTRIBUTE_NAMES: [&str; MorphTarget::CHANNEL_COUNT] =
    ["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "COLOR_0"];

/// Attribute columns imported from one primitive.
///
/// Missing columns stay `None` (the mesh's streams descriptor reflects that).
/// 
/// Normals and tangents are the are always recalculated instead.
struct ImportedAttributes {
    color: Option<Vec<[f32; 4]>>,
    normal: Option<Vec<[f32; 3]>>,
    tangent: Option<Vec<[f32; 4]>>,
    uv0: Option<Vec<[f32; 2]>>,
    /// The source lacks normals, and they are recalculated from winding.
    needs_normals: bool,
    /// The source lacks tangents, and they are recalculated from UVs.
    needs_tangents: bool,
}

impl GltfImporter {
    /// Whether a primitive carries the skinning attributes the compute shader
    /// consumes.
    pub(super) fn has_skinning_attributes(primitive: &gltf::Primitive) -> bool {
        let mut joints = false;
        let mut weights = false;
        for (semantic, _) in primitive.attributes() {
            match semantic {
                gltf::Semantic::Joints(0) => joints = true,
                gltf::Semantic::Weights(0) => weights = true,
                _ => {}
            }
        }
        joints && weights
    }

    /// Whether a primitive has any morph target.
    pub(super) fn has_morph_targets(primitive: &gltf::Primitive) -> bool {
        primitive.morph_targets().len() > 0
    }

    fn construct_position_buffer (
        primitive: &gltf::Primitive,
        buffers: &[gltf::buffer::Data]
    ) -> Vec<[f32; 3]> {
        let mut position_buffer: Vec<[f32; 3]> = Vec::new();

        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        if let Some(iter) = reader.read_positions() {
           for vertex_position in iter {
               position_buffer.push(vertex_position);
           }
       }

        position_buffer
    }

    /// Attribute columns imported from one primitive.
    ///
    /// See [`ImportedAttributes`] above the impl block.
    fn construct_attribute_streams (
        primitive: &gltf::Primitive,
        buffers: &[gltf::buffer::Data]
    ) -> ImportedAttributes {
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

        let color = reader.read_colors(0).map(|colors| colors.into_rgba_f32().collect::<Vec<[f32; 4]>>());
        if color.is_none() {
            log::warn!("Imported mesh does not have vertex color, or the vertex color is not located at set 0. The color column stays absent and defaults to white at draw time.")
        }

        let (normal, needs_normals) = match reader.read_normals() {
            Some(iter) => (Some(iter.collect::<Vec<[f32; 3]>>()), false),
            None => {
                log::warn!("Imported mesh does not have vertex normal. It will be recalculated from the triangle winding.");
                (None, true)
            }
        };

        let uv0 = reader.read_tex_coords(0).map(|texcoords| texcoords.into_f32().collect::<Vec<[f32; 2]>>());
        if uv0.is_none() {
            log::warn!("Imported mesh does not have texture coordinate, or the texcoord is not located at set 0. The uv0 column stays absent and defaults to the zero vector at draw time.")
        }

        let (tangent, needs_tangents) = match reader.read_tangents() {
            Some(iter) => (Some(iter.collect::<Vec<[f32; 4]>>()), false),
            None => {
                log::info!("Imported mesh does not have vertex tangent. It will be automatically calculated from the texture coordinates.");
                (None, true)
            }
        };

        ImportedAttributes { color, normal, tangent, uv0, needs_normals, needs_tangents }
    }

    fn construct_index_buffer (
        primitive: &gltf::Primitive,
        buffers: &[gltf::buffer::Data]
    ) -> Option<Vec<u32>> {
        let mut indices = Vec::new();

        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let iter = reader.read_indices()?;
        for i in iter.into_u32() {
            indices.push(i);
        }

        Some(indices)
    }

    pub(crate) fn import_from_gltf_primitive(
        importer: &mut GltfImporter,
        primitive: &gltf::Primitive,
        buffers: &[gltf::buffer::Data]
    ) -> Result<StaticMeshAsset, GltfImportError> {
        let position_buffer = Self::construct_position_buffer(primitive, buffers);
        let attributes = Self::construct_attribute_streams(primitive, buffers);
        let index_buffer = Self::construct_index_buffer(primitive, buffers);
        let vertex_draw_count = match index_buffer.as_ref() {
            Some(b) => b.len(),
            None => position_buffer.len()
        } as u32;

        let mut ret = StaticMeshAsset {
            position: position_buffer,
            color: attributes.color,
            normal: attributes.normal,
            tangent: attributes.tangent,
            uv0: attributes.uv0,
            vi: index_buffer,
            material: StaticMeshMaterial {
                diffuse_texture_name: None,
                normal_texture_name: None,
                mrao_texture_name: None
            },
            vertex_draw_count,
            vertex_color_scale: [1.0; 4]
        };

        // Process the materials
        let material = primitive.material();
        Self::warn_unsupported_material_factors(importer, &material);
        let pbr_material = material.pbr_metallic_roughness();

        ret.material.diffuse_texture_name = if let Some(base_color_texture) = pbr_material.base_color_texture() {
            let texture_name = GltfImporter::generate_subasset_name(
                &importer.path,
                SubAssetType::Texture(base_color_texture.texture().index())
            )?.into_string().map_err(|_| GltfImportError::InvalidSubresourceName(importer.path.to_path_buf()))?;
            importer.color_textures.insert(base_color_texture.texture().index());
            Some(texture_name)
        } else {
            None
        };

        ret.material.normal_texture_name = if let Some(normal_texture) = material.normal_texture() {
            let texture_name = GltfImporter::generate_subasset_name(
                &importer.path,
                SubAssetType::Texture(normal_texture.texture().index())
            )?.into_string().map_err(|_| GltfImportError::InvalidSubresourceName(importer.path.to_path_buf()))?;
            importer.normal_textures.insert(normal_texture.texture().index());
            Some(texture_name)
        } else {
            None
        };

        let mr_texture = pbr_material.metallic_roughness_texture()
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
                    log::warn!(
                        "metallic-roughness and occlusion textures use different TEXCOORD sets; occlusion will be ignored"
                    );
                    (Some(mr_index), None)
                }
            }
            (Some((mr_index, _)), None) => (Some(mr_index), None),
            (None, Some((ao_index, _))) => (None, Some(ao_index)),
            (None, None) => (None, None),
        };

        if mr_index.is_some() || ao_index.is_some() {
            let key = MraoKey { mr: mr_index, ao: ao_index };
            importer.mrao_requests.insert(key);
            ret.material.mrao_texture_name = Some(
                GltfImporter::generate_subasset_name(
                    &importer.path,
                    SubAssetType::MraoTexture(key)
                )?.into_string().map_err(|_| GltfImportError::InvalidSubresourceName(importer.path.to_path_buf()))?
            );
        }

        // Normals must exist before tangents: the tangent solver orthogonalizes
        // against the vertex normal.
        if attributes.needs_normals {
            ret.normal = Some(vec![[0.0; 3]; ret.position.len()]);
            ret.recalculate_normals()?;
        }
        if attributes.needs_tangents {
            if ret.uv0.is_some() {
                ret.tangent = Some(vec![[0.0, 0.0, 0.0, 1.0]; ret.position.len()]);
                ret.recalculate_tangents()?;
            } else {
                log::info!("Imported mesh has neither tangents nor texture coordinates. The tangent column stays absent and defaults at draw time.");
            }
        }

        // Finalize vertex data (e.g. vertex color scaling) for zero-copy upload.
        ret.recondition();

        Ok(ret)
    }

    /// Import the morph targets of one primitive as a [`VertexMorphTargetAsset`].
    ///
    /// `mesh_name` is the name of the [`DeformableMeshAsset`] the targets belong to.
    pub(crate) fn import_morph_targets(
        primitive: &gltf::Primitive,
        buffers: &[gltf::buffer::Data],
        mesh_name: String,
        default_weights: Option<&[f32]>,
    ) -> Result<VertexMorphTargetAsset, GltfImportError> {
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let vertex_count = reader.read_positions().map_or(0, Iterator::count);

        let declared_count = reader.read_morph_targets().len();
        if declared_count > MAX_MORPH_TARGETS {
            log::warn!(
                "Mesh {mesh_name} has {declared_count} morph targets; only the first {MAX_MORPH_TARGETS} are imported."
            );
        }

        let mut targets = Vec::with_capacity(declared_count.min(MAX_MORPH_TARGETS));
        for (index, (positions, normals, tangents)) in reader
            .read_morph_targets()
            .enumerate()
            .take(MAX_MORPH_TARGETS)
        {
            let target = MorphTarget {
                position: positions.map(Iterator::collect),
                normal: normals.map(Iterator::collect),
                tangent: tangents.map(Iterator::collect),
                // TODO: support more morph targets
                texcoord0: None,
                color0: None,
            };

            for (channel, attribute) in MORPH_ATTRIBUTE_NAMES.iter().enumerate() {
                let Some(actual) = target.attribute_vertex_count(channel) else { continue };
                if actual != vertex_count {
                    return Err(GltfImportError::MorphTargetCountMismatch {
                        mesh: mesh_name,
                        target: index,
                        attribute,
                        expected: vertex_count,
                        actual,
                    });
                }
            }

            targets.push(target);
        }

        // `mesh.weights` is the static base shape; the number of weights must
        // match the number of targets that were actually imported.
        let default_weights = default_weights.map(|weights| {
            if weights.len() != targets.len() {
                log::warn!(
                    "mesh.weights of {mesh_name} has {} entries but {} morph targets were imported; the base weights are padded with zero.",
                    weights.len(),
                    targets.len()
                );
            }
            let mut weights = weights.to_vec();
            weights.resize(targets.len(), 0.0);
            weights
        });

        Ok(VertexMorphTargetAsset {
            mesh: mesh_name,
            targets,
            default_weights,
        })
    }

    /// Warn about nodes that override the morph weights of `mesh`.
    ///
    /// Only `mesh.weights` is supported as the static base shape. A per-node
    /// override would make two instances of one mesh differ, which the asset
    /// model cannot express yet, so the override is ignored.
    pub(super) fn warn_about_node_weight_overrides(document: &gltf::Document, mesh: &gltf::Mesh) {
        let mesh_weights = mesh.weights();
        for node in document.nodes() {
            let Some(node_weights) = node.weights() else { continue };
            let Some(node_mesh) = node.mesh() else { continue };
            if node_mesh.index() != mesh.index() {
                continue;
            }
            if mesh_weights != Some(node_weights) {
                log::warn!(
                    "Node '{}' overrides the morph weights of mesh {}; the override is ignored and `mesh.weights` is used as the base shape.",
                    node.name().unwrap_or("<unnamed>"),
                    mesh.index()
                );
            }
        }
    }

    /// Import a primitive as a [`DeformableMeshAsset`].
    ///
    /// The rest pose is imported exactly like a static primitive, then every
    /// absent attribute column is materialized with its default value:
    /// animated meshes must carry the full descriptor, because the
    /// deformation stages read and write each per-attribute stream (see
    /// [`renderer::pipeline::vertex_streams`]).
    ///
    /// A primitive with morph targets but no `JOINTS_0` / `WEIGHTS_0` produces
    /// `skinning: None`. Such a mesh is only ever driven by the morph stage, so
    /// it does not carry a skinning stream at all.
    pub(crate) fn import_skinned_from_gltf_primitive(
        importer: &mut GltfImporter,
        primitive: &gltf::Primitive,
        buffers: &[gltf::buffer::Data],
        skin_name: Option<String>,
        morph_target: Option<String>,
    ) -> Result<DeformableMeshAsset, GltfImportError> {
        let mut restpose = Self::import_from_gltf_primitive(importer, primitive, buffers)?;
        restpose.materialize_default_attributes();

        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let joints = reader.read_joints(0).map(|joints| joints.into_u16().collect::<Vec<[u16; 4]>>());
        let weights = reader.read_weights(0).map(|weights| weights.into_f32().collect::<Vec<[f32; 4]>>());

        let skinning = match (joints, weights) {
            (Some(joints), Some(weights)) => {
                assert_eq!(
                    joints.len(),
                    weights.len(),
                    "JOINTS_0 and WEIGHTS_0 must have the same element count."
                );
                assert_eq!(
                    joints.len(),
                    restpose.position.len(),
                    "skinning attributes must have one entry per vertex."
                );

                Some({
                    let mut bone_indices: Vec<[u32; 4]> = Vec::with_capacity(joints.len());
                    let mut bone_weights: Vec<[f32; 4]> = Vec::with_capacity(joints.len());
                    for (joint, weight) in joints.iter().zip(weights.iter()) {
                        let (indices, weights) = Self::normalize_skinning_weights(joint, weight);
                        bone_indices.push(indices);
                        bone_weights.push(weights);
                    }
                    (bone_indices, bone_weights)
                })
            }
            // Morph-only primitive: neither attribute is present, and the mesh
            // has nothing that could skin it.
            (None, None) if Self::has_morph_targets(primitive) => None,
            _ => return Err(GltfImportError::MissingSkinningAttributes),
        };

        Ok(DeformableMeshAsset { skin: skin_name, morph_target, restpose, skinning })
    }

    /// Keep the four strongest influences and renormalize their weights.
    ///
    /// glTF allows more than four influences per vertex, but the compute shader
    /// only reads four. Renormalizing after the cut keeps the deformation from
    /// shrinking the mesh. Returns the normalized `(bone indices, bone
    /// weights)` pair.
    fn normalize_skinning_weights(indices: &[u16; 4], weights: &[f32; 4]) -> ([u32; 4], [f32; 4]) {
        let mut influences: [(u32, f32); 4] = [
            (indices[0] as u32, weights[0].max(0.0)),
            (indices[1] as u32, weights[1].max(0.0)),
            (indices[2] as u32, weights[2].max(0.0)),
            (indices[3] as u32, weights[3].max(0.0)),
        ];
        influences.sort_by(|a, b| b.1.total_cmp(&a.1));

        let sum: f32 = influences.iter().map(|(_, weight)| weight).sum();
        if sum <= f32::EPSILON {
            // Degenerate input: bind the vertex to the first joint instead of
            // letting it collapse to the origin.
            return ([0; 4], [1.0, 0.0, 0.0, 0.0]);
        }

        let mut bone_indices = [0u32; 4];
        let mut bone_weights = [0f32; 4];
        for (slot, (index, weight)) in influences.iter().enumerate() {
            bone_indices[slot] = *index;
            bone_weights[slot] = weight / sum;
        }
        (bone_indices, bone_weights)
    }

    fn warn_unsupported_material_factors(importer: &mut GltfImporter, material: &gltf::Material) {
        const EPSILON: f32 = 1e-6;

        let material_key = material.index().unwrap_or(usize::MAX);
        if !importer.warned_materials.insert(material_key) {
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
