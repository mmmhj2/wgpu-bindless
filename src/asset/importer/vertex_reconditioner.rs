use cgmath::{InnerSpace, Zero};

/// Errors from recalculating vertex tangents.
#[derive(Debug, thiserror::Error)]
pub enum ReconditionerError {
    #[error("position buffer has {0} vertices, which is not a multiple of 3")]
    NonTriangularPositions(usize),
    #[error("index buffer has {0} indices, which is not a multiple of 3")]
    NonTriangularIndices(usize),
}

/// Position and index streams shared by every reconditioning pass.
pub trait VertexReconditionable {
    fn get_position_buffer(&self) -> &Vec<[f32; 3]>;
    fn get_index_buffer(&self) -> Option<&Vec<u32>>;
}

/// Recompute normalized vertex normals from the triangle winding.
pub trait NormalRecalculator : VertexReconditionable {
    /// Normal column. The implementor materializes one entry per position
    /// before recalculation runs (the importer fills the column first).
    fn get_normal_buffer_mut(&mut self) -> &mut Vec<[f32; 3]>;

    /// Recompute normalized vertex normals from the triangle winding.
    ///
    /// Face normals are weighted by their triangle surface.
    /// Vertices that no triangle references keep their existing normal.
    ///
    /// Triangles are assumed to be wound counterclockwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use rust_renderer::asset::asset_types::static_mesh_asset::{
    ///     StaticMeshAsset, StaticMeshMaterial,
    /// };
    /// use rust_renderer::asset::importer::vertex_reconditioner::NormalRecalculator;
    ///
    /// # fn mesh(position: Vec<[f32; 3]>, vi: Option<Vec<u32>>) -> StaticMeshAsset {
    /// #     let count = position.len();
    /// #     StaticMeshAsset {
    /// #         position,
    /// #         color: None,
    /// #         normal: Some(vec![[0.0; 3]; count]),
    /// #         tangent: Some(vec![[0.0; 4]; count]),
    /// #         uv0: Some(vec![[0.0; 2]; count]),
    /// #         vi,
    /// #         material: StaticMeshMaterial {
    /// #             diffuse_texture_name: None,
    /// #             normal_texture_name: None,
    /// #             mrao_texture_name: None,
    /// #         },
    /// #         vertex_draw_count: count as u32,
    /// #         vertex_color_scale: [1.0; 4],
    /// #     }
    /// # }
    /// # fn triangle() -> Vec<[f32; 3]> {
    /// #     vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    /// # }
    /// // Counterclockwise in the XY plane faces +Z.
    /// let mut indexed = mesh(triangle(), Some(vec![0, 1, 2]));
    /// indexed.recalculate_normals().expect("the triangle is wound counterclockwise");
    /// assert_eq!(indexed.normal, Some(vec![[0.0, 0.0, 1.0]; 3]));
    ///
    /// // The unindexed path reads consecutive triples of positions.
    /// let mut unindexed = mesh(triangle(), None);
    /// unindexed.recalculate_normals().expect("the triangle is wound counterclockwise");
    /// assert_eq!(unindexed.normal, Some(vec![[0.0, 0.0, 1.0]; 3]));
    /// ```
    ///
    /// Because the face normals are accumulated weighted by triangle area, a
    /// vertex shared by two faces keeps the normal of the larger one:
    ///
    /// ```
    /// use rust_renderer::asset::asset_types::static_mesh_asset::{
    ///     StaticMeshAsset, StaticMeshMaterial,
    /// };
    /// use rust_renderer::asset::importer::vertex_reconditioner::NormalRecalculator;
    ///
    /// # fn mesh(position: Vec<[f32; 3]>, vi: Vec<u32>) -> StaticMeshAsset {
    /// #     let count = position.len();
    /// #     StaticMeshAsset {
    /// #         position,
    /// #         color: None,
    /// #         normal: Some(vec![[0.0; 3]; count]),
    /// #         tangent: Some(vec![[0.0; 4]; count]),
    /// #         uv0: Some(vec![[0.0; 2]; count]),
    /// #         vi: Some(vi),
    /// #         material: StaticMeshMaterial {
    /// #             diffuse_texture_name: None,
    /// #             normal_texture_name: None,
    /// #             mrao_texture_name: None,
    /// #         },
    /// #         vertex_draw_count: count as u32,
    /// #         vertex_color_scale: [1.0; 4],
    /// #     }
    /// # }
    /// // Vertex 0 is shared by a large +Z triangle and a small -Z triangle.
    /// let mut mesh = mesh(
    ///     vec![
    ///         [0.0, 0.0, 0.0],
    ///         [2.0, 0.0, 0.0],
    ///         [0.0, 2.0, 0.0],
    ///         [0.5, 0.0, 0.0],
    ///         [0.0, 0.5, 0.0],
    ///     ],
    ///     vec![0, 1, 2, 0, 4, 3],
    /// );
    /// mesh.recalculate_normals().expect("both triangles are wound counterclockwise");
    ///
    /// let normals = mesh.normal.expect("the normal column exists");
    /// assert_eq!(normals[0], [0.0, 0.0, 1.0], "the large face dominates the shared vertex");
    /// assert_eq!(normals[3], [0.0, 0.0, -1.0], "the small face keeps its own normal");
    /// ```
    fn recalculate_normals(&mut self) -> Result<(), ReconditionerError> {
        // Collect the positions first so the exclusive normal-column borrow
        // below does not conflict with the position borrow.
        let positions: Vec<cgmath::Vector3<f32>> = self
            .get_position_buffer()
            .iter()
            .map(|position| (*position).into())
            .collect();

        let triangles: Vec<[usize; 3]> = match self.get_index_buffer() {
            Some(indices) => {
                if !indices.len().is_multiple_of(3) {
                    return Err(ReconditionerError::NonTriangularIndices(indices.len()));
                }
                indices
                    .chunks_exact(3)
                    .map(|triangle| [triangle[0] as usize, triangle[1] as usize, triangle[2] as usize])
                    .collect()
            }
            None => {
                if !positions.len().is_multiple_of(3) {
                    return Err(ReconditionerError::NonTriangularPositions(positions.len()));
                }
                (0..positions.len())
                    .collect::<Vec<_>>()
                    .chunks_exact(3)
                    .map(|triangle| [triangle[0], triangle[1], triangle[2]])
                    .collect()
            }
        };

        let mut accumulated = vec![cgmath::Vector3::<f32>::zero(); positions.len()];
        for [a, b, c] in triangles {
            let face = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
            accumulated[a] += face;
            accumulated[b] += face;
            accumulated[c] += face;
        }

        for (normal, accumulated) in self.get_normal_buffer_mut().iter_mut().zip(accumulated) {
            if accumulated.magnitude2() > 0.0 {
                *normal = accumulated.normalize().into();
            }
        }

        Ok(())
    }
}

/// Recompute vertex tangents from positions, normals and UVs.
pub trait TangentRecalculator : VertexReconditionable {
    /// Normal column the solver orthogonalizes against.
    fn get_normal_buffer(&self) -> &Vec<[f32; 3]>;
    /// UV0 column the solver reads winding from. `None` when the mesh has no
    /// UVs at all.
    fn get_uv0_buffer(&self) -> Option<&Vec<[f32; 2]>>;
    /// Tangent column. The implementor materializes one entry per position
    /// before recalculation runs (the importer fills the column first).
    fn get_tangent_buffer_mut(&mut self) -> &mut Vec<[f32; 4]>;

    /// Performs Gram-Schmidt normalization and write tangent attribute
    fn renormalize_and_write(&mut self, tangents1: Vec<cgmath::Vector3<f32>>, tangents2: Vec<cgmath::Vector3<f32>>) {
        // Collect the normals first so the exclusive tangent-column borrow
        // below does not conflict with the normal borrow.
        let normals: Vec<cgmath::Vector3<f32>> = self
            .get_normal_buffer()
            .iter()
            .map(|normal| (*normal).into())
            .collect();

        for i in 0..self.get_tangent_buffer_mut().len()
        {
            let n = normals[i];
            let t = tangents1[i];

            // Gram-Schmidt orthogonalize
            let tgt: [f32; 3] = cgmath::InnerSpace::normalize(t - n * cgmath::dot(n, t) ).into();
            let w = if cgmath::dot(n.cross(t), tangents2[i]) < 0.0 { -1.0 } else { 1.0 };
            // Calculate handedness
            self.get_tangent_buffer_mut()[i] = [tgt[0], tgt[1], tgt[2], w];
        }
    }

    fn solve_direction(
        v: [cgmath::Vector3<f32>; 3],
        w: [cgmath::Vector2<f32>; 3]
    ) -> (cgmath::Vector3<f32>, cgmath::Vector3<f32>) {
        let x1 = v[1].x - v[0].x;
        let x2 = v[2].x - v[0].x;
        let y1 = v[1].y - v[0].y;
        let y2 = v[2].y - v[0].y;
        let z1 = v[1].z - v[0].z;
        let z2 = v[2].z - v[0].z;
        
        let s1 = w[1].x - w[0].x;
        let s2 = w[2].x - w[0].x;
        let t1 = w[1].y - w[0].y;
        let t2 = w[2].y - w[0].y;
        
        let r = 1.0f32 / (s1 * t2 - s2 * t1);
        let sdir = cgmath::vec3((t2 * x1 - t1 * x2) * r, (t2 * y1 - t1 * y2) * r,
                (t2 * z1 - t1 * z2) * r);
        let tdir = cgmath::vec3((s1 * x2 - s2 * x1) * r, (s1 * y2 - s2 * y1) * r,
                (s1 * z2 - s2 * z1) * r);

        (sdir, tdir)
    }

    fn recalculate_tangents_unindexed(&self) -> Result<(Vec<cgmath::Vector3<f32>>, Vec<cgmath::Vector3<f32>>), ReconditionerError>{
        let position = self.get_position_buffer();
        let uv0 = self
            .get_uv0_buffer()
            .expect("the caller checks the UV column before reaching here");

        if !position.len().is_multiple_of(3) {
            return Err(ReconditionerError::NonTriangularPositions(position.len()));
        }

        let mut tangents1 = Vec::new();
        tangents1.resize(position.len(), cgmath::Vector3::<f32>::zero());
        let mut tangents2 = Vec::new();
        tangents2.resize(position.len(), cgmath::Vector3::<f32>::zero());

        for i in (0..position.len()).step_by(3) {
            let v: [cgmath::Vector3<f32>; 3] = [
                position[i].into(),
                position[i+1].into(),
                position[i+2].into()
            ];
            let w: [cgmath::Vector2<f32>; 3] = [
                uv0[i].into(),
                uv0[i+1].into(),
                uv0[i+2].into()
            ];

            let (sdir, tdir) = Self::solve_direction(v, w);

            tangents1[i] = sdir;
            tangents1[i+1] = sdir;
            tangents1[i+2] = sdir;

            tangents2[i] = tdir;
            tangents2[i+1] = tdir;
            tangents2[i+2] = tdir;
        }

        Ok((tangents1, tangents2))
    }

    fn recalculate_tangents_indexed(&self)  -> Result<(Vec<cgmath::Vector3<f32>>, Vec<cgmath::Vector3<f32>>), ReconditionerError> {
        let index_buffer = self.get_index_buffer()
            .ok_or(ReconditionerError::NonTriangularIndices(0))?;

        if index_buffer.len() % 3 != 0 {
            return Err(ReconditionerError::NonTriangularIndices(index_buffer.len()));
        }

        let position = self.get_position_buffer();
        let uv0 = self
            .get_uv0_buffer()
            .expect("the caller checks the UV column before reaching here");

        let mut tangents1 = Vec::new();
        tangents1.resize(position.len(), cgmath::Vector3::<f32>::zero());
        let mut tangents2 = Vec::new();
        tangents2.resize(position.len(), cgmath::Vector3::<f32>::zero());

        for i in (0..index_buffer.len()).step_by(3) {
            let v: [cgmath::Vector3<f32>; 3] = [
                position[index_buffer[i] as usize].into(),
                position[index_buffer[i+1] as usize].into(),
                position[index_buffer[i+2] as usize].into()
            ];
            let w: [cgmath::Vector2<f32>; 3] = [
                uv0[index_buffer[i] as usize].into(),
                uv0[index_buffer[i+1] as usize].into(),
                uv0[index_buffer[i+2] as usize].into()
            ];

            let (sdir, tdir) = Self::solve_direction(v, w);
            
            tangents1[index_buffer[i] as usize] += sdir;
            tangents1[index_buffer[i+1] as usize] += sdir;
            tangents1[index_buffer[i+2] as usize] += sdir;

            tangents2[index_buffer[i] as usize] += tdir;
            tangents2[index_buffer[i+1] as usize] += tdir;
            tangents2[index_buffer[i+2] as usize] += tdir;
        }

        Ok((tangents1, tangents2))
    }

    /// Clear and recalculate tangents of all vertices.
    /// 
    /// This method relies on correct normals and texcoords of vertices,
    /// asserting that the triangles are wound counterclockwise.
    /// 
    /// A mesh without a UV column has no meaningful tangents: the call is a
    /// no-op and the tangent column keeps its default value.
    /// 
    /// Uses the algorithm presented in
    /// https://terathon.com/blog/tangent-space.html
    ///
    /// # Examples
    ///
    /// ```
    /// use rust_renderer::asset::asset_types::static_mesh_asset::{
    ///     StaticMeshAsset, StaticMeshMaterial,
    /// };
    /// use rust_renderer::asset::importer::vertex_reconditioner::TangentRecalculator;
    ///
    /// # fn mesh(vi: Option<Vec<u32>>, uv0: Option<Vec<[f32; 2]>>) -> StaticMeshAsset {
    /// #     StaticMeshAsset {
    /// #         position: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    /// #         color: None,
    /// #         normal: Some(vec![[1.0, 0.0, 0.0]; 3]),
    /// #         tangent: Some(vec![[0.0, 0.0, 0.0, 1.0]; 3]),
    /// #         uv0,
    /// #         vi,
    /// #         material: StaticMeshMaterial {
    /// #             diffuse_texture_name: None,
    /// #             normal_texture_name: None,
    /// #             mrao_texture_name: None,
    /// #         },
    /// #         vertex_draw_count: 3,
    /// #         vertex_color_scale: [1.0; 4],
    /// #     }
    /// # }
    /// # fn uvs() -> Vec<[f32; 2]> {
    /// #     vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// # }
    /// // The UV winding decides the tangent direction; both paths agree.
    /// let mut indexed = mesh(Some(vec![0, 1, 2]), Some(uvs()));
    /// indexed.recalculate_tangents().expect("the triangle has normals, tangents and uvs");
    /// assert_eq!(indexed.tangent, Some(vec![[0.0, 1.0, 0.0, 1.0]; 3]));
    ///
    /// let mut unindexed = mesh(None, Some(uvs()));
    /// unindexed.recalculate_tangents().expect("the triangle has normals, tangents and uvs");
    /// assert_eq!(unindexed.tangent, Some(vec![[0.0, 1.0, 0.0, 1.0]; 3]));
    ///
    /// // A mesh without a UV column has no meaningful tangents: the call is a
    /// // no-op and the tangent column keeps its default value.
    /// let mut without_uvs = mesh(None, None);
    /// without_uvs.recalculate_tangents().expect("a mesh without uvs skips tangents");
    /// assert_eq!(
    ///     without_uvs.tangent,
    ///     Some(vec![[0.0, 0.0, 0.0, 1.0]; 3]),
    ///     "the tangent column must stay untouched"
    /// );
    /// ```
    fn recalculate_tangents(&mut self) -> Result<(), ReconditionerError> {
        if self.get_uv0_buffer().is_none() {
            return Ok(());
        }

        let (t1, t2) = match self.get_index_buffer() {
            Some(_) => self.recalculate_tangents_indexed()?,
            None => self.recalculate_tangents_unindexed()?
        };
        self.renormalize_and_write(t1, t2);
        Ok(())
    }
}

/// Apply a per-channel scale to the vertex color column.
pub trait VertexColorApplyScale {
    /// Color column, `None` on a mesh without colors.
    fn get_color_buffer_mut(&mut self) -> Option<&mut Vec<[f32; 4]>>;

    fn rescale_vertex_color(&mut self, scale: [f32; 4]) {
        if let Some(colors) = self.get_color_buffer_mut() {
            for v in colors {
                for i in 0..4 {
                    v[i] *= scale[i]
                }
            }
        }
    }
}
