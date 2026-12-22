//! Read-only runtime view of a [`SceneAsset`] hierarchy.
//!
//! The asset stores local transforms only. This module validates the tree,
//! computes world transforms once during construction, and exposes read-only
//! accessors. Any scene change requires rebuilding the graph (and the renderer
//! instances derived from it).

use std::collections::HashMap;

use nalgebra::Matrix4;

use crate::asset::asset_types::scene_asset::SceneAsset;

/// One node of the runtime scene graph.
#[derive(Debug)]
pub struct SceneNode {
    name: Option<String>,
    local_transform: Matrix4<f32>,
    world_transform: Matrix4<f32>,
    parent: Option<usize>,
    children: Vec<usize>,
    mesh_subasset_names: Vec<String>,
}

impl SceneNode {
    pub fn name(&self) -> Option<&str> { self.name.as_deref() }
    pub fn local_transform(&self) -> &Matrix4<f32> { &self.local_transform }
    pub fn world_transform(&self) -> &Matrix4<f32> { &self.world_transform }
    pub fn parent(&self) -> Option<usize> { self.parent }
    pub fn children(&self) -> &[usize] { &self.children }
    pub fn mesh_subasset_names(&self) -> &[String] { &self.mesh_subasset_names }
}

/// A mesh primitive referenced by a scene node.
#[derive(Debug, Clone, Copy)]
pub struct MeshInstanceRef<'a> {
    /// Index of the owning node in [`SceneGraph::nodes`].
    pub node_index: usize,
    /// Static-mesh or deformable-mesh subasset name (one per primitive).
    pub mesh_subasset_name: &'a str,
    /// World matrix of the owning node, column-major.
    pub world_matrix: [[f32; 4]; 4],
}

/// Read-only runtime hierarchy built from a [`SceneAsset`].
///
/// World transforms are computed exactly once in [`SceneGraph::from_asset`].
/// There is intentionally no mutation API: rebuilding the graph is the only
/// way to reflect a scene change.
#[derive(Debug)]
pub struct SceneGraph {
    nodes: Vec<SceneNode>,
    roots: Vec<usize>,
}

/// Planned draw units for one scene, grouped by mesh primitive.
/// 
/// If the mesh primitive cannot be instanced (e.g. skinned mesh), the batch
/// will be split up before uploading.
#[derive(Debug)]
pub struct MeshBatchPlan<'a> {
    pub mesh_subasset_name: &'a str,
    pub world_matrices: Vec<[[f32; 4]; 4]>,
}

/// Group mesh instances by primitive name, preserving the extraction order.
fn plan_batches<'a>(graph: &'a SceneGraph) -> Vec<MeshBatchPlan<'a>> {
    let mut plans: Vec<MeshBatchPlan<'a>> = Vec::new();
    let mut index_of: HashMap<&'a str, usize> = HashMap::new();

    for instance in graph.mesh_instances() {
        let index = match index_of.get(instance.mesh_subasset_name) {
            Some(&index) => index,
            None => {
                let index = plans.len();
                index_of.insert(instance.mesh_subasset_name, index);
                plans.push(MeshBatchPlan {
                    mesh_subasset_name: instance.mesh_subasset_name,
                    world_matrices: Vec::new(),
                });
                index
            }
        };
        plans[index].world_matrices.push(instance.world_matrix);
    }

    plans
}

impl SceneGraph {
    /// Build the runtime graph and compute every world transform.
    ///
    /// Panics if the asset hierarchy is malformed: an index is out of range, a
    /// node has multiple parents, a root is also a child, roots are duplicated,
    /// or a node is not reachable from any root.
    ///
    /// # Examples
    ///
    /// ```
    /// use rust_renderer::asset::asset_types::scene_asset::{SceneAsset, SceneNodeAsset};
    /// use rust_renderer::renderer::scene::graph::SceneGraph;
    /// # use rust_renderer::renderer::scene::graph::__doctest_helpers::*;
    /// // A transform-only root with one child that carries a mesh.
    /// let asset = SceneAsset {
    ///     nodes: vec![
    ///         node("root", translation(10.0, 0.0, 0.0), &[], &[1]),
    ///         node("child", translation(0.0, 2.0, 0.0), &["mesh.a"], &[]),
    ///     ],
    ///     roots: vec![0],
    /// };
    ///
    /// let graph = SceneGraph::from_asset(&asset);
    ///
    /// assert_eq!(graph.node_count(), 2);
    /// assert_eq!(graph.roots().len(), 1);
    /// assert_eq!(graph.roots()[0], 0);
    /// // The transform-only root emits no mesh instance.
    /// assert_eq!(graph.mesh_instance_count(), 1);
    ///
    /// // World transforms compose every local transform from the root down.
    /// let world = AsRef::<[[f32; 4]; 4]>::as_ref(graph.node(1).world_transform());
    /// assert_translation(world, [10.0, 2.0, 0.0]);
    /// ```
    pub fn from_asset(asset: &SceneAsset) -> Self {
        let node_count = asset.nodes.len();

        let mut nodes: Vec<SceneNode> = asset
            .nodes
            .iter()
            .map(|node| SceneNode {
                name: node.name.clone(),
                local_transform: Matrix4::from(node.local_matrix),
                // Placeholder; replaced by the traversal below.
                world_transform: Matrix4::from(node.local_matrix),
                parent: None,
                children: node.children.iter().map(|&child| child as usize).collect(),
                mesh_subasset_names: node.mesh_subasset_names.clone(),
            })
            .collect();

        // Validate child indices and assign the unique parent of each node.
        for parent_index in 0..node_count {
            let children = nodes[parent_index].children.clone();
            for child in children {
                assert!(
                    child < node_count,
                    "scene node {parent_index} references child {child}, but the scene only has {node_count} nodes"
                );

                let existing_parent = nodes[child].parent;
                assert!(
                    existing_parent.is_none(),
                    "scene node {child} has multiple parents ({} and {parent_index})",
                    existing_parent.expect("parent was checked"),
                );
                nodes[child].parent = Some(parent_index);
            }
        }

        // Validate roots.
        let mut roots = Vec::with_capacity(asset.roots.len());
        let mut root_seen = vec![false; node_count];
        for &root in &asset.roots {
            let root = root as usize;
            assert!(
                root < node_count,
                "scene root {root} is out of range (node count {node_count})"
            );
            assert!(!root_seen[root], "scene root {root} is listed more than once");

            let existing_parent = nodes[root].parent;
            assert!(
                existing_parent.is_none(),
                "scene root {root} is also a child of node {}",
                existing_parent.expect("parent was checked"),
            );

            root_seen[root] = true;
            roots.push(root);
        }

        // Compute world transforms, rejecting cycles and orphan nodes at the
        // same time. Each node must be reached exactly once from the roots.
        let mut visited = vec![false; node_count];
        let mut stack: Vec<(usize, Option<Matrix4<f32>>)> = roots
            .iter()
            .rev()
            .map(|&root| (root, None))
            .collect();

        while let Some((index, parent_world)) = stack.pop() {
            assert!(
                !visited[index],
                "scene node {index} is reachable more than once; the hierarchy is not a tree"
            );
            visited[index] = true;

            let local = nodes[index].local_transform;
            let world = parent_world.map_or(local, |parent_world| parent_world * local);
            nodes[index].world_transform = world;

            let children = nodes[index].children.clone();
            for child in children.into_iter().rev() {
                stack.push((child, Some(world)));
            }
        }

        if let Some(unreachable) = visited.iter().position(|visited| !visited) {
            panic!("scene node {unreachable} is not reachable from any root");
        }

        Self { nodes, roots }
    }

    pub fn node_count(&self) -> usize { self.nodes.len() }
    pub fn roots(&self) -> &[usize] { &self.roots }
    pub fn nodes(&self) -> &[SceneNode] { &self.nodes }

    /// Panics if `index` is out of range.
    pub fn node(&self, index: usize) -> &SceneNode {
        self.nodes.get(index).unwrap_or_else(|| {
            panic!(
                "scene node index {index} is out of range (node count {})",
                self.nodes.len()
            )
        })
    }

    /// Total number of mesh primitives referenced by the hierarchy.
    pub fn mesh_instance_count(&self) -> usize {
        self.nodes
            .iter()
            .map(|node| node.mesh_subasset_names.len())
            .sum()
    }

    /// Iterate every mesh primitive referenced by the hierarchy.
    ///
    /// Order is deterministic: node order first, then the node's primitive
    /// order. This is the single extraction point for renderer data.
    ///
    /// # Examples
    ///
    /// ```
    /// use rust_renderer::asset::asset_types::scene_asset::{SceneAsset, SceneNodeAsset};
    /// use rust_renderer::renderer::scene::graph::SceneGraph;
    /// # use rust_renderer::renderer::scene::graph::__doctest_helpers::*;
    /// let asset = SceneAsset {
    ///     nodes: vec![
    ///         node("multi", translation(0.0, 0.0, 0.0), &["mesh.a", "mesh.b"], &[]),
    ///         node("right", translation(3.0, 0.0, 0.0), &["mesh.b"], &[]),
    ///     ],
    ///     roots: vec![0, 1],
    /// };
    ///
    /// let graph = SceneGraph::from_asset(&asset);
    /// let instances: Vec<_> = graph.mesh_instances().collect();
    ///
    /// // Both roots are emitted, and a multi-primitive node emits one instance
    /// // per primitive, in declaration order.
    /// assert_eq!(instances.len(), 3);
    /// assert_eq!(
    ///     instances.iter().map(|instance| instance.node_index).collect::<Vec<_>>(),
    ///     [0, 0, 1]
    /// );
    /// assert_eq!(
    ///     instances.iter().map(|instance| instance.mesh_subasset_name).collect::<Vec<_>>(),
    ///     ["mesh.a", "mesh.b", "mesh.b"]
    /// );
    ///
    /// // Primitives of one node share its world matrix.
    /// assert_eq!(instances[0].world_matrix, instances[1].world_matrix);
    /// assert_eq!(instances[2].world_matrix[3][0], 3.0);
    /// ```
    pub fn mesh_instances(&self) -> impl Iterator<Item = MeshInstanceRef<'_>> + '_ {
        self.nodes.iter().enumerate().flat_map(|(node_index, node)| {
            node.mesh_subasset_names
                .iter()
                .map(move |mesh_subasset_name| MeshInstanceRef {
                    node_index,
                    mesh_subasset_name: mesh_subasset_name.as_str(),
                    world_matrix: *AsRef::<[[f32; 4]; 4]>::as_ref(&node.world_transform),
                })
        })
    }

    /// Group every mesh instance by primitive name, in first-seen order.
    ///
    /// This method only groups meshes into plans, and no classification or
    /// upload is performed (see [`ScenePlanner::plan`]). Whether a primitive is
    /// a static batch or a deformable rig, and whether instances are grouped, is
    /// decided by the scene planner only.
    ///
    /// [`ScenePlanner::plan`]: crate::renderer::resources::scene_plan::ScenePlanner::plan
    ///
    /// # Examples
    ///
    /// ```
    /// use rust_renderer::asset::asset_types::scene_asset::{SceneAsset, SceneNodeAsset};
    /// use rust_renderer::renderer::scene::graph::SceneGraph;
    /// # use rust_renderer::renderer::scene::graph::__doctest_helpers::*;
    /// // `a0` and `a1` form a parent/child pair; both share the same primitive.
    /// let asset = SceneAsset {
    ///     nodes: vec![
    ///         node("a0", translation(1.0, 0.0, 0.0), &["mesh.a"], &[1]),
    ///         node("a1", translation(0.0, 2.0, 0.0), &["mesh.a"], &[]),
    ///         node("b0", translation(0.0, 0.0, 3.0), &["mesh.b"], &[]),
    ///         node("a2", translation(4.0, 0.0, 0.0), &["mesh.a"], &[]),
    ///     ],
    ///     roots: vec![0, 2, 3],
    /// };
    ///
    /// let graph = SceneGraph::from_asset(&asset);
    /// let plans = graph.plan_mesh_batches();
    ///
    /// assert_eq!(plans.len(), 2);
    /// assert_eq!(
    ///     plans.iter().map(|plan| plan.mesh_subasset_name).collect::<Vec<_>>(),
    ///     ["mesh.a", "mesh.b"]
    /// );
    /// // Instances keep their extraction order inside the batch.
    /// assert_eq!(plans[0].world_matrices.len(), 3);
    /// assert_translation(&plans[0].world_matrices[0], [1.0, 0.0, 0.0]);
    /// assert_translation(&plans[0].world_matrices[1], [1.0, 2.0, 0.0]);
    /// assert_translation(&plans[0].world_matrices[2], [4.0, 0.0, 0.0]);
    /// assert_eq!(plans[1].world_matrices.len(), 1);
    /// assert_translation(&plans[1].world_matrices[0], [0.0, 0.0, 3.0]);
    ///
    /// // Batching preserves first-seen order, not name order.
    /// let first_seen = SceneGraph::from_asset(&SceneAsset {
    ///     nodes: vec![
    ///         node("z-first", translation(0.0, 0.0, 0.0), &["mesh.z"], &[]),
    ///         node("a-second", translation(0.0, 0.0, 0.0), &["mesh.a"], &[]),
    ///     ],
    ///     roots: vec![0, 1],
    /// });
    /// let plans = first_seen.plan_mesh_batches();
    /// assert_eq!(plans[0].mesh_subasset_name, "mesh.z");
    /// assert_eq!(plans[1].mesh_subasset_name, "mesh.a");
    ///
    /// // A primitive repeated on one node merges into the same batch.
    /// let repeated = SceneGraph::from_asset(&SceneAsset {
    ///     nodes: vec![node("multi", translation(0.0, 0.0, 0.0), &["mesh.a", "mesh.a"], &[])],
    ///     roots: vec![0],
    /// });
    /// let plans = repeated.plan_mesh_batches();
    /// assert_eq!(plans.len(), 1);
    /// assert_eq!(plans[0].world_matrices.len(), 2);
    ///
    /// // An empty scene has nothing to draw.
    /// let empty = SceneAsset { nodes: vec![], roots: vec![] };
    /// assert!(SceneGraph::from_asset(&empty).plan_mesh_batches().is_empty());
    /// ```
    pub fn plan_mesh_batches(&self) -> Vec<MeshBatchPlan<'_>> {
        plan_batches(self)
    }
}

/// Helpers for doc-tests
/// 
/// FIXME: Neither `#[cfg(doctest)]` nor `#[cfg(test)]` works to hide this
/// module. See https://github.com/rust-lang/rust/issues/148942 &
/// https://users.rust-lang.org/t/cfg-doctest-not-set/136427
#[doc(hidden)]
pub mod __doctest_helpers {
    use crate::asset::asset_types::scene_asset::SceneNodeAsset;
    use super::*;

    pub fn node(
        name: &str,
        local_matrix: [[f32; 4]; 4],
        meshes: &[&str],
        children: &[u32],
    ) -> SceneNodeAsset {
        SceneNodeAsset {
            name: Some(name.to_string()),
            local_matrix,
            mesh_subasset_names: meshes.iter().map(|name| name.to_string()).collect(),
            children: children.to_vec(),
        }
    }

    pub fn translation(x: f32, y: f32, z: f32) -> [[f32; 4]; 4] {
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, y, z, 1.0]]
    }

    pub fn assert_translation(matrix: &[[f32; 4]; 4], expected: [f32; 3]) {
        let actual = [matrix[3][0], matrix[3][1], matrix[3][2]];
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "expected {expected:?}, got {actual:?}");
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::asset::asset_types::scene_asset::{SceneAsset, SceneNodeAsset};

    fn identity() -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn node(
        name: &str,
        local_matrix: [[f32; 4]; 4],
        meshes: &[&str],
        children: &[u32],
    ) -> SceneNodeAsset {
        SceneNodeAsset {
            name: Some(name.to_string()),
            local_matrix,
            mesh_subasset_names: meshes.iter().map(|name| name.to_string()).collect(),
            children: children.to_vec(),
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn root_out_of_range_panics() {
        let asset = SceneAsset {
            nodes: vec![node("only", identity(), &["mesh.a"], &[])],
            roots: vec![3],
        };

        let _ = SceneGraph::from_asset(&asset);
    }

    #[test]
    #[should_panic(expected = "references child")]
    fn child_out_of_range_panics() {
        let asset = SceneAsset {
            nodes: vec![node("only", identity(), &["mesh.a"], &[3])],
            roots: vec![0],
        };

        let _ = SceneGraph::from_asset(&asset);
    }

    #[test]
    #[should_panic(expected = "multiple parents")]
    fn multiple_parents_panic() {
        let asset = SceneAsset {
            nodes: vec![
                node("a", identity(), &[], &[2]),
                node("b", identity(), &[], &[2]),
                node("shared", identity(), &["mesh.a"], &[]),
            ],
            roots: vec![0, 1],
        };

        let _ = SceneGraph::from_asset(&asset);
    }

    #[test]
    #[should_panic(expected = "is also a child")]
    fn root_that_is_a_child_panics() {
        let asset = SceneAsset {
            nodes: vec![
                node("parent", identity(), &[], &[1]),
                node("child", identity(), &["mesh.a"], &[]),
            ],
            roots: vec![0, 1],
        };

        let _ = SceneGraph::from_asset(&asset);
    }

    #[test]
    #[should_panic(expected = "listed more than once")]
    fn duplicate_root_panics() {
        let asset = SceneAsset {
            nodes: vec![node("only", identity(), &["mesh.a"], &[])],
            roots: vec![0, 0],
        };

        let _ = SceneGraph::from_asset(&asset);
    }

    #[test]
    #[should_panic(expected = "not reachable from any root")]
    fn unreachable_node_panics() {
        let asset = SceneAsset {
            nodes: vec![
                node("root", identity(), &["mesh.a"], &[]),
                node("orphan", identity(), &["mesh.b"], &[]),
            ],
            roots: vec![0],
        };

        let _ = SceneGraph::from_asset(&asset);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn node_access_out_of_range_panics() {
        let asset = SceneAsset {
            nodes: vec![node("only", identity(), &["mesh.a"], &[])],
            roots: vec![0],
        };
        let graph = SceneGraph::from_asset(&asset);

        let _ = graph.node(1);
    }
}
