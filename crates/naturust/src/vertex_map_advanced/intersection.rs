use crate::math::{cross, dot};

use super::{add, mul, sub, Triangle, Vertex};

const LEAF_SIZE: usize = 4;

// Shared edges and vertices can touch. Inset these pairs slightly before testing
// so a shared topological feature alone does not count as an intersection.
const SHARED_VERTEX_INSET: f64 = 1e-7;

pub(super) struct TriangleTree {
    indices: Vec<usize>,
    nodes: Vec<Node>,
}

struct Node {
    faces: std::ops::Range<usize>,
    children: Option<[usize; 2]>,
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Vertex,
    max: Vertex,
}

impl Bounds {
    fn from_points(points: [Vertex; 3]) -> Self {
        let bounds = points.map(|p| Self { min: p, max: p });
        bounds[0].union(bounds[1]).union(bounds[2])
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: std::array::from_fn(|axis| self.min[axis].min(other.min[axis])),
            max: std::array::from_fn(|axis| self.max[axis].max(other.max[axis])),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        (0..3).all(|i| self.min[i] <= other.max[i] && other.min[i] <= self.max[i])
    }
}

impl TriangleTree {
    pub fn new(rest: &[Vertex], triangles: &[Triangle]) -> Self {
        let centroids: Vec<_> = triangles
            .iter()
            .map(|triangle| centroid(triangle.map(|i| rest[i])))
            .collect();
        let mut indices: Vec<_> = (0..triangles.len()).collect();
        let mut nodes = Vec::new();
        build_nodes(&mut nodes, &mut indices, 0, &centroids);
        Self { indices, nodes }
    }

    pub fn storage_bytes(&self) -> usize {
        self.indices.capacity() * std::mem::size_of::<usize>()
            + self.nodes.capacity() * std::mem::size_of::<Node>()
    }

    pub fn intersections(&self, positions: &[Vertex], triangles: &[Triangle]) -> usize {
        let faces: Vec<_> = triangles.iter().map(|t| t.map(|i| positions[i])).collect();
        let face_bounds: Vec<_> = faces.iter().copied().map(Bounds::from_points).collect();
        let mut node_bounds = vec![face_bounds[0]; self.nodes.len()];
        for (index, node) in self.nodes.iter().enumerate().rev() {
            node_bounds[index] = if let Some([left, right]) = node.children {
                node_bounds[left].union(node_bounds[right])
            } else {
                let mut bounds = self.indices[node.faces.clone()]
                    .iter()
                    .map(|&i| face_bounds[i]);
                let first = bounds.next().expect("nonempty leaf");
                bounds.fold(first, Bounds::union)
            };
        }
        Sweep {
            tree: self,
            triangles,
            faces: &faces,
            face_bounds: &face_bounds,
            node_bounds: &node_bounds,
        }
        .within(0)
    }
}

fn build_nodes(
    nodes: &mut Vec<Node>,
    indices: &mut [usize],
    start: usize,
    centroids: &[Vertex],
) -> usize {
    let node = nodes.len();
    nodes.push(Node {
        faces: start..start + indices.len(),
        children: None,
    });
    if indices.len() > LEAF_SIZE {
        let first = centroids[indices[0]];
        let bounds = indices.iter().fold(
            Bounds {
                min: first,
                max: first,
            },
            |bounds, &i| {
                let p = centroids[i];
                bounds.union(Bounds { min: p, max: p })
            },
        );
        let extent = sub(bounds.max, bounds.min);
        let axis = (0..3)
            .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
            .unwrap();
        let midpoint = indices.len() / 2;
        indices.select_nth_unstable_by(midpoint, |&a, &b| {
            centroids[a][axis]
                .total_cmp(&centroids[b][axis])
                .then(a.cmp(&b))
        });
        let (left, right) = indices.split_at_mut(midpoint);
        nodes[node].children = Some([
            build_nodes(nodes, left, start, centroids),
            build_nodes(nodes, right, start + midpoint, centroids),
        ]);
    }
    node
}

struct Sweep<'a> {
    tree: &'a TriangleTree,
    triangles: &'a [Triangle],
    faces: &'a [[Vertex; 3]],
    face_bounds: &'a [Bounds],
    node_bounds: &'a [Bounds],
}

impl Sweep<'_> {
    fn within(&self, index: usize) -> usize {
        let node = &self.tree.nodes[index];
        if let Some([left, right]) = node.children {
            return self.within(left) + self.within(right) + self.between(left, right);
        }
        let faces = &self.tree.indices[node.faces.clone()];
        faces
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                faces[i + 1..]
                    .iter()
                    .filter(|&&b| self.intersects(a, b))
                    .count()
            })
            .sum()
    }

    fn between(&self, a: usize, b: usize) -> usize {
        if !self.node_bounds[a].overlaps(self.node_bounds[b]) {
            return 0;
        }
        let a_node = &self.tree.nodes[a];
        let b_node = &self.tree.nodes[b];
        if let Some([left, right]) = a_node.children {
            if b_node.children.is_none() || a_node.faces.len() >= b_node.faces.len() {
                return self.between(left, b) + self.between(right, b);
            }
        }
        if let Some([left, right]) = b_node.children {
            return self.between(a, left) + self.between(a, right);
        }
        self.tree.indices[a_node.faces.clone()]
            .iter()
            .map(|&a_face| {
                self.tree.indices[b_node.faces.clone()]
                    .iter()
                    .filter(|&&b_face| self.intersects(a_face, b_face))
                    .count()
            })
            .sum()
    }

    fn intersects(&self, a: usize, b: usize) -> bool {
        if !self.face_bounds[a].overlaps(self.face_bounds[b]) {
            return false;
        }
        let a_face = self.faces[a];
        let b_face = self.faces[b];
        let shared = self.triangles[a]
            .iter()
            .filter(|id| self.triangles[b].contains(id))
            .count();
        if shared == 2 {
            let a_normal = cross(&sub(a_face[1], a_face[0]), &sub(a_face[2], a_face[0]));
            let b_normal = cross(&sub(b_face[1], b_face[0]), &sub(b_face[2], b_face[0]));
            // An adjacent pair can only have positive-area overlap when it
            // folds back onto the same side of the shared edge.
            if dot(&a_normal, &b_normal) > 0.0 {
                return false;
            }
        }
        if shared > 0 {
            triangles_overlap(inset(a_face), inset(b_face))
        } else {
            triangles_overlap(a_face, b_face)
        }
    }
}

fn centroid([a, b, c]: [Vertex; 3]) -> Vertex {
    add(add(mul(a, 1.0 / 3.0), mul(b, 1.0 / 3.0)), mul(c, 1.0 / 3.0))
}

fn inset(face: [Vertex; 3]) -> [Vertex; 3] {
    let centre = centroid(face);
    face.map(|p| add(p, mul(sub(centre, p), SHARED_VERTEX_INSET)))
}

fn triangles_overlap(a: [Vertex; 3], b: [Vertex; 3]) -> bool {
    let origin = a[0];
    let a = a.map(|p| sub(p, origin));
    let b = b.map(|p| sub(p, origin));
    let edges = |[p, q, r]: [Vertex; 3]| [sub(q, p), sub(r, q), sub(p, r)];
    let a_edges = edges(a);
    let b_edges = edges(b);
    let a_normal = cross(&a_edges[0], &a_edges[1]);
    let b_normal = cross(&b_edges[0], &b_edges[1]);
    let separates = |axis: Vertex| {
        let interval = |face: [Vertex; 3]| {
            face.iter()
                .map(|point| dot(point, &axis))
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], value| {
                    [lo.min(value), hi.max(value)]
                })
        };
        let [a_lo, a_hi] = interval(a);
        let [b_lo, b_hi] = interval(b);
        a_hi < b_lo || b_hi < a_lo
    };
    if separates(a_normal) || separates(b_normal) {
        return false;
    }
    for a_edge in a_edges {
        for b_edge in b_edges {
            if separates(cross(&a_edge, &b_edge)) {
                return false;
            }
        }
    }
    // Coplanar triangles also need in-plane separating axes.
    !a_edges
        .into_iter()
        .any(|edge| separates(cross(&a_normal, &edge)))
        && !b_edges
            .into_iter()
            .any(|edge| separates(cross(&b_normal, &edge)))
}
