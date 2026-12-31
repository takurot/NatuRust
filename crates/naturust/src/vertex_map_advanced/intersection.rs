use crate::math::{cross, dot};

use super::{add, cross_with_roundoff, mul, sub, Triangle, Vertex, GEOMETRY_ROUNDOFF};

const LEAF_SIZE: usize = 4;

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
        let a_ids = self.triangles[a];
        let b_ids = self.triangles[b];
        let mut shared = a_ids.into_iter().filter(|id| b_ids.contains(id));
        let Some(vertex) = shared.next() else {
            return triangles_overlap(a_face, b_face);
        };
        let shared_edge = shared.next().is_some();
        if shared_edge {
            let normal = |[x, y, z]: [Vertex; 3]| cross(&sub(y, x), &sub(z, x));
            if dot(&normal(a_face), &normal(b_face)) > 0.0 {
                return false;
            }
        }
        let a = Wedge::new(a_face, a_ids, vertex);
        let b = Wedge::new(b_face, b_ids, vertex);
        if shared_edge {
            // Opposite normals and coplanarity indicate a fold over the shared edge.
            dot(&a.normal, &b.normal) < 0.0 && matches!(a.cut(b), PlaneCut::Coplanar)
        } else {
            beyond_vertex(a, b)
        }
    }
}

fn centroid([a, b, c]: [Vertex; 3]) -> Vertex {
    add(add(mul(a, 1.0 / 3.0), mul(b, 1.0 / 3.0)), mul(c, 1.0 / 3.0))
}

#[derive(Clone, Copy)]
struct Wedge {
    rays: [Vertex; 2],
    normal: Vertex,
    normal_roundoff: Vertex,
}

enum PlaneCut {
    Empty,
    Ray(Vertex),
    Coplanar,
}

impl Wedge {
    fn new(face: [Vertex; 3], ids: Triangle, vertex: usize) -> Self {
        let corner = ids.iter().position(|&id| id == vertex).unwrap();
        let rays = [1, 2].map(|i| {
            let ray = sub(face[(corner + i) % 3], face[corner]);
            let scale = ray[0].abs().max(ray[1].abs()).max(ray[2].abs());
            ray.map(|value| value / scale)
        });
        let (normal, normal_roundoff) = cross_with_roundoff(rays[0], rays[1]);
        Self {
            rays,
            normal,
            normal_roundoff,
        }
    }

    fn signed_distance(self, ray: Vertex) -> f64 {
        let distance = dot(&self.normal, &ray);
        let magnitude = ray.map(f64::abs);
        let error = dot(&self.normal_roundoff, &magnitude)
            + GEOMETRY_ROUNDOFF * dot(&self.normal.map(f64::abs), &magnitude);
        if distance.abs() <= error {
            0.0
        } else {
            distance
        }
    }

    fn cut(self, other: Self) -> PlaneCut {
        let [a, b] = other.rays;
        let [d_a, d_b] = other.rays.map(|ray| self.signed_distance(ray));
        match (d_a, d_b) {
            (0.0, 0.0) => PlaneCut::Coplanar,
            (0.0, _) => PlaneCut::Ray(a),
            (_, 0.0) => PlaneCut::Ray(b),
            _ if d_a.is_sign_positive() == d_b.is_sign_positive() => PlaneCut::Empty,
            _ => {
                let sum = d_a.abs() + d_b.abs();
                PlaneCut::Ray(add(mul(a, d_b.abs() / sum), mul(b, d_a.abs() / sum)))
            }
        }
    }

    fn contains(self, ray: Vertex) -> bool {
        let axis = (0..3)
            .max_by(|&a, &b| self.normal[a].abs().total_cmp(&self.normal[b].abs()))
            .unwrap();
        let x = (axis + 1) % 3;
        let y = (axis + 2) % 3;
        let orientation = self.normal[axis].signum();
        let ordered = |a: Vertex, b: Vertex| {
            let first = a[x] * b[y];
            let second = a[y] * b[x];
            orientation * (first - second) >= -GEOMETRY_ROUNDOFF * (first.abs() + second.abs())
        };
        ordered(self.rays[0], ray) && ordered(ray, self.rays[1])
    }
}

fn beyond_vertex(a: Wedge, b: Wedge) -> bool {
    // From the shared vertex, each triangle spans a wedge of rays. A common ray
    // means the intersection extends beyond that vertex.
    match (a.cut(b), b.cut(a)) {
        (PlaneCut::Empty, _) | (_, PlaneCut::Empty) => false,
        (PlaneCut::Ray(from_b), PlaneCut::Ray(from_a)) => a.contains(from_b) || b.contains(from_a),
        (PlaneCut::Ray(ray), PlaneCut::Coplanar) => a.contains(ray),
        (PlaneCut::Coplanar, PlaneCut::Ray(ray)) => b.contains(ray),
        (PlaneCut::Coplanar, PlaneCut::Coplanar) => {
            b.rays.into_iter().any(|ray| a.contains(ray))
                || a.rays.into_iter().any(|ray| b.contains(ray))
        }
    }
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
        let abs_axis = axis.map(f64::abs);
        let interval = |face: [Vertex; 3]| {
            face.into_iter()
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], point| {
                    let value = dot(&point, &axis);
                    let error = GEOMETRY_ROUNDOFF * dot(&point.map(f64::abs), &abs_axis);
                    [lo.min(value - error), hi.max(value + error)]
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
