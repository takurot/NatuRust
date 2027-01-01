use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::{length, sub, LandmarkIds, MeshMapError, Triangle, Vertex, LANDMARK_COUNT};

pub(super) struct Edge {
    pub ids: [usize; 2],
    pub length: f64,
}

pub(super) struct Topology {
    pub edges: Vec<Edge>,
    graph: Vec<Vec<(usize, f64)>>,
    closed: bool,
}

#[derive(Clone, Copy)]
struct EdgeUse {
    ids: [usize; 2],
    corners: [usize; 2],
    forward: bool,
}

impl Topology {
    pub fn new(rest: &[Vertex], triangles: &[Triangle]) -> Result<Self, MeshMapError> {
        let mut uses = Vec::with_capacity(3 * triangles.len());
        for (face, &[a, b, c]) in triangles.iter().enumerate() {
            let base = 3 * face;
            for (ids, corners) in [
                ([a, b], [base, base + 1]),
                ([b, c], [base + 1, base + 2]),
                ([c, a], [base + 2, base]),
            ] {
                let forward = ids[0] < ids[1];
                let order = if forward { [0, 1] } else { [1, 0] };
                uses.push(EdgeUse {
                    ids: order.map(|i| ids[i]),
                    corners: order.map(|i| corners[i]),
                    forward,
                });
            }
        }
        uses.sort_unstable_by_key(|edge| edge.ids);

        let mut edges = Vec::with_capacity(uses.len() / 2);
        let mut graph = vec![Vec::new(); rest.len()];
        let mut corners = Components::new(uses.len());
        let mut closed = true;
        for edge_uses in uses.chunk_by(|a, b| a.ids == b.ids) {
            let [a, b] = edge_uses[0].ids;
            match edge_uses {
                [_] => closed = false,
                [first, other] if first.forward != other.forward => {
                    for (c, d) in first.corners.into_iter().zip(other.corners) {
                        corners.join(c, d);
                    }
                }
                _ => {
                    return Err(MeshMapError::invalid(
                        "inconsistent winding or nonmanifold edge",
                    ))
                }
            }
            let length = length(sub(rest[b], rest[a]));
            if !length.is_finite() || length <= 0.0 {
                return Err(MeshMapError::invalid(
                    "edge lengths must be positive and finite",
                ));
            }
            edges.push(Edge {
                ids: [a, b],
                length,
            });
            graph[a].push((b, length));
            graph[b].push((a, length));
        }

        let mut links = vec![None; rest.len()];
        for (corner, &vertex) in triangles.iter().flatten().enumerate() {
            let link = corners.root(corner);
            let first = links[vertex].get_or_insert(link);
            if *first != link {
                return Err(MeshMapError::invalid(
                    "a vertex has a disconnected face fan",
                ));
            }
        }
        if links.contains(&None) {
            return Err(MeshMapError::invalid(
                "all vertices must belong to a triangle",
            ));
        }

        Ok(Self {
            edges,
            graph,
            closed,
        })
    }

    pub fn weights(
        &self,
        landmarks: LandmarkIds,
        fixed: &[bool],
    ) -> (Vec<[f64; LANDMARK_COUNT]>, bool) {
        let fixed_distance = self.distances(
            fixed
                .iter()
                .enumerate()
                .filter_map(|(i, &pin)| pin.then_some(i)),
        );
        let landmark_distances = landmarks.map(|i| self.distances(std::iter::once(i)));
        let single_closed_cage = self.closed
            && landmark_distances[0]
                .iter()
                .all(|distance| distance.is_finite());
        let weights = fixed_distance
            .into_iter()
            .enumerate()
            .map(|(vertex, pin_distance)| {
                let distances = landmark_distances.each_ref().map(|column| column[vertex]);
                interpolant(distances, pin_distance)
            })
            .collect();
        (weights, single_closed_cage)
    }

    fn distances(&self, seeds: impl Iterator<Item = usize>) -> Vec<f64> {
        distances(&self.graph, seeds)
    }
}

pub(super) fn distances(
    graph: &[Vec<(usize, f64)>],
    seeds: impl Iterator<Item = usize>,
) -> Vec<f64> {
    let mut distances = vec![f64::INFINITY; graph.len()];
    let mut heap = BinaryHeap::new();
    for vertex in seeds {
        heap.push(Visit {
            distance: 0.0,
            vertex,
        });
        distances[vertex] = 0.0;
    }
    while let Some(Visit { distance, vertex }) = heap.pop() {
        if distance > distances[vertex] {
            continue;
        }
        for &(neighbor, length) in &graph[vertex] {
            let candidate = distance + length;
            if candidate < distances[neighbor] {
                distances[neighbor] = candidate;
                heap.push(Visit {
                    distance: candidate,
                    vertex: neighbor,
                });
            }
        }
    }
    distances
}

fn interpolant(distances: [f64; LANDMARK_COUNT], pin_distance: f64) -> [f64; LANDMARK_COUNT] {
    if pin_distance == 0.0 {
        return [0.0; LANDMARK_COUNT];
    }
    if let Some(landmark) = distances.iter().position(|&d| d == 0.0) {
        let mut weights = [0.0; LANDMARK_COUNT];
        weights[landmark] = 1.0;
        return weights;
    }
    let nearest = distances.into_iter().fold(pin_distance, f64::min);
    if !nearest.is_finite() {
        return [0.0; LANDMARK_COUNT];
    }
    let inverse_square = |distance: f64| (nearest / distance).powi(2);
    let weights = distances.map(inverse_square);
    let total = weights.iter().sum::<f64>() + inverse_square(pin_distance);
    weights.map(|weight| weight / total)
}

#[derive(Clone, Copy)]
struct Visit {
    distance: f64,
    vertex: usize,
}

impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.vertex.cmp(&self.vertex))
    }
}

impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Visit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Visit {}

struct Components(Vec<usize>);

impl Components {
    fn new(count: usize) -> Self {
        Self((0..count).collect())
    }

    fn root(&mut self, mut index: usize) -> usize {
        while self.0[index] != index {
            self.0[index] = self.0[self.0[index]];
            index = self.0[index];
        }
        index
    }

    fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        self.0[b] = a;
    }
}
