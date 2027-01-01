use super::super::{
    add, cross, dot, length, mul, sub, AdvancedMeshFrame, Vertex, VertexMapAdvanced,
};
use super::Motion;

const MAX_SWEEPS: usize = 48;
const CONSTRAINT_MARGIN: f64 = 0.9;

pub(super) struct Workspace {
    free: Vec<bool>,
    shifts: Vec<Vertex>,
    counts: Vec<u32>,
    min_area: Vec<f64>,
}

impl Workspace {
    pub(super) fn new(map: &VertexMapAdvanced) -> Self {
        let mut free: Vec<_> = map.fixed.iter().map(|&fixed| !fixed).collect();
        for &landmark in &map.landmarks {
            free[landmark] = false;
        }
        let min_area = map
            .triangles
            .iter()
            .map(|&ids| {
                let [a, b, c] = ids.map(|i| map.rest[i]);
                0.08 * length(cross(&sub(b, a), &sub(c, a)))
            })
            .collect();
        Self {
            free,
            shifts: vec![[0.0; 3]; map.len()],
            counts: vec![0; map.len()],
            min_area,
        }
    }

    pub(super) fn exact(
        &mut self,
        map: &VertexMapAdvanced,
        motion: &Motion,
    ) -> Option<AdvancedMeshFrame> {
        let mut positions = map.interpolated(motion);
        for _ in 0..MAX_SWEEPS {
            let edges = self.edges(map, &mut positions);
            let faces = self.faces(map, &mut positions);
            let plane = self.plane(map, &mut positions);
            if !edges && !faces && !plane {
                break;
            }
        }
        if let Some(cage) = &map.cage {
            cage.project(&mut positions, &map.triangles);
        }
        map.checked_frame(positions).ok()
    }

    pub(super) fn recovery(
        &mut self,
        map: &VertexMapAdvanced,
        last: &[Vertex],
        target: &[Vertex],
        cap: f64,
        distance: f64,
    ) -> Option<AdvancedMeshFrame> {
        if !distance.is_finite() {
            return None;
        }
        let mut positions: Vec<_> = last
            .iter()
            .zip(target)
            .map(|(&last, &target)| add(last, mul(sub(target, last), cap / distance)))
            .collect();
        for &id in &map.landmarks {
            self.free[id] = !map.fixed[id];
        }
        let mut selected = None;
        for _ in 0..MAX_SWEEPS {
            let edges = self.edges(map, &mut positions);
            let faces = self.faces(map, &mut positions);
            let plane = self.plane(map, &mut positions);
            for (candidate, &previous) in positions.iter_mut().zip(last) {
                let step = sub(*candidate, previous);
                let norm = length(step);
                if norm > cap {
                    // Leave headroom for rounding in the checked position difference.
                    *candidate = add(previous, mul(step, (1.0 - 1e-12) * cap / norm));
                }
            }
            let remaining = positions
                .iter()
                .zip(target)
                .map(|(&candidate, &target)| length(sub(target, candidate)))
                .fold(0.0, f64::max);
            if remaining < distance - 1e-10
                && positions
                    .iter()
                    .zip(last)
                    .all(|(&candidate, &previous)| length(sub(candidate, previous)) <= cap)
            {
                if let Ok((normals, diagnostics)) = map.checked_geometry(&positions) {
                    selected = Some(AdvancedMeshFrame {
                        positions,
                        normals,
                        diagnostics,
                    });
                    break;
                }
            }
            if !edges && !faces && !plane {
                break;
            }
        }
        for &id in &map.landmarks {
            self.free[id] = false;
        }
        selected
    }

    fn edges(&mut self, map: &VertexMapAdvanced, positions: &mut [Vertex]) -> bool {
        let strain = map.max_edge_strain * CONSTRAINT_MARGIN;
        for edge in &map.edges {
            let [a, b] = edge.ids;
            let delta = sub(positions[b], positions[a]);
            let distance = length(delta);
            let bound = distance.clamp(
                (1.0 - strain).max(0.0) * edge.length,
                (1.0 + strain) * edge.length,
            );
            let error = distance - bound;
            if error.abs() <= 1e-9 {
                continue;
            }
            let divisor = u8::from(self.free[a]) + u8::from(self.free[b]);
            if divisor == 0 {
                continue;
            }
            let shift = mul(delta, error / (distance * f64::from(divisor)).max(1e-12));
            self.accumulate(a, shift);
            self.accumulate(b, mul(shift, -1.0));
        }
        self.apply(positions)
    }

    fn faces(&mut self, map: &VertexMapAdvanced, positions: &mut [Vertex]) -> bool {
        for (index, (&ids, normal)) in map.triangles.iter().zip(&map.rest_faces).enumerate() {
            let [a, b, c] = ids.map(|i| positions[i]);
            let ab = sub(b, a);
            let ac = sub(c, a);
            let error = self.min_area[index] - dot(&cross(&ab, &ac), normal);
            if error <= 0.0 {
                continue;
            }
            let b = cross(&ac, normal);
            let c = cross(normal, &ab);
            let gradients = [mul(add(b, c), -1.0), b, c];
            let squared_norm: f64 = ids
                .iter()
                .zip(&gradients)
                .filter(|(i, _)| self.free[**i])
                .map(|(_, g)| dot(g, g))
                .sum();
            let step = error / squared_norm.max(1e-20);
            for (id, gradient) in ids.into_iter().zip(gradients) {
                self.accumulate(id, mul(gradient, step));
            }
        }
        self.apply(positions)
    }

    fn plane(&self, map: &VertexMapAdvanced, positions: &mut [Vertex]) -> bool {
        let Some(plane) = &map.plane else {
            return false;
        };
        let mut changed = false;
        for (position, &free) in positions.iter_mut().zip(&self.free) {
            if !free {
                continue;
            }
            let error = plane.offset - dot(position, &plane.normal);
            if error > 0.0 {
                *position = add(*position, mul(plane.normal, error));
                changed = true;
            }
        }
        changed
    }

    fn accumulate(&mut self, index: usize, shift: Vertex) {
        if self.free[index] {
            self.shifts[index] = add(self.shifts[index], shift);
            self.counts[index] += 1;
        }
    }

    fn apply(&mut self, positions: &mut [Vertex]) -> bool {
        let mut changed = false;
        for ((position, shift), count) in positions
            .iter_mut()
            .zip(&mut self.shifts)
            .zip(&mut self.counts)
        {
            if *count > 0 {
                *position = add(*position, mul(*shift, 1.0 / f64::from(*count)));
                *shift = [0.0; 3];
                *count = 0;
                changed = true;
            }
        }
        changed
    }
}
