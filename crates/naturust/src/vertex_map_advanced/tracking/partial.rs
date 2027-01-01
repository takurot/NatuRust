use super::super::{
    add, cross, dot, length, mul, sub, weighted_delta, AdvancedMeshFrame, Vertex, VertexMapAdvanced,
};
use super::{Motion, STEP_FRACTIONS};

const MAX_SWEEPS: usize = 8;
const MIN_PROGRESS_M: f64 = 0.001;

pub(super) struct Workspace {
    points: Vec<Vertex>,
    min_area: Vec<f64>,
}

impl Workspace {
    pub(super) fn new(map: &VertexMapAdvanced) -> Self {
        let min_area = map
            .triangles
            .iter()
            .map(|&ids| {
                let [a, b, c] = ids.map(|i| map.rest[i]);
                1e-5 * length(cross(&sub(b, a), &sub(c, a)))
            })
            .collect();
        Self {
            points: map.rest.clone(),
            min_area,
        }
    }

    pub(super) fn update(
        &mut self,
        map: &VertexMapAdvanced,
        last: &[Vertex],
        remaining: &Motion,
    ) -> Option<AdvancedMeshFrame> {
        let initial = Gap::new(remaining);
        if !initial.worst.is_finite() || !initial.total.is_finite() {
            return None;
        }
        let mut best = None;
        let mut best_gap = initial;
        for factor in [0.5, 0.25, 0.125, 0.0625] {
            if factor * initial.worst < MIN_PROGRESS_M {
                break;
            }
            let step = remaining.map(|delta| mul(delta, factor));
            if let Some(candidate) = self.check(map, last, &step) {
                best_gap = Gap::after(remaining, &step);
                best = Some(candidate);
                break;
            }
        }

        for factor in [0.5, 0.25] {
            if factor * initial.worst < MIN_PROGRESS_M {
                break;
            }
            let projected = self.project(map, last, remaining.map(|delta| mul(delta, factor)));
            for fraction in STEP_FRACTIONS {
                let step = projected.map(|delta| mul(delta, fraction));
                let gap = Gap::after(remaining, &step);
                if !gap.improves(best_gap) {
                    continue;
                }
                if let Some(candidate) = self.check(map, last, &step) {
                    best = Some(candidate);
                    best_gap = gap;
                    break;
                }
            }
        }
        best
    }

    fn check(
        &mut self,
        map: &VertexMapAdvanced,
        last: &[Vertex],
        step: &Motion,
    ) -> Option<AdvancedMeshFrame> {
        self.update_points(map, last, step);
        if self.points == last {
            return None;
        }
        let (normals, diagnostics) = map.checked_geometry(&self.points).ok()?;
        Some(AdvancedMeshFrame {
            positions: self.points.clone(),
            normals,
            diagnostics,
        })
    }

    fn update_points(&mut self, map: &VertexMapAdvanced, last: &[Vertex], step: &Motion) {
        for ((position, &previous), weights) in self.points.iter_mut().zip(last).zip(&map.weights) {
            *position = add(previous, weighted_delta(weights, step));
        }
    }

    fn project(&mut self, map: &VertexMapAdvanced, last: &[Vertex], mut step: Motion) -> Motion {
        self.update_points(map, last, &step);
        for _ in 0..MAX_SWEEPS {
            let mut changed = false;
            for correction in [Self::edges, Self::faces] {
                let delta = correction(self, map);
                if delta.apply(&mut step) {
                    self.update_points(map, last, &step);
                    changed = true;
                }
            }
            if self.project_landmarks_to_plane(map, &mut step) {
                self.update_points(map, last, &step);
                changed = true;
            }
            if self.planes(map).apply(&mut step) {
                self.update_points(map, last, &step);
                changed = true;
            }
            if !changed {
                break;
            }
        }
        step
    }

    fn edges(&self, map: &VertexMapAdvanced) -> Correction {
        let mut correction = Correction::default();
        let strain = map.max_edge_strain;
        for edge in &map.edges {
            let [a, b] = edge.ids;
            let delta = sub(self.points[b], self.points[a]);
            let distance = length(delta);
            let target = distance.clamp(
                (1.0 - strain).max(0.0) * edge.length,
                (1.0 + strain) * edge.length,
            );
            if (target - distance).abs() <= 1e-9 {
                continue;
            }
            let axis = mul(delta, 1.0 / distance.max(1e-12));
            let gradients =
                std::array::from_fn(|i| mul(axis, map.weights[b][i] - map.weights[a][i]));
            correction.add(&gradients, target - distance);
        }
        correction
    }

    fn faces(&self, map: &VertexMapAdvanced) -> Correction {
        let mut correction = Correction::default();
        for (i, (&[a, b, c], normal)) in map.triangles.iter().zip(&map.rest_faces).enumerate() {
            let ab = sub(self.points[b], self.points[a]);
            let ac = sub(self.points[c], self.points[a]);
            let error = self.min_area[i] - dot(&cross(&ab, &ac), normal);
            if error <= 0.0 {
                continue;
            }
            let ab_gradient = cross(&ac, normal);
            let ac_gradient = cross(normal, &ab);
            let gradients = std::array::from_fn(|i| {
                add(
                    mul(ab_gradient, map.weights[b][i] - map.weights[a][i]),
                    mul(ac_gradient, map.weights[c][i] - map.weights[a][i]),
                )
            });
            correction.add(&gradients, error);
        }
        correction
    }

    fn planes(&self, map: &VertexMapAdvanced) -> Correction {
        let mut correction = Correction::default();
        if let Some(plane) = &map.plane {
            for (&position, weights) in self.points.iter().zip(&map.weights) {
                let error = plane.offset - dot(&position, &plane.normal);
                if error > 1e-10 {
                    let gradients = weights.map(|weight| mul(plane.normal, weight));
                    correction.add(&gradients, error);
                }
            }
        }
        correction
    }

    fn project_landmarks_to_plane(&self, map: &VertexMapAdvanced, step: &mut Motion) -> bool {
        let Some(plane) = &map.plane else {
            return false;
        };
        let mut changed = false;
        for (&vertex, movement) in map.landmarks.iter().zip(step) {
            let violation = plane.offset - dot(&self.points[vertex], &plane.normal);
            if !map.fixed[vertex] && violation > 1e-10 {
                *movement = add(*movement, mul(plane.normal, violation));
                changed = true;
            }
        }
        changed
    }
}

#[derive(Default)]
struct Correction {
    shifts: Motion,
    active: u32,
}

impl Correction {
    fn add(&mut self, gradients: &Motion, error: f64) {
        let norm: f64 = gradients
            .iter()
            .map(|gradient| dot(gradient, gradient))
            .sum();
        if !norm.is_finite() || !error.is_finite() {
            return;
        }
        let scale = error / norm.max(1e-20);
        for (shift, &gradient) in self.shifts.iter_mut().zip(gradients) {
            *shift = add(*shift, mul(gradient, scale));
        }
        self.active += 1;
    }

    fn apply(self, step: &mut Motion) -> bool {
        if self.active == 0 || self.shifts.iter().all(|&shift| shift == [0.0; 3]) {
            return false;
        }
        let factor = 1.0 / f64::from(self.active);
        for (value, shift) in step.iter_mut().zip(self.shifts) {
            *value = add(*value, mul(shift, factor));
        }
        true
    }
}

#[derive(Clone, Copy, Default)]
struct Gap {
    worst: f64,
    total: f64,
}

impl Gap {
    fn new(motion: &Motion) -> Self {
        motion.iter().fold(Self::default(), |mut gap, &motion| {
            let distance = length(motion);
            gap.worst = gap.worst.max(distance);
            gap.total += distance;
            gap
        })
    }

    fn after(remaining: &Motion, step: &Motion) -> Self {
        Self::new(&std::array::from_fn(|i| sub(remaining[i], step[i])))
    }

    fn improves(self, other: Self) -> bool {
        self.worst.is_finite()
            && self.total.is_finite()
            && (other.worst - self.worst >= MIN_PROGRESS_M
                || (self.worst <= other.worst + 1e-9 && other.total - self.total >= MIN_PROGRESS_M))
    }
}
