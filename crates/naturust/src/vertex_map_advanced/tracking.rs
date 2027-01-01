mod partial;
mod repair;

use std::sync::Arc;

use super::{
    add, length, mul, sub, topology, AdvancedMeshFrame, MeshFrameViolation, MeshMapError, Points,
    Vertex, VertexMapAdvanced, LANDMARK_COUNT,
};

type Motion = [Vertex; LANDMARK_COUNT];
const PIN_TOLERANCE_M: f64 = 1e-9;
const STEP_FRACTIONS: [f64; 4] = [1.0, 0.5, 0.25, 0.125];

/// Whether the displayed surface reached every requested landmark.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeshTrackingStatus {
    /// All 19 landmark targets were reached.
    Exact,
    /// The valid surface moved but did not reach all targets.
    Partial,
    /// The previous valid surface is displayed again.
    Held,
}

/// A pair of hard-pinned vertices whose requested spacing exceeds a necessary limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshPinDistanceViolation {
    pub vertices: [usize; 2],
    pub distance_m: f64,
    pub limit_m: f64,
}

/// First offending pin or pin pair for each detectable conflict.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshPinConflicts {
    pub stretch: Option<MeshPinDistanceViolation>,
    pub compression: Option<MeshPinDistanceViolation>,
    pub plane_vertex: Option<usize>,
}

impl MeshPinConflicts {
    /// Passing these checks is necessary, but does not establish that a valid surface exists.
    pub fn is_empty(self) -> bool {
        self.stretch.is_none() && self.compression.is_none() && self.plane_vertex.is_none()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackedMeshFrame {
    pub frame: AdvancedMeshFrame,
    pub status: MeshTrackingStatus,
    /// Rejection from the stateless interpolation, even if the tracker recovered the frame.
    pub rejection: Option<MeshFrameViolation>,
    /// A necessary condition for exact tracking fails under the current geometry limits.
    pub incompatible_pins: bool,
    pub pin_conflicts: MeshPinConflicts,
    /// An exact candidate was available, but the active recovery cap required a smaller move.
    pub recovery_limited: bool,
}

/// Stateful, experimental display tracking for a single side and time sequence.
///
/// Each candidate uses the map's normal geometry checks. The simulation and its requested
/// landmark displacements are independent of tracker state.
pub struct MeshTracker {
    map: Arc<VertexMapAdvanced>,
    pins: PinBounds,
    last: AdvancedMeshFrame,
    recovery_pending: bool,
    max_recovery_step_m: Option<f64>,
    repair: repair::Workspace,
    partial: partial::Workspace,
}

impl MeshTracker {
    /// Set a positive maximum per-vertex move in metres during recovery, or pass `None`
    /// to display an available exact frame immediately. Normal exact-to-exact frames are uncapped.
    pub fn new(
        map: Arc<VertexMapAdvanced>,
        max_recovery_step_m: Option<f64>,
    ) -> Result<Self, MeshMapError> {
        if max_recovery_step_m.is_some_and(|cap| !cap.is_finite() || cap <= 0.0) {
            return Err(MeshMapError::invalid(
                "max_recovery_step_m must be positive and finite",
            ));
        }
        Ok(Self {
            pins: PinBounds::new(&map),
            last: map.rest_frame(),
            repair: repair::Workspace::new(&map),
            partial: partial::Workspace::new(&map),
            map,
            recovery_pending: false,
            max_recovery_step_m,
        })
    }

    /// Start a new sequence at the map's rest shape.
    pub fn reset(&mut self) {
        self.last = self.map.rest_frame();
        self.recovery_pending = false;
    }

    /// Advance the display by one frame. Invalid input leaves the previous frame unchanged.
    pub fn step(&mut self, displacement: &Points) -> Result<TrackedMeshFrame, MeshMapError> {
        let (candidate, rejection, pin_conflicts) = match self.map.apply(displacement) {
            Ok(frame) => (Some(frame), None, MeshPinConflicts::default()),
            Err(MeshMapError::RejectedFrame { violation, .. }) => {
                let motion = displacement.as_array();
                // Non-finite derived geometry cannot provide meaningful distance diagnostics.
                let pin_conflicts = if violation == MeshFrameViolation::NonFiniteGeometry {
                    MeshPinConflicts::default()
                } else {
                    self.pins.conflicts(&self.map, motion)
                };
                let repaired = if !pin_conflicts.is_empty()
                    || violation == MeshFrameViolation::NonFiniteGeometry
                {
                    None
                } else {
                    self.repair.exact(&self.map, motion)
                };
                (repaired, Some(violation), pin_conflicts)
            }
            Err(error) => return Err(error),
        };

        let (frame, status, recovery_limited) = match candidate {
            Some(frame) => self.recover(frame),
            None => {
                let motion = displacement.as_array();
                let remaining = std::array::from_fn(|i| {
                    let vertex = self.map.landmarks[i];
                    if self.map.fixed[vertex] {
                        return [0.0; 3];
                    }
                    sub(
                        add(self.map.rest[vertex], motion[i]),
                        self.last.positions[vertex],
                    )
                });
                match self
                    .partial
                    .update(&self.map, &self.last.positions, &remaining)
                {
                    Some(frame) => (Some(frame), MeshTrackingStatus::Partial, false),
                    None => (None, MeshTrackingStatus::Held, false),
                }
            }
        };
        let frame = if let Some(frame) = frame {
            self.last.positions.clone_from(&frame.positions);
            self.last.normals.clone_from(&frame.normals);
            self.last.diagnostics = frame.diagnostics;
            frame
        } else {
            self.last.clone()
        };
        self.recovery_pending = recovery_limited || status != MeshTrackingStatus::Exact;
        Ok(TrackedMeshFrame {
            frame,
            status,
            rejection,
            incompatible_pins: !pin_conflicts.is_empty(),
            pin_conflicts,
            recovery_limited,
        })
    }

    fn recover(
        &mut self,
        frame: AdvancedMeshFrame,
    ) -> (Option<AdvancedMeshFrame>, MeshTrackingStatus, bool) {
        let Some(cap) = self.max_recovery_step_m.filter(|_| self.recovery_pending) else {
            return (Some(frame), MeshTrackingStatus::Exact, false);
        };
        let distance = frame
            .positions
            .iter()
            .zip(&self.last.positions)
            .fold(0.0_f64, |distance, (&target, &previous)| {
                distance.max(length(sub(target, previous)))
            });
        if distance <= cap {
            return (Some(frame), MeshTrackingStatus::Exact, false);
        }
        for fraction in STEP_FRACTIONS {
            let scaled = fraction * (cap / distance);
            let positions: Vec<_> = frame
                .positions
                .iter()
                .zip(&self.last.positions)
                .map(|(&target, &previous)| add(previous, mul(sub(target, previous), scaled)))
                .collect();
            if positions == frame.positions {
                return (Some(frame), MeshTrackingStatus::Exact, false);
            }
            if positions == self.last.positions {
                break;
            }
            if let Ok(valid) = self.map.checked_frame(positions) {
                let status = self.recovery_status(&valid, &frame, MeshTrackingStatus::Partial);
                return (Some(valid), status, true);
            }
        }
        if let Some(valid) = self.repair.recovery(
            &self.map,
            &self.last.positions,
            &frame.positions,
            cap,
            distance,
        ) {
            if valid.positions == frame.positions {
                return (Some(frame), MeshTrackingStatus::Exact, false);
            }
            let status = self.recovery_status(&valid, &frame, MeshTrackingStatus::Partial);
            return (Some(valid), status, true);
        }
        let status = self.recovery_status(&self.last, &frame, MeshTrackingStatus::Held);
        (None, status, true)
    }

    fn recovery_status(
        &self,
        displayed: &AdvancedMeshFrame,
        target: &AdvancedMeshFrame,
        otherwise: MeshTrackingStatus,
    ) -> MeshTrackingStatus {
        if self
            .map
            .landmarks
            .iter()
            .all(|&i| length(sub(displayed.positions[i], target.positions[i])) <= PIN_TOLERANCE_M)
        {
            MeshTrackingStatus::Exact
        } else {
            otherwise
        }
    }
}

#[derive(Clone, Copy)]
struct Pin {
    vertex: usize,
    landmark: Option<usize>,
}

impl Pin {
    fn position(self, rest: &[Vertex], motion: &Motion) -> Vertex {
        self.landmark
            .map_or(rest[self.vertex], |i| add(rest[self.vertex], motion[i]))
    }
}

struct PinPair {
    pins: [Pin; 2],
    limit: f64,
}

impl PinPair {
    fn measure(&self, rest: &[Vertex], motion: &Motion) -> MeshPinDistanceViolation {
        let [a, b] = self.pins.map(|pin| pin.position(rest, motion));
        let delta = sub(a, b);
        let distance = length(delta);
        MeshPinDistanceViolation {
            vertices: self.pins.map(|pin| pin.vertex),
            distance_m: if distance.is_finite() && distance != 0.0 {
                distance
            } else {
                let [x, y, z] = delta;
                x.hypot(y).hypot(z)
            },
            limit_m: self.limit,
        }
    }
}

struct PinBounds {
    separation: Vec<PinPair>,
    compression: Vec<PinPair>,
}

impl PinBounds {
    fn new(map: &VertexMapAdvanced) -> Self {
        let mut graph = vec![Vec::new(); map.len()];
        for edge in &map.edges {
            let [a, b] = edge.ids;
            graph[a].push((b, edge.length));
            graph[b].push((a, edge.length));
        }
        let mut vertices = vec![None; map.len()];
        for (index, &fixed) in map.fixed.iter().enumerate() {
            if fixed {
                vertices[index] = Some(Pin {
                    vertex: index,
                    landmark: None,
                });
            }
        }
        let mut movable = Vec::with_capacity(LANDMARK_COUNT);
        let mut immovable: Vec<_> = vertices.iter().flatten().copied().collect();
        for (i, &vertex) in map.landmarks.iter().enumerate() {
            if !map.fixed[vertex] {
                let pin = Pin {
                    vertex,
                    landmark: Some(i),
                };
                movable.push(pin);
                vertices[vertex] = Some(pin);
            }
        }
        let compression = map
            .edges
            .iter()
            .filter_map(|edge| {
                let [a, b] = edge.ids;
                let pins = [vertices[a]?, vertices[b]?];
                (pins.iter().any(|pin| pin.landmark.is_some()) && map.max_edge_strain < 1.0)
                    .then_some(PinPair {
                        pins,
                        limit: (1.0 - map.max_edge_strain) * edge.length,
                    })
            })
            .collect();

        let mut separation = Vec::new();
        for a in movable {
            let distances = topology::distances(&graph, std::iter::once(a.vertex));
            separation.extend(immovable.iter().filter_map(|&b| {
                let limit = (1.0 + map.max_edge_strain) * distances[b.vertex];
                limit.is_finite().then_some(PinPair {
                    pins: [a, b],
                    limit,
                })
            }));
            immovable.push(a);
        }
        Self {
            separation,
            compression,
        }
    }

    fn conflicts(&self, map: &VertexMapAdvanced, motion: &Motion) -> MeshPinConflicts {
        let measures = |pair: &PinPair| pair.measure(&map.rest, motion);
        MeshPinConflicts {
            plane_vertex: map.plane.as_ref().and_then(|plane| {
                map.landmarks
                    .iter()
                    .copied()
                    .zip(motion)
                    .find(|&(id, &delta)| plane.penetrates(add(map.rest[id], delta)))
                    .map(|(id, _)| id)
            }),
            compression: self
                .compression
                .iter()
                .map(measures)
                .find(|pair| pair.distance_m < pair.limit_m - PIN_TOLERANCE_M),
            stretch: self
                .separation
                .iter()
                .map(measures)
                .find(|pair| pair.distance_m > pair.limit_m + PIN_TOLERANCE_M),
        }
    }
}
