mod intersection;
mod topology;
mod tracking;

use std::fmt;
use std::mem::size_of;

use crate::math::{cross, dot};
use crate::{Point, Points};

use intersection::TriangleTree;
use topology::{Edge, Topology};
pub use tracking::{
    MeshPinConflicts, MeshPinDistanceViolation, MeshTracker, MeshTrackingStatus, TrackedMeshFrame,
};

const LANDMARK_COUNT: usize = Point::ALL.len();
const VOLUME_LIMIT: f64 = 0.05;
const PLANE_TOLERANCE_M: f64 = 1e-9;
const GEOMETRY_ROUNDOFF: f64 = 8.0 * f64::EPSILON;

type Vertex = [f64; 3];
type Triangle = [usize; 3];
type LandmarkIds = [usize; LANDMARK_COUNT];

/// Limits for an experimental mesh deformation, in the chest frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdvancedMeshOptions {
    /// Maximum absolute relative change in edge length. The default is 0.5.
    pub max_edge_strain: f64,
    /// Optional half-space `nx*x + ny*y + nz*z >= offset`, with metres for a unit normal.
    pub collision_plane: Option<[f64; 4]>,
}

impl Default for AdvancedMeshOptions {
    fn default() -> Self {
        Self {
            max_edge_strain: 0.5,
            collision_plane: None,
        }
    }
}

/// Mesh checks for a candidate frame. Volume and strain errors are fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshDiagnostics {
    pub max_edge_strain: f64,
    /// Absolute relative volume error for a single closed cage.
    pub volume_error: Option<f64>,
    pub inverted_triangles: usize,
    pub penetrating_vertices: usize,
    /// Count of intersecting triangle pairs, excluding contact at shared mesh features.
    pub self_intersections: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshFrameViolation {
    PlanePenetration,
    InvertedTriangle,
    EdgeStrain,
    SelfIntersection,
    Volume,
    NonFiniteGeometry,
}

impl fmt::Display for MeshFrameViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PlanePenetration => "collision plane penetration",
            Self::InvertedTriangle => "inverted or degenerate triangle",
            Self::EdgeStrain => "excessive edge strain",
            Self::SelfIntersection => "self-intersection",
            Self::Volume => "volume error exceeds 5%",
            Self::NonFiniteGeometry => "non-finite geometry or undefined normals",
        })
    }
}

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum MeshMapError {
    InvalidMesh {
        reason: &'static str,
    },
    InvalidDisplacements,
    ConflictingLandmark {
        point: usize,
        vertex: usize,
    },
    RejectedFrame {
        violation: MeshFrameViolation,
        diagnostics: MeshDiagnostics,
    },
}

impl MeshMapError {
    fn invalid(reason: &'static str) -> Self {
        Self::InvalidMesh { reason }
    }
}

impl fmt::Display for MeshMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMesh { reason } => write!(f, "invalid advanced mesh: {reason}"),
            Self::InvalidDisplacements => f.write_str("landmark displacements must be finite"),
            Self::ConflictingLandmark { point, vertex } => {
                write!(
                    f,
                    "landmark {point} requests a displacement of fixed vertex {vertex}"
                )
            }
            Self::RejectedFrame { violation, .. } => {
                write!(f, "advanced mesh frame rejected: {violation}")
            }
        }
    }
}

impl std::error::Error for MeshMapError {}

/// Accepted absolute positions in metres and unit normals, both in input vertex order.
#[derive(Debug, Clone, PartialEq)]
pub struct AdvancedMeshFrame {
    pub positions: Vec<Vertex>,
    pub normals: Vec<Vertex>,
    pub diagnostics: MeshDiagnostics,
}

/// Opt-in topology-aware mesh for experimental visualization in the chest frame.
pub struct VertexMapAdvanced {
    rest: Vec<Vertex>,
    triangles: Vec<Triangle>,
    fixed: Vec<bool>,
    landmarks: LandmarkIds,
    weights: Vec<[f64; LANDMARK_COUNT]>,
    edges: Vec<Edge>,
    rest_faces: Vec<Vertex>,
    rest_normals: Vec<Vertex>,
    tree: TriangleTree,
    cage: Option<Cage>,
    plane: Option<Plane>,
    max_edge_strain: f64,
}

impl VertexMapAdvanced {
    /// Embed each of the 19 model points as a distinct vertex ID, in [`Point::ALL`] order.
    ///
    /// Vertices use metres. Triangles use zero-based IDs and consistent winding.
    /// A fixed vertex can also be a landmark if its requested displacement is zero.
    pub fn new(
        rest: &[Vertex],
        triangles: &[Triangle],
        fixed: &[bool],
        landmarks: LandmarkIds,
        options: AdvancedMeshOptions,
    ) -> Result<Self, MeshMapError> {
        check_inputs(rest, triangles, fixed, landmarks, options.max_edge_strain)?;
        let plane = options.collision_plane.map(Plane::new).transpose()?;
        if plane
            .as_ref()
            .is_some_and(|plane| rest.iter().any(|&p| plane.penetrates(p)))
        {
            return Err(MeshMapError::invalid(
                "rest vertices penetrate the collision plane",
            ));
        }
        let (rest_faces, rest_normals) = rest_normals(rest, triangles)
            .ok_or_else(|| MeshMapError::invalid("degenerate faces or undefined rest normals"))?;
        let topology = Topology::new(rest, triangles)?;
        let tree = TriangleTree::new(rest, triangles);
        if tree.intersections(rest, triangles) != 0 {
            return Err(MeshMapError::invalid("rest mesh intersects itself"));
        }
        let (weights, single_closed_cage) = topology.weights(landmarks, fixed);
        let cage = single_closed_cage
            .then(|| Cage::new(rest, triangles, fixed, landmarks))
            .transpose()?;
        Ok(Self {
            rest: rest.to_vec(),
            triangles: triangles.to_vec(),
            fixed: fixed.to_vec(),
            landmarks,
            weights,
            edges: topology.edges,
            rest_faces,
            rest_normals,
            tree,
            cage,
            plane,
            max_edge_strain: options.max_edge_strain,
        })
    }

    pub fn len(&self) -> usize {
        self.rest.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    /// Bytes in the map and its owned buffers, excluding temporary preprocessing and frame storage.
    pub fn storage_bytes(&self) -> usize {
        size_of::<Self>()
            + capacity_bytes(&self.rest)
            + capacity_bytes(&self.triangles)
            + capacity_bytes(&self.fixed)
            + capacity_bytes(&self.weights)
            + capacity_bytes(&self.edges)
            + capacity_bytes(&self.rest_faces)
            + capacity_bytes(&self.rest_normals)
            + self.tree.storage_bytes()
            + self
                .cage
                .as_ref()
                .map_or(0, |cage| capacity_bytes(&cage.free))
    }

    /// Deform the surface without mutating the map or the caller's displacement.
    ///
    /// Rejected frames return no positions. A caller can continue using the last accepted frame.
    pub fn apply(&self, displacement: &Points) -> Result<AdvancedMeshFrame, MeshMapError> {
        let displacement = displacement.as_array();
        if !displacement.iter().copied().all(finite) {
            return Err(MeshMapError::InvalidDisplacements);
        }
        for (point, (&vertex, &motion)) in self.landmarks.iter().zip(displacement).enumerate() {
            if self.fixed[vertex] && motion != [0.0; 3] {
                return Err(MeshMapError::ConflictingLandmark { point, vertex });
            }
        }
        if displacement.iter().all(|&motion| motion == [0.0; 3]) {
            return Ok(self.rest_frame());
        }

        let mut positions = self.interpolated(displacement);
        if let Some(cage) = &self.cage {
            cage.project(&mut positions, &self.triangles);
        }
        self.checked_frame(positions)
    }

    fn interpolated(&self, displacement: &[Vertex; LANDMARK_COUNT]) -> Vec<Vertex> {
        self.rest
            .iter()
            .zip(&self.weights)
            .map(|(&rest, weights)| add(rest, weighted_delta(weights, displacement)))
            .collect()
    }

    fn rest_frame(&self) -> AdvancedMeshFrame {
        AdvancedMeshFrame {
            positions: self.rest.clone(),
            normals: self.rest_normals.clone(),
            diagnostics: MeshDiagnostics {
                max_edge_strain: 0.0,
                volume_error: self.cage.as_ref().map(|_| 0.0),
                inverted_triangles: 0,
                penetrating_vertices: 0,
                self_intersections: Some(0),
            },
        }
    }

    fn checked_frame(&self, positions: Vec<Vertex>) -> Result<AdvancedMeshFrame, MeshMapError> {
        let (normals, diagnostics) = self.checked_geometry(&positions)?;
        Ok(AdvancedMeshFrame {
            positions,
            normals,
            diagnostics,
        })
    }

    fn checked_geometry(
        &self,
        positions: &[Vertex],
    ) -> Result<(Vec<Vertex>, MeshDiagnostics), MeshMapError> {
        let mut diagnostics = MeshDiagnostics {
            max_edge_strain: 0.0,
            volume_error: None,
            inverted_triangles: 0,
            penetrating_vertices: 0,
            self_intersections: None,
        };
        if !positions.iter().copied().all(finite) {
            return Err(rejected(MeshFrameViolation::NonFiniteGeometry, diagnostics));
        }
        diagnostics.volume_error = self.cage.as_ref().map(|cage| {
            (signed_volume(positions, &self.triangles, cage.origin) / cage.volume - 1.0).abs()
        });
        diagnostics.penetrating_vertices = self.plane.as_ref().map_or(0, |plane| {
            positions.iter().filter(|&&p| plane.penetrates(p)).count()
        });
        let mut normals = vec![[0.0; 3]; positions.len()];
        for (&triangle, rest_normal) in self.triangles.iter().zip(&self.rest_faces) {
            match face_normal(triangle.map(|i| positions[i])) {
                Some(normal) if dot(&normal, rest_normal) > 0.0 => {
                    accumulate_normal(&mut normals, triangle, normal);
                }
                _ => diagnostics.inverted_triangles += 1,
            }
        }
        diagnostics.max_edge_strain = max_edge_strain(positions, &self.edges);

        let violation = if diagnostics.penetrating_vertices > 0 {
            Some(MeshFrameViolation::PlanePenetration)
        } else if diagnostics.inverted_triangles > 0 {
            Some(MeshFrameViolation::InvertedTriangle)
        } else if !diagnostics.max_edge_strain.is_finite()
            || diagnostics
                .volume_error
                .is_some_and(|error| !error.is_finite())
        {
            Some(MeshFrameViolation::NonFiniteGeometry)
        } else if diagnostics.max_edge_strain > self.max_edge_strain {
            Some(MeshFrameViolation::EdgeStrain)
        } else if diagnostics
            .volume_error
            .is_some_and(|error| error > VOLUME_LIMIT)
        {
            Some(MeshFrameViolation::Volume)
        } else {
            None
        };
        if let Some(violation) = violation {
            return Err(rejected(violation, diagnostics));
        }

        normalize(&mut normals)
            .ok_or_else(|| rejected(MeshFrameViolation::NonFiniteGeometry, diagnostics))?;
        let self_intersections = self.tree.intersections(positions, &self.triangles);
        diagnostics.self_intersections = Some(self_intersections);
        if self_intersections > 0 {
            return Err(rejected(MeshFrameViolation::SelfIntersection, diagnostics));
        }
        Ok((normals, diagnostics))
    }
}

fn capacity_bytes<T>(vec: &Vec<T>) -> usize {
    vec.capacity() * size_of::<T>()
}

fn rejected(violation: MeshFrameViolation, diagnostics: MeshDiagnostics) -> MeshMapError {
    MeshMapError::RejectedFrame {
        violation,
        diagnostics,
    }
}

fn check_inputs(
    rest: &[Vertex],
    triangles: &[Triangle],
    fixed: &[bool],
    mut landmarks: LandmarkIds,
    max_edge_strain: f64,
) -> Result<(), MeshMapError> {
    if rest.len() != fixed.len() || !rest.iter().copied().all(finite) {
        return Err(MeshMapError::invalid(
            "vertices must be finite and match the fixed mask",
        ));
    }
    if !max_edge_strain.is_finite() || max_edge_strain <= 0.0 {
        return Err(MeshMapError::invalid(
            "max_edge_strain must be positive and finite",
        ));
    }
    landmarks.sort_unstable();
    if landmarks[LANDMARK_COUNT - 1] >= rest.len() || landmarks.windows(2).any(|p| p[0] == p[1]) {
        return Err(MeshMapError::invalid(
            "landmark vertex IDs must exist and be distinct",
        ));
    }
    if triangles.is_empty()
        || triangles.iter().any(|&[a, b, c]| {
            a >= rest.len() || b >= rest.len() || c >= rest.len() || a == b || b == c || c == a
        })
    {
        return Err(MeshMapError::invalid(
            "triangles need three distinct valid vertex IDs",
        ));
    }
    Ok(())
}

fn max_edge_strain(positions: &[Vertex], edges: &[Edge]) -> f64 {
    edges.iter().fold(0.0, |max_error, edge| {
        let [a, b] = edge.ids;
        let moved = length(sub(positions[b], positions[a]));
        max_error.max((moved / edge.length - 1.0).abs())
    })
}

struct Plane {
    normal: Vertex,
    offset: f64,
}

impl Plane {
    fn new([x, y, z, offset]: [f64; 4]) -> Result<Self, MeshMapError> {
        let normal = [x, y, z];
        let scale = x.abs().max(y.abs()).max(z.abs());
        if !finite(normal) || scale == 0.0 {
            return Err(MeshMapError::invalid(
                "collision plane needs a finite offset and nonzero normal",
            ));
        }
        let scaled = normal.map(|value| value / scale);
        let magnitude = length(scaled);
        let scaled_offset = offset / scale;
        let offset = if scaled_offset.is_finite() {
            scaled_offset / magnitude
        } else {
            (offset / magnitude) / scale
        };
        if !offset.is_finite() {
            return Err(MeshMapError::invalid(
                "collision plane needs a finite offset and nonzero normal",
            ));
        }
        Ok(Self {
            normal: scaled.map(|value| value / magnitude),
            offset,
        })
    }

    fn penetrates(&self, p: Vertex) -> bool {
        dot(&self.normal, &p) < self.offset - PLANE_TOLERANCE_M
    }
}

struct Cage {
    origin: Vertex,
    volume: f64,
    free: Vec<bool>,
}

impl Cage {
    fn new(
        rest: &[Vertex],
        triangles: &[Triangle],
        fixed: &[bool],
        landmarks: LandmarkIds,
    ) -> Result<Self, MeshMapError> {
        let origin = rest[0];
        let volume = signed_volume(rest, triangles, origin);
        if !volume.is_finite() || volume == 0.0 {
            return Err(MeshMapError::invalid(
                "closed cage needs nonzero finite signed volume",
            ));
        }
        let mut free: Vec<_> = fixed.iter().map(|pin| !pin).collect();
        for id in landmarks {
            free[id] = false;
        }
        Ok(Self {
            origin,
            volume,
            free,
        })
    }

    fn project(&self, positions: &mut [Vertex], triangles: &[Triangle]) {
        let mut gradient = vec![[0.0; 3]; positions.len()];
        for _ in 0..8 {
            let error = self.volume - signed_volume(positions, triangles, self.origin);
            if error.abs() <= self.volume.abs() * 0.005 || !error.is_finite() {
                return;
            }
            gradient.fill([0.0; 3]);
            for &ids in triangles {
                let [a, b, c] = ids.map(|i| sub(positions[i], self.origin));
                for (i, g) in ids
                    .into_iter()
                    .zip([cross(&b, &c), cross(&c, &a), cross(&a, &b)])
                {
                    if self.free[i] {
                        gradient[i] = add(gradient[i], mul(g, 1.0 / 6.0));
                    }
                }
            }
            let squared_norm: f64 = gradient.iter().map(|g| dot(g, g)).sum();
            if squared_norm <= 0.0 || !squared_norm.is_finite() {
                return;
            }
            let step = error / squared_norm;
            for (p, g) in positions.iter_mut().zip(&gradient) {
                *p = add(*p, mul(*g, step));
            }
        }
    }
}

fn signed_volume(positions: &[Vertex], triangles: &[Triangle], origin: Vertex) -> f64 {
    triangles
        .iter()
        .map(|ids| {
            let [a, b, c] = ids.map(|i| sub(positions[i], origin));
            dot(&a, &cross(&b, &c))
        })
        .sum::<f64>()
        / 6.0
}

fn rest_normals(
    positions: &[Vertex],
    triangles: &[Triangle],
) -> Option<(Vec<Vertex>, Vec<Vertex>)> {
    let mut faces = Vec::with_capacity(triangles.len());
    let mut vertices = vec![[0.0; 3]; positions.len()];
    for &triangle in triangles {
        let normal = face_normal(triangle.map(|i| positions[i]))?;
        faces.push(unit(normal)?);
        accumulate_normal(&mut vertices, triangle, normal);
    }
    normalize(&mut vertices)?;
    Some((faces, vertices))
}

fn accumulate_normal(normals: &mut [Vertex], triangle: Triangle, normal: Vertex) {
    for i in triangle {
        normals[i] = add(normals[i], normal);
    }
}

fn normalize(normals: &mut [Vertex]) -> Option<()> {
    for normal in normals {
        *normal = unit(*normal)?;
    }
    Some(())
}

fn face_normal([a, b, c]: [Vertex; 3]) -> Option<Vertex> {
    let (normal, roundoff) = cross_with_roundoff(sub(b, a), sub(c, a));
    (finite(normal) && normal.into_iter().zip(roundoff).any(|(n, e)| n.abs() > e)).then_some(normal)
}

fn cross_with_roundoff(a: Vertex, b: Vertex) -> (Vertex, Vertex) {
    let left = [a[1] * b[2], a[2] * b[0], a[0] * b[1]];
    let right = [a[2] * b[1], a[0] * b[2], a[1] * b[0]];
    let error = std::array::from_fn(|i| GEOMETRY_ROUNDOFF * (left[i].abs() + right[i].abs()));
    (sub(left, right), error)
}

fn add(a: Vertex, b: Vertex) -> Vertex {
    std::array::from_fn(|i| a[i] + b[i])
}

fn weighted_delta(weights: &[f64; LANDMARK_COUNT], motion: &[Vertex; LANDMARK_COUNT]) -> Vertex {
    weights
        .iter()
        .zip(motion)
        .fold([0.0; 3], |sum, (&weight, &delta)| {
            add(sum, mul(delta, weight))
        })
}

fn sub(a: Vertex, b: Vertex) -> Vertex {
    std::array::from_fn(|i| a[i] - b[i])
}

fn mul(a: Vertex, factor: f64) -> Vertex {
    a.map(|value| factor * value)
}

fn length(a: Vertex) -> f64 {
    dot(&a, &a).sqrt()
}

fn unit(a: Vertex) -> Option<Vertex> {
    let norm = length(a);
    (norm.is_finite() && norm > 0.0).then(|| mul(a, 1.0 / norm))
}

fn finite(a: Vertex) -> bool {
    a.into_iter().all(f64::is_finite)
}
