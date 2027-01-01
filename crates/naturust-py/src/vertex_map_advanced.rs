use std::sync::Arc;

use naturust::{
    AdvancedMeshFrame, AdvancedMeshOptions, MeshDiagnostics, MeshMapError,
    MeshPinDistanceViolation, MeshTrackingStatus,
};
use numpy::PyArrayDyn;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::{self, Float};

create_exception!(
    naturust,
    MeshFrameError,
    PyValueError,
    "Raised when an experimental mesh cannot meet the frame constraints."
);

type MeshFrame<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyDict>,
);

/// Experimental topology-aware deformation of a triangular surface in chest coordinates.
#[pyclass(module = "naturust", frozen)]
pub struct VertexMapAdvanced {
    inner: Arc<naturust::VertexMapAdvanced>,
}

#[pymethods]
impl VertexMapAdvanced {
    #[new]
    #[pyo3(
        signature = (vertices, triangles, fixed, landmarks, *, max_edge_strain = Float(0.5), collision_plane = None),
        text_signature = "(vertices, triangles, fixed, landmarks, *, max_edge_strain=0.5, collision_plane=None)"
    )]
    fn new(
        vertices: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        fixed: &Bound<'_, PyAny>,
        landmarks: &Bound<'_, PyAny>,
        max_edge_strain: Float,
        collision_plane: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let py = vertices.py();
        let vertices = arrays::rows::<3>(vertices, "vertices")?;
        // An undirected edge can occur in at most two faces, with three edges per face.
        let n = vertices.len();
        let max_faces = n.saturating_mul(n.saturating_sub(1)) / 3;
        let triangles = array_values(
            triangles,
            "triangles",
            "iu",
            |s| matches!(s, [count, 3] if *count <= max_faces),
        )?
        .extract::<Vec<[usize; 3]>>()
        .map_err(|_| {
            PyValueError::new_err("triangles must have shape (N, 3) with nonnegative IDs")
        })?;
        let fixed = array_values(fixed, "fixed", "b", |s| s == [vertices.len()])?
            .extract::<Vec<bool>>()
            .map_err(|_| PyValueError::new_err("fixed must have shape (N,)"))?;
        let landmarks = array_values(landmarks, "landmarks", "iu", |s| s == [19])?
            .extract::<[usize; 19]>()
            .map_err(|_| {
                PyValueError::new_err("landmarks must have shape (19,) with nonnegative IDs")
            })?;
        let collision_plane = collision_plane
            .map(|plane| {
                let values = arrays::vector(plane, "collision_plane", 4)?;
                Ok::<_, PyErr>([values[0], values[1], values[2], values[3]])
            })
            .transpose()?;
        let options = AdvancedMeshOptions {
            max_edge_strain: max_edge_strain.0,
            collision_plane,
        };
        let inner = py
            .detach(|| {
                naturust::VertexMapAdvanced::new(&vertices, &triangles, &fixed, landmarks, options)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Size of the Rust map and its buffers in bytes, excluding transient frames.
    #[getter]
    fn storage_bytes(&self) -> usize {
        self.inner.storage_bytes()
    }

    /// Return absolute positions, unit normals and diagnostics for an accepted frame.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        displacement: &Bound<'py, PyAny>,
    ) -> PyResult<MeshFrame<'py>> {
        let displacement = arrays::points(displacement, "displacement")?;
        let frame = py
            .detach(|| self.inner.apply(&displacement))
            .map_err(|error| frame_error(py, error))?;
        frame_arrays(py, frame)
    }

    /// Create an independent playback tracker sharing this mesh's static geometry.
    #[pyo3(signature = (*, max_recovery_step_m = None))]
    fn tracker(&self, py: Python<'_>, max_recovery_step_m: Option<Float>) -> PyResult<MeshTracker> {
        let map = Arc::clone(&self.inner);
        let inner = py
            .detach(|| naturust::MeshTracker::new(map, max_recovery_step_m.map(|step| step.0)))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(MeshTracker { inner })
    }
}

/// Stateful display-mesh fallback for a sequence of landmark displacements.
#[pyclass(module = "naturust")]
pub struct MeshTracker {
    inner: naturust::MeshTracker,
}

#[pymethods]
impl MeshTracker {
    /// Return mesh positions, normals and diagnostics including the playback status.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        displacement: &Bound<'py, PyAny>,
    ) -> PyResult<MeshFrame<'py>> {
        let displacement = arrays::points(displacement, "displacement")?;
        let tracked = py
            .detach(|| self.inner.step(&displacement))
            .map_err(|error| frame_error(py, error))?;
        let status = match tracked.status {
            MeshTrackingStatus::Exact => "exact",
            MeshTrackingStatus::Partial => "partial",
            MeshTrackingStatus::Held => "held",
        };
        let output = frame_arrays(py, tracked.frame)?;
        output.2.set_item("status", status)?;
        output.2.set_item(
            "rejection",
            tracked.rejection.map(|violation| violation.to_string()),
        )?;
        output
            .2
            .set_item("incompatible_pins", tracked.incompatible_pins)?;
        output
            .2
            .set_item("recovery_limited", tracked.recovery_limited)?;
        let pins = PyDict::new(py);
        pins.set_item(
            "stretch",
            pin_distance_dict(py, tracked.pin_conflicts.stretch)?,
        )?;
        pins.set_item(
            "compression",
            pin_distance_dict(py, tracked.pin_conflicts.compression)?,
        )?;
        pins.set_item("plane_vertex", tracked.pin_conflicts.plane_vertex)?;
        output.2.set_item("pin_conflicts", pins)?;
        Ok(output)
    }

    /// Reset the playback sequence to the static mesh.
    fn reset(&mut self, py: Python<'_>) {
        py.detach(|| self.inner.reset());
    }
}

fn pin_distance_dict(
    py: Python<'_>,
    conflict: Option<MeshPinDistanceViolation>,
) -> PyResult<Option<Bound<'_, PyDict>>> {
    let Some(conflict) = conflict else {
        return Ok(None);
    };
    let out = PyDict::new(py);
    out.set_item("vertices", (conflict.vertices[0], conflict.vertices[1]))?;
    out.set_item(
        "distance_m",
        conflict
            .distance_m
            .is_finite()
            .then_some(conflict.distance_m),
    )?;
    out.set_item(
        "limit_m",
        conflict.limit_m.is_finite().then_some(conflict.limit_m),
    )?;
    Ok(Some(out))
}

fn frame_arrays(py: Python<'_>, frame: AdvancedMeshFrame) -> PyResult<MeshFrame<'_>> {
    let len = frame.positions.len();
    Ok((
        arrays::new_array(py, frame.positions.into_flattened(), [len, 3])?,
        arrays::new_array(py, frame.normals.into_flattened(), [len, 3])?,
        diagnostics_dict(py, frame.diagnostics)?,
    ))
}

fn array_values<'py>(
    x: &Bound<'py, PyAny>,
    name: &str,
    allowed_kinds: &str,
    fits: impl FnOnce(&[usize]) -> bool,
) -> PyResult<Bound<'py, PyAny>> {
    let array = x.py().import("numpy")?.call_method1("asarray", (x,))?;
    let actual_kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    if !allowed_kinds.contains(&actual_kind) {
        return Err(PyValueError::new_err(format!("invalid dtype for {name}")));
    }
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if !fits(&shape) {
        return Err(PyValueError::new_err(format!(
            "{name} has invalid shape {shape:?}"
        )));
    }
    array.call_method0("tolist")
}

fn frame_error(py: Python<'_>, error: MeshMapError) -> PyErr {
    let exception = MeshFrameError::new_err(error.to_string());
    if let MeshMapError::RejectedFrame { diagnostics, .. } = error {
        if let Err(error) = diagnostics_dict(py, diagnostics)
            .and_then(|values| exception.value(py).setattr("diagnostics", values))
        {
            return error;
        }
    } else if let Err(error) = exception.value(py).setattr("diagnostics", py.None()) {
        return error;
    }
    exception
}

fn diagnostics_dict(py: Python<'_>, diagnostics: MeshDiagnostics) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "max_edge_strain",
        diagnostics
            .max_edge_strain
            .is_finite()
            .then_some(diagnostics.max_edge_strain),
    )?;
    out.set_item(
        "volume_error",
        diagnostics.volume_error.filter(|value| value.is_finite()),
    )?;
    out.set_item("inverted_triangles", diagnostics.inverted_triangles)?;
    out.set_item("penetrating_vertices", diagnostics.penetrating_vertices)?;
    out.set_item("self_intersections", diagnostics.self_intersections)?;
    Ok(out)
}
