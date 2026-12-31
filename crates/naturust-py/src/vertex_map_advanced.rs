use naturust::{AdvancedMeshOptions, MeshDiagnostics, MeshMapError};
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
    inner: naturust::VertexMapAdvanced,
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
        Ok(Self { inner })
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
        let len = self.inner.len();
        Ok((
            arrays::new_array(py, frame.positions.into_flattened(), [len, 3])?,
            arrays::new_array(py, frame.normals.into_flattened(), [len, 3])?,
            diagnostics_dict(py, frame.diagnostics)?,
        ))
    }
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
