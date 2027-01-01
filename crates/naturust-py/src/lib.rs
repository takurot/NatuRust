use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyFloat;

mod arrays;
mod biomechanics_v2;
mod drive;
mod model;
mod motion;
mod profile;
mod vertex_map;
mod vertex_map_advanced;

create_exception!(
    naturust,
    NotAdultError,
    PyValueError,
    "Raised unless the caller states that the body is an adult."
);

fn to_py_err(e: naturust::Error) -> PyErr {
    match e {
        naturust::Error::NotAdult => NotAdultError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// `float(x)` as Python evaluates it, with a fast path for `float` itself.
fn to_f64(x: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(f) = x.cast_exact::<PyFloat>() {
        return Ok(f.value());
    }
    x.py().get_type::<PyFloat>().call1((x,))?.extract()
}

fn repr(x: &Bound<'_, PyAny>) -> PyResult<String> {
    x.repr()?.extract()
}

#[pymodule]
fn _naturust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NotAdultError", m.py().get_type::<NotAdultError>())?;
    m.add_class::<model::SwayModel>()?;
    m.add_class::<biomechanics_v2::BiomechanicsV2>()?;
    m.add_class::<motion::CausalDriveFilter>()?;
    m.add_class::<profile::BodyProfile>()?;
    m.add_class::<profile::ProfileModel>()?;
    m.add_class::<vertex_map::VertexMap>()?;
    m.add_class::<vertex_map_advanced::VertexMapAdvanced>()?;
    m.add_class::<vertex_map_advanced::MeshTracker>()?;
    m.add(
        "MeshFrameError",
        m.py().get_type::<vertex_map_advanced::MeshFrameError>(),
    )?;
    m.add_function(wrap_pyfunction!(drive::arm_swing, m)?)?;
    m.add_function(wrap_pyfunction!(drive::drive_from_poses, m)?)?;
    m.add_function(wrap_pyfunction!(motion::drive_from_timed_poses, m)?)?;
    Ok(())
}
