use naturust::{Options, Points, Side};
use numpy::PyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyString};

use crate::model::{
    drive_row, drives_and_arms, parse_condition, parse_drive, parse_side, points_array, points_dict,
};
use crate::{arrays, to_f64, to_py_err};

/// Versioned, experimental configuration of one adult-body side using V1 output-space interpolation.
#[pyclass(frozen, module = "naturust")]
#[derive(Clone, Copy)]
pub struct BodyProfile {
    inner: naturust::BodyProfile,
}

#[pymethods]
impl BodyProfile {
    #[new]
    #[pyo3(signature = (volume_ml, condition, *, side = "L", softness = 1.0, damping = 1.0))]
    fn new(
        volume_ml: f64,
        condition: &Bound<'_, PyAny>,
        side: &str,
        softness: f64,
        damping: f64,
    ) -> PyResult<Self> {
        let options = Options {
            side: parse_side(PyString::new(condition.py(), side).as_any())?,
            softness,
            damping,
        };
        let inner = naturust::BodyProfile::new(volume_ml, parse_condition(condition)?, options)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn version(&self) -> u32 {
        naturust::BodyProfile::VERSION
    }

    #[getter]
    fn model_id(&self) -> &'static str {
        naturust::BodyProfile::MODEL_ID
    }

    #[getter]
    fn experimental(&self) -> bool {
        true
    }

    #[getter]
    fn volume_ml(&self) -> f64 {
        self.inner.volume_ml()
    }

    #[getter]
    fn condition(&self) -> &'static str {
        self.inner.condition().name()
    }

    #[getter]
    fn side(&self) -> &'static str {
        match self.inner.side() {
            Side::Left => "L",
            Side::Right => "R",
        }
    }

    #[getter]
    fn softness(&self) -> f64 {
        self.inner.options().softness
    }

    #[getter]
    fn damping(&self) -> f64 {
        self.inner.options().damping
    }

    #[getter]
    fn volume_bounds_ml(&self) -> (f64, f64) {
        self.inner.volume_bounds_ml()
    }
}

/// Stateful output-space interpolation for one side. Use one instance per side for independent inputs.
#[pyclass(module = "naturust")]
pub struct ProfileModel {
    inner: naturust::ProfileModel,
}

#[pymethods]
impl ProfileModel {
    #[new]
    #[pyo3(signature = (profile, *, adult = None))]
    fn new(
        py: Python<'_>,
        profile: &BodyProfile,
        adult: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let confirmed = adult.is_some_and(|value| value.is(PyBool::new(py, true)));
        let inner = naturust::ProfileModel::new(profile.inner, confirmed).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn profile(&self) -> BodyProfile {
        BodyProfile {
            inner: self.inner.profile(),
        }
    }

    #[getter]
    fn rest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        points_dict(py, self.inner.rest())
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Add a 19-point displacement to the standing shape.
    fn positions<'py>(
        slf: &Bound<'py, Self>,
        displacement: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let displacement = arrays::points(displacement, "displacement")?;
        let positions = slf.try_borrow()?.inner.positions(&displacement);
        points_dict(slf.py(), &positions)
    }

    /// Advance one frame and return the 19 displacements in metres.
    #[pyo3(signature = (dt, drive, arm = 0.0))]
    fn step<'py>(
        slf: &Bound<'py, Self>,
        dt: &Bound<'py, PyAny>,
        drive: &Bound<'py, PyAny>,
        arm: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        drop(slf.try_borrow()?);
        let dt = to_f64(dt)?;
        let (d, count) = parse_drive(drive)?;
        if count != 9 {
            return Err(PyValueError::new_err("step() requires nine drive values"));
        }
        let moved = slf
            .try_borrow_mut()?
            .inner
            .step(dt, &drive_row(d), arm)
            .map_err(to_py_err)?;
        points_dict(slf.py(), &moved)
    }

    /// Advance a batch and return its (frames, 19, 3) displacements in metres. Needs NumPy.
    #[pyo3(signature = (dt, drives, arms = None))]
    fn run<'py>(
        slf: &Bound<'py, Self>,
        dt: &Bound<'py, PyAny>,
        drives: &Bound<'py, PyAny>,
        arms: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let py = slf.py();
        drop(slf.try_borrow()?);
        let dt = to_f64(dt).map_err(|e| arrays::overflow_as_value_error(py, e))?;
        let (drives, arms) = drives_and_arms(drives, arms)?;
        let mut out = vec![Points::default(); drives.len()];
        {
            let mut model = slf.try_borrow_mut()?;
            let inner = &mut model.inner;
            py.detach(|| inner.run(dt, &drives, &arms, &mut out))
                .map_err(to_py_err)?;
        }
        points_array(py, out)
    }
}
