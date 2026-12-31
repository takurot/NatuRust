use naturust::{Options, Points, Side, V2Config};
use numpy::PyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyString};

use crate::model::{
    drive_row, drives_and_arms, parse_condition, parse_drive, parse_knobs, parse_side,
    parse_volume, points_array, points_dict, positions_dict,
};
use crate::{arrays, to_f64, to_py_err, NotAdultError};

fn config(
    residual: &str,
    relaxation_seconds: Option<f64>,
    stiffness_fraction: Option<f64>,
) -> PyResult<V2Config> {
    match (residual, relaxation_seconds, stiffness_fraction) {
        ("v1", None, None) => Ok(V2Config::V1),
        ("no_history", None, None) => Ok(V2Config::NoHistory),
        ("maxwell", Some(relaxation_seconds), Some(stiffness_fraction)) => Ok(V2Config::Maxwell {
            relaxation_seconds,
            stiffness_fraction,
        }),
        ("maxwell", ..) => Err(PyValueError::new_err(
            "maxwell requires relaxation_seconds and stiffness_fraction",
        )),
        ("v1" | "no_history", ..) => Err(PyValueError::new_err(
            "relaxation parameters are only valid for maxwell",
        )),
        _ => Err(PyValueError::new_err(
            "residual must be 'v1', 'no_history', or 'maxwell'",
        )),
    }
}

/// Experimental five-coordinate model with the V1 geometry and 19-point readout.
#[pyclass(module = "naturust")]
#[derive(Clone)]
pub struct BiomechanicsV2 {
    inner: naturust::BiomechanicsV2,
}

#[pymethods]
impl BiomechanicsV2 {
    #[new]
    #[pyo3(signature = (volume_ml, condition, *, adult = None, side = "L", softness = None,
        damping = None, residual = "no_history", relaxation_seconds = None, stiffness_fraction = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        volume_ml: &Bound<'_, PyAny>,
        condition: &Bound<'_, PyAny>,
        adult: Option<&Bound<'_, PyAny>>,
        side: &str,
        softness: Option<&Bound<'_, PyAny>>,
        damping: Option<&Bound<'_, PyAny>>,
        residual: &str,
        relaxation_seconds: Option<f64>,
        stiffness_fraction: Option<f64>,
    ) -> PyResult<Self> {
        if !adult.is_some_and(|a| a.is(PyBool::new(py, true))) {
            return Err(NotAdultError::new_err(
                "This model is for adult bodies only. Pass adult=True to confirm.",
            ));
        }
        let condition = parse_condition(condition)?;
        let volume = parse_volume(volume_ml)?;
        let side = parse_side(PyString::new(py, side).as_any())?;
        let one = PyFloat::new(py, 1.0);
        let [softness, damping] = parse_knobs([
            softness.unwrap_or(one.as_any()),
            damping.unwrap_or(one.as_any()),
        ])?;
        let options = Options {
            side,
            softness,
            damping,
        };
        let config = config(residual, relaxation_seconds, stiffness_fraction)?;
        let inner = naturust::BiomechanicsV2::with_config(volume, condition, true, options, config)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[pyo3(signature = (dt, drive, arm = None))]
    fn step<'py>(
        slf: &Bound<'py, Self>,
        dt: &Bound<'py, PyAny>,
        drive: &Bound<'py, PyAny>,
        arm: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        drop(slf.try_borrow()?);
        let py = slf.py();
        let (values, count) = parse_drive(drive)?;
        if count != 9 {
            return Err(PyValueError::new_err("step() needs nine drive values"));
        }
        let dt = to_f64(dt).map_err(|e| arrays::overflow_as_value_error(py, e))?;
        let arm = arm
            .map(to_f64)
            .transpose()
            .map_err(|e| arrays::overflow_as_value_error(py, e))?
            .unwrap_or(0.0);
        let moved = slf
            .try_borrow_mut()?
            .inner
            .step(dt, &drive_row(values), arm)
            .map_err(to_py_err)?;
        points_dict(py, &moved)
    }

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

    fn positions<'py>(
        &self,
        py: Python<'py>,
        displacement: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        positions_dict(py, self.inner.rest(), displacement)
    }

    #[getter]
    fn rest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        points_dict(py, self.inner.rest())
    }

    #[getter]
    fn volume_ml(&self) -> f64 {
        self.inner.volume().ml()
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
        self.inner.softness()
    }

    #[getter]
    fn damping(&self) -> f64 {
        self.inner.damping()
    }

    #[getter]
    fn schema_version(&self) -> u32 {
        naturust::V2_SCHEMA_VERSION
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }
}
