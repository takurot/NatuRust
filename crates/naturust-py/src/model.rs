use naturust::{Condition, Drive, Options, Point, Points, Side, Volume, VOLUMES_ML};
use numpy::PyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PyString, PyTuple};

use crate::{arrays, repr, to_f64, to_py_err, NotAdultError};

const CONDITION_NAMES: [&str; 4] = ["none", "bra", "sports", "bikini"];
const KNOBS: [(&str, f64, f64); 2] = [("softness", 1.0, 2.0), ("damping", 0.25, 1.0)];
const STEP_MESSAGE: &str = "step() needs dt > 0 and nine finite drive values";

/// An optional argument for which an explicit `None` is a value, not a missing argument.
enum Given<'py> {
    Value(Bound<'py, PyAny>),
    Missing,
}

impl<'a, 'py> FromPyObject<'a, 'py> for Given<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(Given::Value(obj.to_owned()))
    }
}

/// Displacement of 19 surface points on one breast of an adult body.
#[pyclass(module = "naturust")]
#[derive(Clone)]
pub struct SwayModel {
    inner: naturust::SwayModel,
}

pub(crate) fn parse_condition(condition: &Bound<'_, PyAny>) -> PyResult<Condition> {
    // Use the same dict operation as natupy so CPython supplies the same error for an unhashable key.
    PyDict::new(condition.py()).call_method1("get", (condition,))?;
    let name = condition.cast::<PyString>().ok();
    match name.map(|s| s.to_cow().map(|s| s.parse::<Condition>())) {
        Some(Ok(Ok(c))) => Ok(c),
        _ => Err(PyValueError::new_err(format!(
            "condition must be one of {}: {}",
            repr(PyTuple::new(condition.py(), CONDITION_NAMES)?.as_any())?,
            repr(condition)?
        ))),
    }
}

pub(crate) fn parse_volume(volume: &Bound<'_, PyAny>) -> PyResult<Volume> {
    let py = volume.py();
    let volumes = PyTuple::new(py, VOLUMES_ML)?;
    let fail = || -> PyResult<PyErr> {
        Ok(PyValueError::new_err(format!(
            "volume_ml must be one of {} (one breast, largest {} mL): {}",
            repr(volumes.as_any())?,
            repr(PyFloat::new(py, naturust::MAX_VOLUME_ML).as_any())?,
            repr(volume)?
        )))
    };
    if !volumes.contains(volume)? {
        return Err(fail()?);
    }
    Volume::try_from(to_f64(volume)?).or_else(|_| Err(fail()?))
}

pub(crate) fn parse_side(side: &Bound<'_, PyAny>) -> PyResult<Side> {
    if side.eq("L")? {
        Ok(Side::Left)
    } else if side.eq("R")? {
        Ok(Side::Right)
    } else {
        Err(PyValueError::new_err(format!(
            "side must be 'L' or 'R': {}",
            repr(side)?
        )))
    }
}

/// natupy's `low <= x <= high` check on Python objects, then `float(x)`.
pub(crate) fn parse_knobs(values: [&Bound<'_, PyAny>; 2]) -> PyResult<[f64; 2]> {
    for (x, (name, low, high)) in values.iter().zip(KNOBS) {
        let py = x.py();
        if !(PyFloat::new(py, low).le(x)? && x.le(high)?) {
            return Err(PyValueError::new_err(format!(
                "{name} must be within {low} to {high}: {}",
                repr(x)?
            )));
        }
    }
    Ok([to_f64(values[0])?, to_f64(values[1])?])
}

/// `[float(x) for x in drive]`, keeping the first nine values and the count.
pub(crate) fn parse_drive(drive: &Bound<'_, PyAny>) -> PyResult<([f64; 9], usize)> {
    let mut values = [0.0; 9];
    let mut count = 0;
    let mut push = |x: &Bound<'_, PyAny>| -> PyResult<()> {
        let v = to_f64(x)?;
        if let Some(slot) = values.get_mut(count) {
            *slot = v;
        }
        count += 1;
        Ok(())
    };
    if let Ok(list) = drive.cast_exact::<PyList>() {
        for x in list.iter() {
            push(&x)?;
        }
    } else if let Ok(tuple) = drive.cast_exact::<PyTuple>() {
        for x in tuple.iter() {
            push(&x)?;
        }
    } else {
        for x in drive.try_iter()? {
            push(&x?)?;
        }
    }
    Ok((values, count))
}

pub(crate) fn points_dict<'py>(py: Python<'py>, points: &Points) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (point, xyz) in points.iter() {
        dict.set_item(point_name(py, point), PyTuple::new(py, xyz)?)?;
    }
    Ok(dict)
}

pub(crate) fn positions_dict<'py>(
    py: Python<'py>,
    rest: &Points,
    displacement: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (point, rest) in rest.iter() {
        let name = point_name(py, point);
        let moved = displacement.get_item(&name)?;
        let mut sums = Vec::with_capacity(3);
        for (a, b) in rest.iter().zip(moved.try_iter()?) {
            sums.push(PyFloat::new(py, *a).add(b?)?);
        }
        dict.set_item(name, PyTuple::new(py, sums)?)?;
    }
    Ok(dict)
}

pub(crate) fn drive_row(d: [f64; 9]) -> Drive {
    Drive {
        specific_force: [d[0], d[1], d[2]],
        angular_velocity: [d[3], d[4], d[5]],
        angular_acceleration: [d[6], d[7], d[8]],
    }
}

pub(crate) fn drives_and_arms(
    drives: &Bound<'_, PyAny>,
    arms: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<Drive>, Vec<f64>)> {
    let drives: Vec<_> = arrays::rows::<9>(drives, "drives")?
        .into_iter()
        .map(drive_row)
        .collect();
    let arms = match arms {
        Some(a) => arrays::vector(a, "arms", drives.len())?,
        None => vec![0.0; drives.len()],
    };
    Ok((drives, arms))
}

pub(crate) fn points_array(
    py: Python<'_>,
    out: Vec<Points>,
) -> PyResult<Bound<'_, PyArrayDyn<f64>>> {
    let frames = out.len();
    let values = out
        .into_iter()
        .map(|p| *p.as_array())
        .collect::<Vec<_>>()
        .into_flattened()
        .into_flattened();
    arrays::new_array(py, values, [frames, 19, 3])
}

fn point_name(py: Python<'_>, point: Point) -> Bound<'_, PyString> {
    PyString::intern(py, point.name())
}

#[pymethods]
impl SwayModel {
    #[new]
    #[pyo3(signature = (volume_ml, condition, *, adult = None, side = Given::Missing, softness = None, damping = None))]
    fn new(
        py: Python<'_>,
        volume_ml: &Bound<'_, PyAny>,
        condition: &Bound<'_, PyAny>,
        adult: Option<&Bound<'_, PyAny>>,
        side: Given<'_>,
        softness: Option<&Bound<'_, PyAny>>,
        damping: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if !adult.is_some_and(|a| a.is(PyBool::new(py, true))) {
            return Err(NotAdultError::new_err(
                "This model is for adult bodies only. Pass adult=True to confirm.",
            ));
        }
        let condition = parse_condition(condition)?;
        let volume = parse_volume(volume_ml)?;
        let side = match side {
            Given::Value(s) => parse_side(&s)?,
            Given::Missing => Side::Left,
        };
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
        naturust::SwayModel::new(volume, condition, true, options)
            .map(|inner| SwayModel { inner })
            .map_err(to_py_err)
    }

    /// Change softness and/or damping. This may be done in the middle of a motion.
    #[pyo3(signature = (*, softness = None, damping = None))]
    fn tune(
        slf: &Bound<'_, Self>,
        softness: Option<&Bound<'_, PyAny>>,
        damping: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let py = slf.py();
        let current = {
            let model = slf.try_borrow()?;
            [
                PyFloat::new(py, model.inner.softness()),
                PyFloat::new(py, model.inner.damping()),
            ]
        };
        let [softness, damping] = parse_knobs([
            softness.unwrap_or(current[0].as_any()),
            damping.unwrap_or(current[1].as_any()),
        ])?;
        slf.try_borrow_mut()?
            .inner
            .tune(Some(softness), Some(damping))
            .map_err(to_py_err)
    }

    /// Return to standing still. Call this before an unrelated motion.
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Advance by dt seconds and return {point: (x, y, z)}, the displacement from standing, in metres.
    #[pyo3(signature = (dt, drive, arm = Given::Missing))]
    fn step<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        dt: &Bound<'py, PyAny>,
        drive: &Bound<'py, PyAny>,
        arm: Given<'py>,
    ) -> PyResult<Bound<'py, PyDict>> {
        // Fails now if another thread is in run(): the drive iterable can let that run finish.
        drop(slf.try_borrow()?);
        let (d, count) = parse_drive(drive)?;
        let p = match &arm {
            Given::Value(a) => to_f64(a)?,
            Given::Missing => 0.0,
        };
        if count != 9 || !dt.gt(0)? {
            return Err(PyValueError::new_err(STEP_MESSAGE));
        }
        let dt_value: f64 = dt.extract()?;
        if !(dt_value.is_finite() && p.is_finite() && d.iter().all(|x| x.is_finite())) {
            return Err(PyValueError::new_err(STEP_MESSAGE));
        }
        if let (Given::Value(a), true) = (&arm, p.abs() > 1.00001) {
            return Err(PyValueError::new_err(format!(
                "arm must be within -1 to 1: {}",
                repr(a)?
            )));
        }
        // Borrowed only now: converting the drive may run Python code that reads this model.
        let moved = slf
            .try_borrow_mut()?
            .inner
            .step(dt_value, &drive_row(d), p)
            .map_err(to_py_err)?;
        points_dict(py, &moved)
    }

    /// step() once per row of drives (shape (N, 9)) with the same dt, as one (N, 19, 3) array.
    ///
    /// arms has shape (N,) and defaults to 0. Continues from the previous call. On a ValueError the
    /// state does not change. The GIL is released during the computation; using this model from
    /// another thread meanwhile raises RuntimeError. Needs NumPy.
    #[pyo3(signature = (dt, drives, arms = None))]
    fn run<'py>(
        slf: &Bound<'py, Self>,
        dt: &Bound<'py, PyAny>,
        drives: &Bound<'py, PyAny>,
        arms: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let py = slf.py();
        // Fails now if another thread is in run(): conversion below can let that run finish.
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

    /// Add a displacement returned by step() to the standing shape.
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

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }
}
