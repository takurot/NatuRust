use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::to_py_err;

/// Exactly `N` items of a Python iterable; SPEC 9 rejects the extra values natupy ignores.
fn exactly<const N: usize, T: Copy + Default>(
    values: &Bound<'_, PyAny>,
    what: &str,
    item: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<[T; N]> {
    let mut out = [T::default(); N];
    let mut count = 0;
    for x in values.try_iter()? {
        let x = x?;
        let slot = out
            .get_mut(count)
            .ok_or_else(|| PyValueError::new_err(format!("invalid poses: {what}")))?;
        *slot = item(&x)?;
        count += 1;
    }
    if count == N {
        Ok(out)
    } else {
        Err(PyValueError::new_err(format!("invalid poses: {what}")))
    }
}

pub(super) fn position(p: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    exactly(p, "each position must have 3 values", |x| x.extract())
}

pub(super) fn rotation(r: &Bound<'_, PyAny>) -> PyResult<[[f64; 3]; 3]> {
    const WHAT: &str = "each rotation must be 3 x 3";
    exactly(r, WHAT, |row| exactly(row, WHAT, |x| x.extract()))
}

/// Arm input from the upper-arm angles seen from the thorax (degrees, hanging = 0, forward = +).
#[pyfunction]
pub fn arm_swing(left_deg: f64, right_deg: f64) -> f64 {
    naturust::arm_swing(left_deg, right_deg)
}

/// Return one nine-number drive per frame.
#[pyfunction]
#[pyo3(signature = (positions, rotations, fps, r#loop = None))]
pub fn drive_from_poses<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    rotations: &Bound<'py, PyAny>,
    fps: &Bound<'py, PyAny>,
    r#loop: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let n = positions.len()?;
    if n != rotations.len()? || n < 3 || !fps.gt(0)? {
        return Err(PyValueError::new_err(
            "need at least 3 frames, as many rotations as positions, and fps > 0",
        ));
    }
    let positions = positions
        .try_iter()?
        .map(|p| position(&p?))
        .collect::<PyResult<Vec<_>>>()?;
    let rotations = rotations
        .try_iter()?
        .map(|r| rotation(&r?))
        .collect::<PyResult<Vec<_>>>()?;
    let looped = match r#loop {
        Some(x) => x.is_truthy()?,
        None => false,
    };
    let drives = naturust::drive_from_poses(&positions, &rotations, fps.extract()?, looped)
        .map_err(to_py_err)?;
    let rows = drives.iter().map(|d| {
        let mut row = [0.0; 9];
        row[..3].copy_from_slice(&d.specific_force);
        row[3..6].copy_from_slice(&d.angular_velocity);
        row[6..].copy_from_slice(&d.angular_acceleration);
        PyList::new(py, row)
    });
    PyList::new(py, rows.collect::<PyResult<Vec<_>>>()?)
}
