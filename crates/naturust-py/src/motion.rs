use naturust::{Drive, MotionLimits, PoseSample};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::drive::{position, rotation};
use crate::to_py_err;

type DriveRow = [f64; 9];

fn row(drive: Drive) -> DriveRow {
    let [x, y, z] = drive.specific_force;
    let [wx, wy, wz] = drive.angular_velocity;
    let [ax, ay, az] = drive.angular_acceleration;
    [x, y, z, wx, wy, wz, ax, ay, az]
}

fn limits(max_gap_s: f64, max_speed_m_s: f64, max_angular_speed_rad_s: f64) -> MotionLimits {
    MotionLimits {
        max_gap_s,
        max_speed_m_s,
        max_angular_speed_rad_s,
    }
}

/// Convert timestamped poses to a uniform clock and a row of chest drive per output timestamp.
#[pyfunction]
#[pyo3(signature = (times_s, positions, rotations, fps, *, loop_period_s=None, cutoff_hz=None,
    max_gap_s=0.1, max_speed_m_s=20.0, max_angular_speed_rad_s=40.0))]
#[expect(
    clippy::too_many_arguments,
    reason = "explicit keyword-only pose limits in Python"
)]
pub fn drive_from_timed_poses(
    times_s: &Bound<'_, PyAny>,
    positions: &Bound<'_, PyAny>,
    rotations: &Bound<'_, PyAny>,
    fps: f64,
    loop_period_s: Option<f64>,
    cutoff_hz: Option<f64>,
    max_gap_s: f64,
    max_speed_m_s: f64,
    max_angular_speed_rad_s: f64,
) -> PyResult<(Vec<f64>, Vec<DriveRow>)> {
    let times = times_s
        .try_iter()?
        .map(|t| t?.extract())
        .collect::<PyResult<Vec<_>>>()?;
    let positions = positions
        .try_iter()?
        .map(|p| position(&p?))
        .collect::<PyResult<Vec<_>>>()?;
    let rotations = rotations
        .try_iter()?
        .map(|r| rotation(&r?))
        .collect::<PyResult<Vec<_>>>()?;
    if times.len() != positions.len() || times.len() != rotations.len() {
        return Err(PyValueError::new_err(
            "timestamps, positions and rotations must have equal lengths",
        ));
    }
    let samples = times
        .into_iter()
        .zip(positions)
        .zip(rotations)
        .map(|((time_s, position_m), rotation)| PoseSample {
            time_s,
            position_m,
            rotation,
        })
        .collect::<Vec<_>>();
    let limits = limits(max_gap_s, max_speed_m_s, max_angular_speed_rad_s);
    let frames = times_s
        .py()
        .detach(|| {
            naturust::drive_from_timed_poses(&samples, fps, loop_period_s, cutoff_hz, limits)
        })
        .map_err(to_py_err)?;
    Ok(frames.into_iter().map(|f| (f.time_s, row(f.drive))).unzip())
}

/// Experimental causal thorax input filter with a two-pose warmup.
#[pyclass(module = "naturust._naturust")]
pub struct CausalDriveFilter(naturust::CausalDriveFilter);

#[pymethods]
impl CausalDriveFilter {
    #[new]
    #[pyo3(signature = (*, cutoff_hz=None, max_gap_s=0.1, max_speed_m_s=20.0, max_angular_speed_rad_s=40.0))]
    fn new(
        cutoff_hz: Option<f64>,
        max_gap_s: f64,
        max_speed_m_s: f64,
        max_angular_speed_rad_s: f64,
    ) -> PyResult<Self> {
        let limits = limits(max_gap_s, max_speed_m_s, max_angular_speed_rad_s);
        Ok(Self(
            naturust::CausalDriveFilter::new(cutoff_hz, limits).map_err(to_py_err)?,
        ))
    }

    /// Use one new pose. Return None during warmup or a timestamp and nine drive values.
    fn push(
        &mut self,
        time_s: f64,
        position_m: &Bound<'_, PyAny>,
        rotation_matrix: &Bound<'_, PyAny>,
    ) -> PyResult<Option<(f64, DriveRow)>> {
        let pose = PoseSample {
            time_s,
            position_m: position(position_m)?,
            rotation: rotation(rotation_matrix)?,
        };
        Ok(self
            .0
            .push(pose)
            .map_err(to_py_err)?
            .map(|f| (f.time_s, row(f.drive))))
    }

    /// Empty the filter history after a gap or an unrelated motion.
    fn reset(&mut self) {
        self.0.reset()
    }
}
