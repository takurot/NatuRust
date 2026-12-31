//! Experimental conversion of timestamped thorax motion to the existing model input.

mod rotation;

use std::f64::consts::TAU;

use crate::{Drive, Error, GRAVITY};
use rotation::Quaternion;

type Vec3 = [f64; 3];
type Rotation = [[f64; 3]; 3];
type WorldDerivatives = [f64; 9];

const MIN_DT: f64 = 1e-6;
const MAX_OUTPUT_DT: f64 = 0.1;
const MAX_OUTPUT_FRAMES: usize = 1_000_000;

/// A thorax pose with a timestamp in seconds. Rotation columns are the thorax axes in world space.
/// Position is in metres, with Y up. Divide position by body size first when body size is not 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseSample {
    pub time_s: f64,
    pub position_m: [f64; 3],
    pub rotation: [[f64; 3]; 3],
}

/// Chest-frame drive and its output clock timestamp in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimedDrive {
    pub time_s: f64,
    pub drive: Drive,
}

/// Input limits for rejecting missing frames and motion discontinuities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionLimits {
    /// Maximum interval between poses. Must be within 1 microsecond through 1 second.
    pub max_gap_s: f64,
    pub max_speed_m_s: f64,
    pub max_angular_speed_rad_s: f64,
}

impl Default for MotionLimits {
    fn default() -> Self {
        Self {
            max_gap_s: 0.1,
            max_speed_m_s: 20.0,
            max_angular_speed_rad_s: 40.0,
        }
    }
}

impl MotionLimits {
    fn validate(self) -> Result<(), Error> {
        if !(MIN_DT..=1.0).contains(&self.max_gap_s)
            || !positive_finite(self.max_speed_m_s)
            || !positive_finite(self.max_angular_speed_rad_s)
        {
            return Err(invalid("invalid gap or speed limit"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Pose {
    t: f64,
    position: Vec3,
    orientation: Quaternion,
}

impl TryFrom<PoseSample> for Pose {
    type Error = Error;

    fn try_from(sample: PoseSample) -> Result<Self, Error> {
        if !(sample.time_s.is_finite() && sample.position_m.iter().all(|x| x.is_finite())) {
            return Err(invalid("timestamp and position must be finite"));
        }
        Ok(Self {
            t: sample.time_s,
            position: sample.position_m,
            orientation: Quaternion::from_matrix(sample.rotation)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    dt: f64,
    velocity: Vec3,
    omega: Vec3,
}

impl Interval {
    fn new(a: Pose, b: Pose, dt: f64, limits: MotionLimits) -> Result<Self, Error> {
        if !dt.is_finite() || dt < MIN_DT - clock_slack(a.t, b.t, MIN_DT) {
            return Err(invalid(
                "timestamps must increase by at least 1 microsecond",
            ));
        }
        if dt > limits.max_gap_s + clock_slack(a.t, b.t, limits.max_gap_s) {
            return Err(invalid("gap between poses exceeds max_gap_s"));
        }
        let velocity = std::array::from_fn(|i| (b.position[i] - a.position[i]) / dt);
        let time_roundoff = clock_slack(a.t, b.t, dt) / dt;
        if exceeds_speed(norm(velocity), limits.max_speed_m_s, time_roundoff) {
            return Err(invalid("translation exceeds max_speed_m_s"));
        }
        let omega = a.orientation.relative_to(b.orientation)?.map(|x| x / dt);
        if exceeds_speed(norm(omega), limits.max_angular_speed_rad_s, time_roundoff) {
            return Err(invalid("rotation exceeds max_angular_speed_rad_s"));
        }
        Ok(Self {
            dt,
            velocity,
            omega,
        })
    }
}

fn clock_slack(a: f64, b: f64, interval: f64) -> f64 {
    (f64::EPSILON * a.abs().max(b.abs())).min(interval * 1e-4)
}

fn exceeds_speed(speed: f64, limit: f64, time_roundoff: f64) -> bool {
    !speed.is_finite() || speed - limit > limit * (time_roundoff + 8.0 * f64::EPSILON)
}

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidPoses { reason }
}

fn norm([x, y, z]: Vec3) -> f64 {
    x.hypot(y).hypot(z)
}

fn tau(cutoff_hz: Option<f64>) -> Result<Option<f64>, Error> {
    match cutoff_hz {
        Some(hz) if (0.001..=1e5).contains(&hz) => Ok(Some(1.0 / (TAU * hz))),
        Some(_) => Err(invalid("cutoff_hz must be within 0.001 through 100000 Hz")),
        None => Ok(None),
    }
}

fn derivatives(before: Interval, after: Interval) -> WorldDerivatives {
    let span = before.dt + after.dt;
    let acc =
        std::array::from_fn::<_, 3, _>(|i| 2.0 * (after.velocity[i] - before.velocity[i]) / span);
    let omega = std::array::from_fn::<_, 3, _>(|i| {
        (after.dt / span) * before.omega[i] + (before.dt / span) * after.omega[i]
    });
    let alpha = std::array::from_fn::<_, 3, _>(|i| 2.0 * (after.omega[i] - before.omega[i]) / span);
    let [x, y, z] = acc;
    let [wx, wy, wz] = omega;
    let [ax, ay, az] = alpha;
    [x, y, z, wx, wy, wz, ax, ay, az]
}

fn to_drive(values: WorldDerivatives, orientation: Quaternion) -> Result<Drive, Error> {
    let [x, y, z, wx, wy, wz, ax, ay, az] = values;
    let drive = Drive {
        specific_force: orientation.world_to_thorax([-x, -y - GRAVITY, -z]),
        angular_velocity: orientation.world_to_thorax([wx, wy, wz]),
        angular_acceleration: orientation.world_to_thorax([ax, ay, az]),
    };
    if [
        drive.specific_force,
        drive.angular_velocity,
        drive.angular_acceleration,
    ]
    .iter()
    .flatten()
    .all(|x| x.is_finite())
    {
        Ok(drive)
    } else {
        Err(invalid("pose derivatives overflowed"))
    }
}

fn filter_pass(
    values: &[WorldDerivatives],
    intervals: &[Interval],
    looped: bool,
    reversed: bool,
    tau: f64,
) -> Vec<WorldDerivatives> {
    let n = values.len();
    let index = |i| if reversed { n - 1 - i } else { i };
    let pass = |mut state: WorldDerivatives, mut emit: Option<&mut Vec<WorldDerivatives>>| {
        for i in 0..n {
            let j = index(i);
            if looped || i > 0 {
                let previous = index((i + n - 1) % n);
                let dt = intervals[if reversed { j } else { previous }].dt;
                let gain = -(-dt / tau).exp_m1();
                state = std::array::from_fn(|k| state[k] + gain * (values[j][k] - state[k]));
            }
            if let Some(output) = &mut emit {
                output.push(state);
            }
        }
        state
    };
    let initial = if looped {
        let period: f64 = intervals.iter().map(|interval| interval.dt).sum();
        let gain = -(-period / tau).exp_m1();
        pass([0.0; 9], None).map(|x| x / gain)
    } else {
        values[index(0)]
    };
    let mut output = Vec::with_capacity(n);
    pass(initial, Some(&mut output));
    if reversed {
        output.reverse();
    }
    output
}

/// Experimental offline conversion of irregular poses to a uniform timeline starting at the first
/// timestamp. A loop needs an explicit `loop_period_s` that spans a whole number of output frames.
/// Supply each pose once and omit the duplicated last frame. The loop seam is checked like any
/// other interval. For open motion, output stops at the last grid point inside the pose track.
///
/// Derivatives are estimated at the original timestamps then interpolated in the world frame,
/// with shortest-arc interpolation of the thorax orientation. Choose `cutoff_hz` below
/// output Nyquist for optional forward/backward smoothing before resampling. The limit and
/// filter settings also reject unsafe intervals and pose discontinuities.
pub fn drive_from_timed_poses(
    samples: &[PoseSample],
    fps: f64,
    loop_period_s: Option<f64>,
    cutoff_hz: Option<f64>,
    limits: MotionLimits,
) -> Result<Vec<TimedDrive>, Error> {
    limits.validate()?;
    if samples.len() < 3 {
        return Err(invalid("need at least 3 poses"));
    }
    let output_dt = fps.recip();
    if !(MIN_DT..=MAX_OUTPUT_DT).contains(&output_dt) {
        return Err(invalid("fps must be within 10 through 1000000 Hz"));
    }
    if cutoff_hz.is_some_and(|hz| hz >= fps / 2.0) {
        return Err(invalid("offline cutoff_hz must be below output Nyquist"));
    }
    let time_constant = tau(cutoff_hz)?;

    let poses = samples
        .iter()
        .copied()
        .map(Pose::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let first = poses[0];
    let last = poses[poses.len() - 1];
    let duration = last.t - first.t;
    let mut intervals = poses
        .windows(2)
        .map(|w| Interval::new(w[0], w[1], w[1].t - w[0].t, limits))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(period) = loop_period_s {
        intervals.push(Interval::new(last, first, period - duration, limits)?);
    }

    let frame_span = loop_period_s.unwrap_or(duration) * fps;
    let tolerance = 32.0 * f64::EPSILON * frame_span;
    let (frames, snap_endpoint) = if loop_period_s.is_some() {
        if (frame_span - frame_span.round()).abs() > tolerance {
            return Err(invalid(
                "loop period must span a whole number of output frames",
            ));
        }
        (frame_span.round(), false)
    } else {
        let nearest_end_frame = frame_span.round();
        let end_offset = nearest_end_frame / fps;
        let endpoint = first.t + end_offset;
        let addition_scale = first.t.abs() + end_offset.abs();
        let aligned = (endpoint - last.t).abs() <= clock_slack(addition_scale, last.t, output_dt);
        if aligned || endpoint < last.t {
            (nearest_end_frame + 1.0, aligned)
        } else {
            (nearest_end_frame, false)
        }
    };
    if !(3.0..=MAX_OUTPUT_FRAMES as f64).contains(&frames) {
        return Err(invalid("output must contain 3 through 1000000 frames"));
    }

    let n = poses.len();
    let looped = loop_period_s.is_some();
    let derivatives_at = |i: usize| {
        let i = if looped { i } else { i.clamp(1, n - 2) };
        derivatives(intervals[(i + n - 1) % n], intervals[i])
    };
    let values: Vec<_> = (0..n).map(derivatives_at).collect();
    let values = if let Some(tau) = time_constant {
        let forward = filter_pass(&values, &intervals, looped, false, tau);
        filter_pass(&forward, &intervals, looped, true, tau)
    } else {
        values
    };

    let frames = frames as usize;
    let mut left = 0;
    let mut prev_t = None;
    (0..frames)
        .map(|i| {
            let t = if snap_endpoint && i == frames - 1 {
                last.t
            } else {
                first.t + i as f64 / fps
            };
            if prev_t.is_some_and(|previous| t <= previous) {
                return Err(invalid(
                    "output interval is too small for the absolute timestamp",
                ));
            }
            prev_t = Some(t);
            while left < n - 2 + usize::from(looped) && t > poses[left + 1].t {
                left += 1;
            }
            let right = (left + 1) % n;
            let ratio = ((t - poses[left].t) / intervals[left].dt).clamp(0.0, 1.0);
            let interpolated =
                std::array::from_fn(|k| (1.0 - ratio) * values[left][k] + ratio * values[right][k]);
            let orientation = poses[left]
                .orientation
                .slerp(poses[right].orientation, ratio);
            Ok(TimedDrive {
                time_s: t,
                drive: to_drive(interpolated, orientation)?,
            })
        })
        .collect()
}

/// Experimental causal filter. One new pose produces at most one drive at its arrival timestamp.
/// The first two poses establish history. See `docs/REALISM_MOTION.md` for latency.
#[derive(Clone, Debug)]
pub struct CausalDriveFilter {
    limits: MotionLimits,
    tau: Option<f64>,
    previous: Option<Pose>,
    interval: Option<Interval>,
    filtered: Option<WorldDerivatives>,
}

impl CausalDriveFilter {
    /// Use the supplied one-pole cutoff in Hz, or `None` for the backward differences alone.
    pub fn new(cutoff_hz: Option<f64>, limits: MotionLimits) -> Result<Self, Error> {
        limits.validate()?;
        Ok(Self {
            limits,
            tau: tau(cutoff_hz)?,
            previous: None,
            interval: None,
            filtered: None,
        })
    }

    /// Empty filter history. Reset the model as well after a gap or unrelated motion.
    pub fn reset(&mut self) {
        (self.previous, self.interval, self.filtered) = (None, None, None);
    }

    /// Use the current and earlier poses. Rejected samples leave filter state unchanged.
    pub fn push(&mut self, sample: PoseSample) -> Result<Option<TimedDrive>, Error> {
        let pose = Pose::try_from(sample)?;
        let Some(previous) = self.previous else {
            self.previous = Some(pose);
            return Ok(None);
        };
        let now = Interval::new(previous, pose, pose.t - previous.t, self.limits)?;
        let Some(before) = self.interval else {
            (self.previous, self.interval) = (Some(pose), Some(now));
            return Ok(None);
        };

        let raw = derivatives(before, now);
        let values = if let (Some(old), Some(tau)) = (self.filtered, self.tau) {
            let gain = -(-now.dt / tau).exp_m1();
            std::array::from_fn(|k| old[k] + gain * (raw[k] - old[k]))
        } else {
            raw
        };
        let drive = to_drive(values, pose.orientation)?;
        (self.previous, self.interval, self.filtered) = (Some(pose), Some(now), Some(values));
        Ok(Some(TimedDrive {
            time_s: pose.t,
            drive,
        }))
    }
}
