//! `SwayModel`, following the step order of docs/SPEC.md 4.2.
use crate::coefficients::{self, coefficients, Coefficients, OUTPUTS};
use crate::dynamics::{DissipationBranch, Dynamics};
use crate::history::History;
use crate::math::{cross, lag, weighted_sums};
use crate::readout::read;
use crate::readout400::Readout400;
use crate::{
    Condition, Drive, Error, Options, Points, Side, Volume, DAMPING_RANGE, GRAVITY, SOFTNESS_RANGE,
};

const MAX_DT: f64 = 3600.0;
const MAX_ARM: f64 = 1.00001;
const FORCE_LAG: f64 = 0.015;
const DRIVE_LIMITS: [f64; 9] = [
    100.0, 100.0, 100.0, 40.0, 40.0, 40.0, 1000.0, 1000.0, 1000.0,
];

/// Displacement of 19 surface points on one breast of an adult body.
///
/// Everything was identified on the left breast; [`Side::Right`] is its exact mirror image.
#[derive(Clone)]
pub struct SwayModel {
    volume: Volume,
    condition: Condition,
    options: Options,
    c: &'static Coefficients,
    rest: Points,
    dynamics: Dynamics,
    history: History,
    extra: Option<Readout400>,
    force: [f64; 3],
    last: Option<([f64; 9], f64)>,
}

impl std::fmt::Debug for SwayModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwayModel")
            .field("volume", &self.volume)
            .field("condition", &self.condition)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

pub(crate) fn check_tuning(softness: f64, damping: f64) -> Result<(), Error> {
    for (name, value, range) in [
        ("softness", softness, SOFTNESS_RANGE),
        ("damping", damping, DAMPING_RANGE),
    ] {
        if !range.contains(&value) {
            return Err(Error::OutOfRange { name, value });
        }
    }
    Ok(())
}

pub(crate) fn check_dt(dt: f64, frame: Option<usize>) -> Result<(), Error> {
    let invalid = |reason| Err(Error::InvalidStep { frame, reason });
    if !(dt > 0.0 && dt.is_finite()) {
        return invalid("dt must be positive and finite");
    }
    if dt > MAX_DT {
        return invalid("dt must be at most 3600 s");
    }
    Ok(())
}

pub(crate) fn check_input(drive: &[f64; 9], arm: f64, frame: Option<usize>) -> Result<(), Error> {
    if !(arm.is_finite() && drive.iter().all(|x| x.is_finite())) {
        return Err(Error::InvalidStep {
            frame,
            reason: "drive and arm must be finite",
        });
    }
    if arm.abs() > MAX_ARM {
        return Err(Error::ArmOutOfRange { frame, value: arm });
    }
    Ok(())
}

pub(crate) fn check_bounded_input(
    drive: &[f64; 9],
    arm: f64,
    frame: Option<usize>,
) -> Result<(), Error> {
    check_input(drive, arm, frame)?;
    if drive
        .iter()
        .zip(DRIVE_LIMITS)
        .any(|(value, limit)| value.abs() > limit)
    {
        return Err(Error::InvalidStep {
            frame,
            reason: "drive outside the experimental limits",
        });
    }
    Ok(())
}

pub(crate) fn flatten(drive: &Drive) -> [f64; 9] {
    let [f, w, a] = [
        drive.specific_force,
        drive.angular_velocity,
        drive.angular_acceleration,
    ];
    [f[0], f[1], f[2], w[0], w[1], w[2], a[0], a[1], a[2]]
}

pub(crate) fn validate_run(
    dt: f64,
    drives: &[Drive],
    arms: &[f64],
    out_len: usize,
) -> Result<(), Error> {
    validate_run_with(dt, drives, arms, out_len, check_dt, check_input)
}

pub(crate) fn validate_run_with(
    dt: f64,
    drives: &[Drive],
    arms: &[f64],
    out_len: usize,
    check_dt: impl FnOnce(f64, Option<usize>) -> Result<(), Error>,
    mut check_input: impl FnMut(&[f64; 9], f64, Option<usize>) -> Result<(), Error>,
) -> Result<(), Error> {
    for actual in [arms.len(), out_len] {
        if actual != drives.len() {
            return Err(Error::LengthMismatch {
                expected: drives.len(),
                actual,
            });
        }
    }
    check_dt(dt, (!drives.is_empty()).then_some(0))?;
    for (i, (drive, &arm)) in drives.iter().zip(arms).enumerate() {
        check_input(&flatten(drive), arm, Some(i))?;
    }
    Ok(())
}

/// Specific force at the resting centre of the tissue.
fn force_at_rest(c: &coefficients::Dynamics, d: &[f64; 9]) -> [f64; 3] {
    let r = &c.center;
    let w = [d[3], d[4], d[5]];
    let euler = cross(&[d[6], d[7], d[8]], r);
    let centrifugal = cross(&w, &cross(&w, r));
    std::array::from_fn(|i| d[i] - euler[i] - centrifugal[i] + if i == 1 { GRAVITY } else { 0.0 })
}

impl SwayModel {
    /// A model standing still. `adult` must be `true`: the model describes, and may only be
    /// attached to, adult bodies.
    pub fn new(
        volume: Volume,
        condition: Condition,
        adult: bool,
        options: Options,
    ) -> Result<Self, Error> {
        if !adult {
            return Err(Error::NotAdult);
        }
        check_tuning(options.softness, options.damping)?;
        let c = coefficients(volume, condition);
        let sign = sign(options.side);
        let rest = Points::from(c.readout.rest.map(|[x, y, z]| [sign * x, y, z]));
        Ok(SwayModel {
            volume,
            condition,
            options,
            c,
            rest,
            dynamics: Dynamics::new(&c.dynamics, options.softness, options.damping),
            history: History::default(),
            extra: c.readout400.as_ref().map(Readout400::new),
            force: [0.0; 3],
            last: None,
        })
    }

    /// Advance by `dt` seconds and return the displacement of each point from standing, in metres.
    ///
    /// `drive` is taken as linear between calls; the first call only sets the starting input.
    /// `arm` is the arm swing, -1 to 1. On an error the state is unchanged.
    pub fn step(&mut self, dt: f64, drive: &Drive, arm: f64) -> Result<Points, Error> {
        let d = flatten(drive);
        check_dt(dt, None)?;
        check_input(&d, arm, None)?;
        Ok(self.advance(dt, d, arm))
    }

    /// [`step`](Self::step) once per frame with the same `dt`, writing each result to `out`.
    ///
    /// Continues from the previous call. Every input is checked first: on an error, which names
    /// the first invalid frame, neither the state nor `out` changes.
    pub fn run(
        &mut self,
        dt: f64,
        drives: &[Drive],
        arms: &[f64],
        out: &mut [Points],
    ) -> Result<(), Error> {
        validate_run(dt, drives, arms, out.len())?;
        for ((drive, &arm), o) in drives.iter().zip(arms).zip(out) {
            *o = self.advance(dt, flatten(drive), arm);
        }
        Ok(())
    }

    pub(crate) fn advance(&mut self, dt: f64, d: [f64; 9], arm: f64) -> Points {
        self.advance_with::<true, _>(dt, d, arm, &mut ())
    }

    pub(crate) fn motion_is_finite(&self) -> bool {
        self.dynamics
            .z()
            .iter()
            .chain(self.dynamics.v())
            .chain(&self.force)
            .all(|x| x.is_finite())
    }

    pub(crate) fn advance_with<const HISTORY: bool, B: DissipationBranch>(
        &mut self,
        dt: f64,
        mut d: [f64; 9],
        arm: f64,
        branch: &mut B,
    ) -> Points {
        let mut p = arm;
        if self.options.side == Side::Right {
            for k in [0, 4, 5, 7, 8] {
                d[k] = -d[k];
            }
            p = -p;
        }
        if let Some((d0, p0)) = self.last {
            if HISTORY {
                self.dynamics.step(dt, &d0, &d, p0, p);
            } else {
                self.dynamics.step_with(dt, &d0, &d, p0, p, branch);
            }
            if self.volume != Volume::Ml743_54 {
                let c = &self.c.dynamics;
                self.force = lag(
                    &self.force,
                    &force_at_rest(c, &d0),
                    &force_at_rest(c, &d),
                    dt,
                    FORCE_LAG,
                );
            }
        }
        self.last = Some((d, p));
        let (z, v) = (self.dynamics.z(), self.dynamics.v());
        let mut out = read(&self.c.readout, z, v, &self.force, p);
        if HISTORY {
            if let Some(extra) = &mut self.extra {
                out = extra.step(dt, &d, p, z, v, &out);
            }
            let history = self.history.step(dt, &d, p);
            let (weights, cap) = (&self.c.history.weights, self.c.history.cap_mm);
            let sums = weighted_sums::<OUTPUTS>(weights, &history);
            for (x, &sum) in out.iter_mut().zip(&sums) {
                // max(-cap, min(cap, sum)) as Python evaluates it.
                let low = if sum < cap { sum } else { cap };
                *x += 0.001 * if low > -cap { low } else { -cap };
            }
        }
        let sign = sign(self.options.side);
        Points::from(std::array::from_fn(|i| {
            [sign * out[3 * i], out[3 * i + 1], out[3 * i + 2]]
        }))
    }

    /// Change softness and/or damping, also in the middle of a motion. `None` keeps the value.
    /// If either is out of range, neither changes.
    pub fn tune(&mut self, softness: Option<f64>, damping: Option<f64>) -> Result<(), Error> {
        let softness = softness.unwrap_or(self.options.softness);
        let damping = damping.unwrap_or(self.options.damping);
        check_tuning(softness, damping)?;
        (self.options.softness, self.options.damping) = (softness, damping);
        self.dynamics.tune(softness, damping);
        Ok(())
    }

    /// Return to standing still, keeping softness and damping. Call this before an unrelated motion.
    pub fn reset(&mut self) {
        let (c, options) = (self.c, self.options);
        self.dynamics = Dynamics::new(&c.dynamics, options.softness, options.damping);
        self.history = History::default();
        self.extra = c.readout400.as_ref().map(Readout400::new);
        self.force = [0.0; 3];
        self.last = None;
    }

    /// The standing shape, mirrored for the right side.
    pub fn rest(&self) -> &Points {
        &self.rest
    }

    /// A displacement returned by [`step`](Self::step) added to the standing shape.
    pub fn positions(&self, displacement: &Points) -> Points {
        let (r, d) = (self.rest.as_array(), displacement.as_array());
        Points::from(std::array::from_fn(|i| {
            std::array::from_fn(|k| r[i][k] + d[i][k])
        }))
    }

    pub fn volume(&self) -> Volume {
        self.volume
    }

    pub fn condition(&self) -> Condition {
        self.condition
    }

    pub fn side(&self) -> Side {
        self.options.side
    }

    pub fn softness(&self) -> f64 {
        self.options.softness
    }

    pub fn damping(&self) -> f64 {
        self.options.damping
    }
}

fn sign(side: Side) -> f64 {
    match side {
        Side::Left => 1.0,
        Side::Right => -1.0,
    }
}
