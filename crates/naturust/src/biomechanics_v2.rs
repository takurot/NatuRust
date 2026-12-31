use crate::dynamics::{DissipationBranch, DOF};
use crate::model::{check_bounded_input, check_dt, flatten, validate_run_with};
use crate::{Condition, Drive, Error, Options, Points, Side, SwayModel, Volume};

/// Version of the experimental coefficient and residual contract.
pub const V2_SCHEMA_VERSION: u32 = 1;

const MAX_DT: f64 = 0.1;

/// Choose a readout residual or a passive branch. All modes use the same 19 surface points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum V2Config {
    /// The complete V1 model, including the learned history and 400 mL bra correction.
    V1,
    /// Keep the V1 dynamics and base readout. Leave out both fitted memory corrections.
    #[default]
    NoHistory,
    /// The no-history model plus one Maxwell branch per V1 generalized coordinate.
    Maxwell {
        /// Positive finite relaxation time in seconds. This value is set by the caller.
        relaxation_seconds: f64,
        /// Ratio to the positive diagonal of the tuned V1 stiffness, from 0 to 1.
        stiffness_fraction: f64,
    },
}

#[derive(Clone, Debug)]
struct Maxwell {
    relaxation_seconds: f64,
    stiffness_fraction: f64,
    relaxed: [f64; DOF],
}

impl DissipationBranch for Maxwell {
    fn accumulate(
        &mut self,
        h: f64,
        displacement: &[f64; DOF],
        stiffness: &[[f64; DOF]; DOF],
        force: &mut [f64; DOF],
        system: &mut [[f64; DOF]; DOF],
    ) {
        let fraction = -(-h / self.relaxation_seconds).exp_m1();
        for i in 0..DOF {
            let k = stiffness[i][i].max(0.0) * self.stiffness_fraction;
            self.relaxed[i] += (displacement[i] - self.relaxed[i]) * fraction;
            force[i] -= k * (displacement[i] - self.relaxed[i]);
            system[i][i] += h * h * k;
        }
    }
}

#[derive(Clone, Debug)]
enum Residual {
    V1,
    NoHistory,
    Maxwell(Maxwell),
}

impl TryFrom<V2Config> for Residual {
    type Error = Error;

    fn try_from(config: V2Config) -> Result<Self, Error> {
        match config {
            V2Config::V1 => Ok(Self::V1),
            V2Config::NoHistory => Ok(Self::NoHistory),
            V2Config::Maxwell {
                relaxation_seconds,
                stiffness_fraction,
            } => {
                if !relaxation_seconds.is_finite() || relaxation_seconds <= 0.0 {
                    return Err(Error::OutOfRange {
                        name: "relaxation_seconds",
                        value: relaxation_seconds,
                    });
                }
                if !(0.0..=1.0).contains(&stiffness_fraction) {
                    return Err(Error::OutOfRange {
                        name: "stiffness_fraction",
                        value: stiffness_fraction,
                    });
                }
                Ok(Self::Maxwell(Maxwell {
                    relaxation_seconds,
                    stiffness_fraction,
                    relaxed: [0.0; DOF],
                }))
            }
        }
    }
}

/// Experimental five-coordinate model for an adult, with a 19-point V1 geometry and readout.
///
/// The non-V1 modes use bounded drive components in SI (100 m/s², 40 rad/s,
/// 1000 rad/s²) and time steps up to 0.1 s. These are engineering operating limits.
#[derive(Clone, Debug)]
pub struct BiomechanicsV2 {
    inner: SwayModel,
    residual: Residual,
}

impl BiomechanicsV2 {
    /// Standing model with the V1 dynamics and without the learned memory corrections.
    pub fn new(
        volume: Volume,
        condition: Condition,
        adult: bool,
        options: Options,
    ) -> Result<Self, Error> {
        Self::with_config(volume, condition, adult, options, V2Config::default())
    }

    /// Standing model with an explicit experimental configuration.
    pub fn with_config(
        volume: Volume,
        condition: Condition,
        adult: bool,
        options: Options,
        config: V2Config,
    ) -> Result<Self, Error> {
        let inner = SwayModel::new(volume, condition, adult, options)?;
        Ok(Self {
            inner,
            residual: config.try_into()?,
        })
    }

    fn validate_dt(dt: f64, frame: Option<usize>) -> Result<(), Error> {
        check_dt(dt, frame)?;
        if dt > MAX_DT {
            return Err(Error::InvalidStep {
                frame,
                reason: "experimental dt must be at most 0.1 s",
            });
        }
        Ok(())
    }

    fn advance(&mut self, dt: f64, d: [f64; 9], arm: f64) -> Points {
        match &mut self.residual {
            Residual::V1 => self.inner.advance(dt, d, arm),
            Residual::NoHistory => self.inner.advance_with::<false, _>(dt, d, arm, &mut ()),
            Residual::Maxwell(branch) => self.inner.advance_with::<false, _>(dt, d, arm, branch),
        }
    }

    fn advance_checked(
        &mut self,
        dt: f64,
        d: [f64; 9],
        arm: f64,
        frame: Option<usize>,
    ) -> Result<Points, Error> {
        let points = self.advance(dt, d, arm);
        let relaxed_is_finite = match &self.residual {
            Residual::Maxwell(branch) => branch.relaxed.iter().all(|x| x.is_finite()),
            _ => true,
        };
        if points.is_finite() && self.inner.motion_is_finite() && relaxed_is_finite {
            Ok(points)
        } else {
            Err(Error::InvalidStep {
                frame,
                reason: "experimental advance produced non-finite values",
            })
        }
    }

    /// Apply a step in the thorax frame. Returns displacements from standing, in metres.
    /// In experimental modes a failed step leaves the previous state intact.
    pub fn step(&mut self, dt: f64, drive: &Drive, arm: f64) -> Result<Points, Error> {
        if matches!(self.residual, Residual::V1) {
            return self.inner.step(dt, drive, arm);
        }
        let d = flatten(drive);
        Self::validate_dt(dt, None)?;
        check_bounded_input(&d, arm, None)?;
        let mut next = self.clone();
        let points = next.advance_checked(dt, d, arm, None)?;
        *self = next;
        Ok(points)
    }

    /// Step each frame and continue the previous motion. Reports the first invalid frame
    /// and leaves state and output unchanged on an error.
    pub fn run(
        &mut self,
        dt: f64,
        drives: &[Drive],
        arms: &[f64],
        out: &mut [Points],
    ) -> Result<(), Error> {
        if matches!(self.residual, Residual::V1) {
            return self.inner.run(dt, drives, arms, out);
        }
        let mut next = self.clone();
        validate_run_with(
            dt,
            drives,
            arms,
            out.len(),
            Self::validate_dt,
            |d, arm, frame| {
                check_bounded_input(d, arm, frame)?;
                next.advance_checked(dt, *d, arm, frame).map(|_| ())
            },
        )?;
        // Replay from the original state so an error never writes to the output buffer.
        for ((drive, &arm), output) in drives.iter().zip(arms).zip(out) {
            *output = self.advance(dt, flatten(drive), arm);
        }
        Ok(())
    }

    /// Restore the standing state, including the branch strain.
    pub fn reset(&mut self) {
        self.inner.reset();
        if let Residual::Maxwell(branch) = &mut self.residual {
            branch.relaxed = [0.0; DOF];
        }
    }

    /// The standing shape, in metres.
    pub fn rest(&self) -> &Points {
        self.inner.rest()
    }

    /// Add the displacement to the standing shape.
    pub fn positions(&self, displacement: &Points) -> Points {
        self.inner.positions(displacement)
    }

    pub fn volume(&self) -> Volume {
        self.inner.volume()
    }

    pub fn condition(&self) -> Condition {
        self.inner.condition()
    }

    pub fn side(&self) -> Side {
        self.inner.side()
    }

    pub fn softness(&self) -> f64 {
        self.inner.softness()
    }

    pub fn damping(&self) -> f64 {
        self.inner.damping()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_strain_relaxes_and_the_added_tangent_is_nonnegative() {
        let mut branch = Maxwell {
            relaxation_seconds: 0.04,
            stiffness_fraction: 0.25,
            relaxed: [0.0; DOF],
        };
        let q = [0.1, -0.2, 0.3, -0.4, 0.5];
        let stiffness =
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 40.0 } else { 0.0 }));
        let h = branch.relaxation_seconds * std::f64::consts::LN_2 / 16.0;
        let mut force = [0.0; DOF];
        let mut system = [[0.0; DOF]; DOF];
        for _ in 0..16 {
            force = [0.0; DOF];
            system = [[0.0; DOF]; DOF];
            branch.accumulate(h, &q, &stiffness, &mut force, &mut system);
        }
        for i in 0..DOF {
            assert!((branch.relaxed[i] - q[i] / 2.0).abs() < 1e-12);
            assert!((force[i] + 5.0 * q[i]).abs() < 1e-12);
            assert!(system[i][i] > 0.0);
        }
    }
}
