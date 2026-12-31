//! Experimental continuous-volume profiles using interpolation in the 19-point output space.
use crate::model::{check_dt, check_input, check_tuning, flatten, validate_run};
use crate::{Condition, Drive, Error, Options, Points, Side, SwayModel, Volume, VOLUMES_ML};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Bracket {
    Exact(Volume),
    Between {
        lower: Volume,
        upper: Volume,
        fraction: f64,
    },
}

/// Versioned configuration of one side of an adult character.
///
/// Shape and motion at non-tabulated volumes are interpolated within one support
/// condition. The profile version and model ID describe an engineering model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyProfile {
    volume_ml: f64,
    condition: Condition,
    options: Options,
    bracket: Bracket,
}

impl BodyProfile {
    pub const VERSION: u32 = 1;
    pub const MODEL_ID: &'static str = "v1-output-space";

    /// Accept an exact table volume or a finite volume strictly between table endpoints.
    pub fn new(volume_ml: f64, condition: Condition, options: Options) -> Result<Self, Error> {
        if !(VOLUMES_ML[0]..=crate::MAX_VOLUME_ML).contains(&volume_ml) {
            return Err(Error::OutOfRange {
                name: "volume_ml",
                value: volume_ml,
            });
        }
        check_tuning(options.softness, options.damping)?;
        let upper_index = VOLUMES_ML.partition_point(|&volume| volume < volume_ml);
        let upper = Volume::ALL[upper_index];
        let bracket = if upper.ml() == volume_ml {
            Bracket::Exact(upper)
        } else {
            let lower = Volume::ALL[upper_index - 1];
            Bracket::Between {
                lower,
                upper,
                fraction: (volume_ml - lower.ml()) / (upper.ml() - lower.ml()),
            }
        };
        Ok(Self {
            volume_ml,
            condition,
            options,
            bracket,
        })
    }

    pub fn volume_ml(self) -> f64 {
        self.volume_ml
    }

    pub fn condition(self) -> Condition {
        self.condition
    }

    pub fn side(self) -> Side {
        self.options.side
    }

    pub fn options(self) -> Options {
        self.options
    }

    /// The V1 endpoint volumes used for this profile. Both values agree at a table volume.
    pub fn volume_bounds_ml(self) -> (f64, f64) {
        match self.bracket {
            Bracket::Exact(volume) => (volume.ml(), volume.ml()),
            Bracket::Between { lower, upper, .. } => (lower.ml(), upper.ml()),
        }
    }
}

/// State of one side. Use two instances for independently configured left and right sides.
#[derive(Debug, Clone)]
pub struct ProfileModel {
    profile: BodyProfile,
    rest: Points,
    lower: SwayModel,
    upper: Option<(SwayModel, f64)>,
}

impl ProfileModel {
    /// Set both endpoint models to standing still. Use `adult = true` for adult bodies.
    pub fn new(profile: BodyProfile, adult: bool) -> Result<Self, Error> {
        let make = |volume| SwayModel::new(volume, profile.condition, adult, profile.options);
        let (lower, upper) = match profile.bracket {
            Bracket::Exact(volume) => (make(volume)?, None),
            Bracket::Between {
                lower,
                upper,
                fraction,
            } => (make(lower)?, Some((make(upper)?, fraction))),
        };
        let rest = match &upper {
            None => *lower.rest(),
            Some((model, fraction)) => blend(lower.rest(), model.rest(), *fraction),
        };
        Ok(Self {
            profile,
            rest,
            lower,
            upper,
        })
    }

    pub fn profile(&self) -> BodyProfile {
        self.profile
    }

    /// Standing shape in thorax coordinates, in metres.
    pub fn rest(&self) -> &Points {
        &self.rest
    }

    /// Add a displacement to the profile's standing shape.
    pub fn positions(&self, displacement: &Points) -> Points {
        let (r, d) = (self.rest.as_array(), displacement.as_array());
        Points::from(std::array::from_fn(|i| {
            std::array::from_fn(|k| r[i][k] + d[i][k])
        }))
    }

    pub fn reset(&mut self) {
        self.lower.reset();
        if let Some((model, _)) = &mut self.upper {
            model.reset();
        }
    }

    /// Advance both endpoints with the same chest drive and side-local arm input.
    pub fn step(&mut self, dt: f64, drive: &Drive, arm: f64) -> Result<Points, Error> {
        let d = flatten(drive);
        check_dt(dt, None)?;
        check_input(&d, arm, None)?;
        Ok(self.advance(dt, d, arm))
    }

    /// Advance all frames. A rejected input leaves the endpoint states and output buffer unchanged.
    pub fn run(
        &mut self,
        dt: f64,
        drives: &[Drive],
        arms: &[f64],
        out: &mut [Points],
    ) -> Result<(), Error> {
        validate_run(dt, drives, arms, out.len())?;
        for ((drive, &arm), points) in drives.iter().zip(arms).zip(out) {
            *points = self.advance(dt, flatten(drive), arm);
        }
        Ok(())
    }

    fn advance(&mut self, dt: f64, drive: [f64; 9], arm: f64) -> Points {
        let lower = self.lower.advance(dt, drive, arm);
        match &mut self.upper {
            None => lower,
            Some((upper, fraction)) => blend(&lower, &upper.advance(dt, drive, arm), *fraction),
        }
    }
}

fn blend(lower: &Points, upper: &Points, t: f64) -> Points {
    let (a, b) = (lower.as_array(), upper.as_array());
    Points::from(std::array::from_fn(|i| {
        std::array::from_fn(|k| a[i][k] + (b[i][k] - a[i][k]) * t)
    }))
}
