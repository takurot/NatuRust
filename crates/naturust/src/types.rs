use std::fmt;
use std::ops::{Index, RangeInclusive};
use std::str::FromStr;

use crate::Error;

/// Standard gravity in m/s^2.
pub const GRAVITY: f64 = 9.80665;
/// Volumes of one breast in mL that have coefficients, in the order of [`Volume::ALL`].
pub const VOLUMES_ML: [f64; 9] = [
    100.0, 200.0, 300.0, 400.0, 534.21, 635.07, 743.54, 859.93, 984.55,
];
/// The largest volume of one breast; there are no coefficients above it.
pub const MAX_VOLUME_ML: f64 = VOLUMES_ML[8];
pub const SOFTNESS_RANGE: RangeInclusive<f64> = 1.0..=2.0;
pub const DAMPING_RANGE: RangeInclusive<f64> = 0.25..=1.0;

/// Volume of one breast. Only the volumes in [`VOLUMES_ML`] exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Volume {
    Ml100,
    Ml200,
    Ml300,
    Ml400,
    Ml534_21,
    Ml635_07,
    Ml743_54,
    Ml859_93,
    Ml984_55,
}

impl Volume {
    pub const ALL: [Volume; 9] = [
        Volume::Ml100,
        Volume::Ml200,
        Volume::Ml300,
        Volume::Ml400,
        Volume::Ml534_21,
        Volume::Ml635_07,
        Volume::Ml743_54,
        Volume::Ml859_93,
        Volume::Ml984_55,
    ];

    pub fn ml(self) -> f64 {
        VOLUMES_ML[self as usize]
    }
}

/// Accepts only an `f64` exactly equal to one of [`VOLUMES_ML`].
impl TryFrom<f64> for Volume {
    type Error = Error;

    fn try_from(ml: f64) -> Result<Self, Error> {
        Volume::ALL
            .into_iter()
            .find(|v| v.ml() == ml)
            .ok_or(Error::UnknownVolume(ml))
    }
}

/// What the breast wears.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Condition {
    None,
    Bra,
    Sports,
    Bikini,
}

impl Condition {
    pub const ALL: [Condition; 4] = [
        Condition::None,
        Condition::Bra,
        Condition::Sports,
        Condition::Bikini,
    ];

    /// The name the reference implementation uses.
    pub fn name(self) -> &'static str {
        match self {
            Condition::None => "none",
            Condition::Bra => "bra",
            Condition::Sports => "sports",
            Condition::Bikini => "bikini",
        }
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Accepts the English names and the Japanese aliases of the reference implementation.
impl FromStr for Condition {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "none" | "なし" => Ok(Condition::None),
            "bra" | "ブラ" => Ok(Condition::Bra),
            "sports" | "スポブラ" => Ok(Condition::Sports),
            "bikini" | "ビキニ" => Ok(Condition::Bikini),
            _ => Err(Error::UnknownCondition(s.to_string())),
        }
    }
}

/// Which breast. The model is built for the left one and mirrored for the right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Side {
    #[default]
    Left,
    Right,
}

/// The 19 surface points, in the reference implementation's `POINTS` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Point {
    T1,
    T2,
    U1,
    U2,
    U3,
    U4,
    U5,
    M1,
    M2,
    M3,
    M4,
    M5,
    N1,
    N2,
    N3,
    N4,
    N5,
    B2,
    B3,
}

impl Point {
    pub const ALL: [Point; 19] = [
        Point::T1,
        Point::T2,
        Point::U1,
        Point::U2,
        Point::U3,
        Point::U4,
        Point::U5,
        Point::M1,
        Point::M2,
        Point::M3,
        Point::M4,
        Point::M5,
        Point::N1,
        Point::N2,
        Point::N3,
        Point::N4,
        Point::N5,
        Point::B2,
        Point::B3,
    ];

    pub fn name(self) -> &'static str {
        const NAMES: [&str; 19] = [
            "T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5", "N1", "N2",
            "N3", "N4", "N5", "B2", "B3",
        ];
        NAMES[self as usize]
    }
}

/// Motion of the chest in its own frame: specific force (m/s^2), angular velocity (rad/s)
/// and angular acceleration (rad/s^2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drive {
    pub specific_force: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub angular_acceleration: [f64; 3],
}

impl Drive {
    /// Standing still.
    pub const AT_REST: Drive = Drive {
        specific_force: [0.0, -GRAVITY, 0.0],
        angular_velocity: [0.0; 3],
        angular_acceleration: [0.0; 3],
    };
}

/// One `[x, y, z]` value per [`Point`], indexed by `Point`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Points([[f64; 3]; 19]);

impl Points {
    pub(crate) fn is_finite(&self) -> bool {
        self.as_array().iter().flatten().all(|x| x.is_finite())
    }

    pub fn as_array(&self) -> &[[f64; 3]; 19] {
        &self.0
    }

    pub fn iter(&self) -> impl Iterator<Item = (Point, &[f64; 3])> {
        Point::ALL.into_iter().zip(&self.0)
    }
}

impl From<[[f64; 3]; 19]> for Points {
    fn from(values: [[f64; 3]; 19]) -> Self {
        Points(values)
    }
}

impl Index<Point> for Points {
    type Output = [f64; 3];

    fn index(&self, point: Point) -> &[f64; 3] {
        &self.0[point as usize]
    }
}

/// Options for a model. The default is the left side with softness and damping 1.0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    pub side: Side,
    pub softness: f64,
    pub damping: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            side: Side::Left,
            softness: 1.0,
            damping: 1.0,
        }
    }
}
