use crate::math::{cross, dot};

use super::{invalid, Rotation, Vec3};
use crate::Error;

#[derive(Clone, Copy, Debug)]
pub(super) struct Quaternion {
    w: f64,
    v: Vec3,
}

impl Quaternion {
    pub(super) fn from_matrix(r: Rotation) -> Result<Self, Error> {
        const TOLERANCE: f64 = 1e-6;
        if !r.iter().flatten().all(|x| x.is_finite()) {
            return Err(invalid("rotation must be finite"));
        }
        let rows_orthonormal = (0..3)
            .all(|i| (0..=i).all(|j| (dot(&r[i], &r[j]) - f64::from(i == j)).abs() <= TOLERANCE));
        let right_handed = (dot(&cross(&r[0], &r[1]), &r[2]) - 1.0).abs() <= TOLERANCE;
        if !(rows_orthonormal && right_handed) {
            return Err(invalid("rotation must be orthonormal and right handed"));
        }
        let trace = r[0][0] + r[1][1] + r[2][2];
        let q = if trace > 0.0 {
            let s = 2.0 * (1.0 + trace).sqrt();
            Self {
                w: 0.25 * s,
                v: [
                    (r[2][1] - r[1][2]) / s,
                    (r[0][2] - r[2][0]) / s,
                    (r[1][0] - r[0][1]) / s,
                ],
            }
        } else {
            let i = (0..3).max_by(|&i, &j| r[i][i].total_cmp(&r[j][j])).unwrap();
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let s = 2.0 * (1.0 + r[i][i] - r[j][j] - r[k][k]).sqrt();
            let v = std::array::from_fn(|axis| {
                if axis == i {
                    0.25 * s
                } else {
                    (r[axis][i] + r[i][axis]) / s
                }
            });
            Self {
                w: (r[k][j] - r[j][k]) / s,
                v,
            }
        };
        Ok(q.normalized())
    }

    fn normalized(self) -> Self {
        self.scaled(1.0 / (self.w * self.w + dot(&self.v, &self.v)).sqrt())
    }

    fn scaled(self, scale: f64) -> Self {
        Self {
            w: scale * self.w,
            v: self.v.map(|x| scale * x),
        }
    }

    fn conjugate(self) -> Self {
        Self {
            w: self.w,
            v: self.v.map(|x| -x),
        }
    }

    fn product(self, rhs: Self) -> Self {
        let v_cross = cross(&self.v, &rhs.v);
        Self {
            w: self.w * rhs.w - dot(&self.v, &rhs.v),
            v: std::array::from_fn(|i| self.w * rhs.v[i] + rhs.w * self.v[i] + v_cross[i]),
        }
    }

    /// The shortest relative rotation vector, expressed in the world frame.
    pub(super) fn relative_to(self, next: Self) -> Result<Vec3, Error> {
        let delta = next.product(self.conjugate());
        if delta.w.abs() < 5e-8 {
            return Err(invalid(
                "relative rotation is ambiguous within 1e-7 rad of 180 degrees",
            ));
        }
        let delta = if delta.w < 0.0 {
            delta.scaled(-1.0)
        } else {
            delta
        };
        let sin_half = dot(&delta.v, &delta.v).sqrt();
        let scale = if sin_half < 1e-12 {
            2.0
        } else {
            2.0 * sin_half.atan2(delta.w) / sin_half
        };
        Ok(delta.v.map(|x| scale * x))
    }

    pub(super) fn slerp(self, next: Self, fraction: f64) -> Self {
        let cosine = self.w * next.w + dot(&self.v, &next.v);
        let next = if cosine < 0.0 {
            next.scaled(-1.0)
        } else {
            next
        };
        let cosine = cosine.abs().min(1.0);
        let (a, b) = if cosine > 0.999_999 {
            (1.0 - fraction, fraction)
        } else {
            let angle = cosine.acos();
            (
                ((1.0 - fraction) * angle).sin() / angle.sin(),
                (fraction * angle).sin() / angle.sin(),
            )
        };
        Self {
            w: a * self.w + b * next.w,
            v: std::array::from_fn(|i| a * self.v[i] + b * next.v[i]),
        }
        .normalized()
    }

    pub(super) fn world_to_thorax(self, world: Vec3) -> Vec3 {
        let v = self.conjugate().v;
        let twice = cross(&v, &world).map(|x| 2.0 * x);
        let bend = cross(&v, &twice);
        std::array::from_fn(|i| world[i] + self.w * twice[i] + bend[i])
    }
}
