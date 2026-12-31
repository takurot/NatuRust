//! Five coupled oscillators with twelve one-sided straps, stepped semi-implicitly.
//! The operation order follows `_Dynamics` in src/natupy/model.py (docs/SPEC.md 4.1, 4.3).

use crate::coefficients;
use crate::math::{cross, dot, hinge, hinge_slope};
use crate::GRAVITY;

pub(crate) const DOF: usize = 5;
const MAX_STEP: f64 = 0.002;

pub(crate) trait DissipationBranch {
    fn accumulate(
        &mut self,
        h: f64,
        displacement: &[f64; DOF],
        stiffness: &[[f64; DOF]; DOF],
        force: &mut [f64; DOF],
        system: &mut [[f64; DOF]; DOF],
    );
}

impl DissipationBranch for () {
    #[inline]
    fn accumulate(
        &mut self,
        _: f64,
        _: &[f64; DOF],
        _: &[[f64; DOF]; DOF],
        _: &mut [f64; DOF],
        _: &mut [[f64; DOF]; DOF],
    ) {
    }
}

#[derive(Clone)]
struct Strap {
    direction: [f64; DOF],
    slack: f64,
    damping: f64,
    preload: f64,
}

#[derive(Clone)]
pub(crate) struct Dynamics {
    c: &'static coefficients::Dynamics,
    stiffness: [[f64; DOF]; DOF],
    damping: [[f64; DOF]; DOF],
    straps: [Strap; 12],
    z: [f64; DOF],
    v: [f64; DOF],
}

/// Number of substeps for a step of `dt` seconds.
pub(crate) fn substeps(dt: f64) -> usize {
    (dt / MAX_STEP - 1e-9).ceil().max(1.0) as usize
}

impl Dynamics {
    /// Standing still, with the given softness and damping.
    pub(crate) fn new(c: &'static coefficients::Dynamics, softness: f64, damping: f64) -> Self {
        let (stiffness, damping, straps) = tuned(c, softness, damping);
        Dynamics {
            c,
            stiffness,
            damping,
            straps,
            z: [0.0; DOF],
            v: [0.0; DOF],
        }
    }

    /// Divide the stiffness of tissue and straps by `softness`, and scale all damping.
    pub(crate) fn tune(&mut self, softness: f64, damping: f64) {
        (self.stiffness, self.damping, self.straps) = tuned(self.c, softness, damping);
    }

    /// Advance by `dt`, with the drive and arm linear from `drive0`, `arm0` to `drive1`, `arm1`.
    pub(crate) fn step(
        &mut self,
        dt: f64,
        drive0: &[f64; 9],
        drive1: &[f64; 9],
        arm0: f64,
        arm1: f64,
    ) {
        self.step_with(dt, drive0, drive1, arm0, arm1, &mut ());
    }

    pub(crate) fn step_with(
        &mut self,
        dt: f64,
        drive0: &[f64; 9],
        drive1: &[f64; 9],
        arm0: f64,
        arm1: f64,
        branch: &mut impl DissipationBranch,
    ) {
        let n = substeps(dt);
        for i in 0..n {
            let q = (i as f64 + 0.5) / n as f64;
            let drive = std::array::from_fn(|k| drive0[k] + (drive1[k] - drive0[k]) * q);
            self.substep(dt / n as f64, &drive, arm0 + (arm1 - arm0) * q, branch);
        }
    }

    pub(crate) fn z(&self) -> &[f64; DOF] {
        &self.z
    }

    pub(crate) fn v(&self) -> &[f64; DOF] {
        &self.v
    }

    fn substep(&mut self, h: f64, drive: &[f64; 9], arm: f64, branch: &mut impl DissipationBranch) {
        let c = self.c;
        let (z, v) = (self.z, self.v);
        let f = [drive[0], drive[1], drive[2]];
        let w = [drive[3], drive[4], drive[5]];
        let a = [drive[6], drive[7], drive[8]];
        // Specific force at the moving centre of the tissue; zero when standing still.
        let r: [f64; 3] = std::array::from_fn(|i| {
            c.center[i] + (0..DOF).fold(0.0, |sum, k| sum + c.force[k][i] * z[k])
        });
        let rv: [f64; 3] =
            std::array::from_fn(|i| (0..DOF).fold(0.0, |sum, k| sum + c.force[k][i] * v[k]));
        let (euler, centrifugal, coriolis) =
            (cross(&a, &r), cross(&w, &cross(&w, &r)), cross(&w, &rv));
        let mut u: [f64; 3] =
            std::array::from_fn(|i| f[i] - euler[i] - centrifugal[i] - 2.0 * coriolis[i]);
        u[1] += GRAVITY;
        let ww = [
            w[0] * w[0],
            w[1] * w[1],
            w[2] * w[2],
            w[0] * w[1],
            w[1] * w[2],
            w[0] * w[2],
        ];
        let mut g: [f64; DOF] = std::array::from_fn(|k| {
            c.arm[k] * arm
                + dot(&c.spin_squared[k], &ww)
                + (0..3).fold(0.0, |sum, i| {
                    sum + (c.force[k][i] * u[i] + c.spin[k][i] * a[i])
                })
                - dot(&self.stiffness[k], &z)
        });
        let mut m: [[f64; DOF]; DOF] = std::array::from_fn(|k| {
            std::array::from_fn(|j| (if k == j { 1.0 } else { 0.0 }) + h * self.damping[k][j])
        });
        for strap in &self.straps {
            let stretch = dot(&strap.direction, &z) - strap.slack;
            let tension = hinge(stretch, c.corner) - strap.preload;
            let hd = h * strap.damping * hinge_slope(stretch, c.corner);
            let d = &strap.direction;
            for (k, row) in m.iter_mut().enumerate() {
                g[k] -= d[k] * tension;
                for (j, x) in row.iter_mut().enumerate() {
                    *x += hd * d[k] * d[j];
                }
            }
        }
        let size = dot(&z, &z).sqrt();
        if size > c.stop_radius {
            for k in 0..DOF {
                g[k] -= c.stop_stiffness * (size - c.stop_radius) / size * z[k];
            }
        }
        branch.accumulate(h, &z, &self.stiffness, &mut g, &mut m);
        self.v = solve(m, std::array::from_fn(|k| v[k] + h * g[k]));
        self.z = std::array::from_fn(|k| z[k] + h * self.v[k]);
    }
}

/// Stiffness, damping and straps for the given softness and damping.
fn tuned(
    c: &coefficients::Dynamics,
    softness: f64,
    damping: f64,
) -> ([[f64; DOF]; DOF], [[f64; DOF]; DOF], [Strap; 12]) {
    let k = 1.0 / softness.sqrt();
    let stiffness = c.stiffness.map(|row| row.map(|x| x / softness));
    let damping_matrix = c.damping.map(|row| row.map(|x| x * damping));
    let straps = c.straps.each_ref().map(|s| Strap {
        direction: s.direction.map(|x| x * k),
        slack: s.slack,
        damping: s.damping * damping,
        preload: hinge(-s.slack, c.corner),
    });
    (stiffness, damping_matrix, straps)
}

/// Gaussian elimination without pivoting (`m` is positive definite).
fn solve(mut m: [[f64; DOF]; DOF], mut y: [f64; DOF]) -> [f64; DOF] {
    for k in 0..DOF {
        for j in k + 1..DOF {
            let pivot = m[k];
            let q = m[j][k] / pivot[k];
            for i in k..DOF {
                m[j][i] -= q * pivot[i];
            }
            y[j] -= q * y[k];
        }
    }
    let mut x = [0.0; DOF];
    for k in (0..DOF).rev() {
        let sum = (k + 1..DOF).fold(0.0, |sum, j| sum + m[k][j] * x[j]);
        x[k] = (y[k] - sum) / m[k][k];
    }
    x
}

#[cfg(test)]
mod tests;
