//! The timed targets of docs/SPEC.md 8.3, read by `tools/bench_ratio.py`:
//! `step` (P1), `vertex_map_apply` (P5) and `crowd_1000` (P6). R1 also records `run`.

#[path = "../../naturust/examples/support/crowd.rs"]
mod crowd;

use std::f64::consts::PI;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use naturust::{
    Condition, Drive, Options, Point, Points, SwayModel, VertexMap, VertexMapOptions, Volume,
    GRAVITY,
};

const STEP_DT: f64 = 1.0 / 60.0;
const INPUTS: usize = 160;
const VERTICES: usize = 10_000;
const SPREAD_M: f64 = 0.012;
const PEOPLE: usize = 1000;

/// `synthetic()` from tests/motion.py.
fn synthetic(t: f64) -> (Drive, f64) {
    let s = |hz: f64, phase: f64| (2.0 * PI * hz * t + phase).sin();
    let r = if t / 0.3 < 1.0 { t / 0.3 } else { 1.0 };
    let ramp = r * r;
    let d = [
        3.0 * s(1.4, 0.0),
        9.0 * s(2.8, 0.4),
        4.0 * s(2.8, 1.1),
        0.8 * s(2.8, 0.0),
        2.2 * s(1.4, 0.7),
        0.7 * s(1.4, 2.0),
        14.0 * s(2.8, 1.6),
        19.0 * s(1.4, 2.2),
        6.0 * s(1.4, 3.5),
    ];
    let mut d = d.map(|x| ramp * x);
    d[1] -= GRAVITY;
    let drive = Drive {
        specific_force: [d[0], d[1], d[2]],
        angular_velocity: [d[3], d[4], d[5]],
        angular_acceleration: [d[6], d[7], d[8]],
    };
    (drive, ramp * 0.9 * s(1.4, 0.2))
}

fn model() -> SwayModel {
    SwayModel::new(Volume::Ml400, Condition::None, true, Options::default()).expect("valid model")
}

fn inputs() -> [(Drive, f64); INPUTS] {
    std::array::from_fn(|i| synthetic(i as f64 / 120.0))
}

/// P1: 400 mL `none`, the 160 inputs `synthetic(i / 120)` over and over, `dt = 1/60`.
fn step(c: &mut Criterion) {
    let inputs = inputs();
    let mut model = model();
    let mut i = 0;
    c.bench_function("step", |b| {
        b.iter(|| {
            let (drive, arm) = &inputs[i];
            i = (i + 1) % INPUTS;
            model
                .step(STEP_DT, black_box(drive), *arm)
                .expect("valid input")
        })
    });
}

fn run(c: &mut Criterion) {
    let inputs = inputs();
    let drives = inputs.map(|(drive, _)| drive);
    let arms = inputs.map(|(_, arm)| arm);
    let mut model = model();
    let mut out = [Points::from([[0.0; 3]; 19]); INPUTS];
    c.bench_function("run", |b| {
        b.iter(|| {
            model
                .run(STEP_DT, black_box(&drives), black_box(&arms), &mut out)
                .expect("valid input");
            black_box(&out);
        })
    });
}

/// SplitMix64, so that the vertices are the same on every machine without a dependency.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal, by Box-Muller.
    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (2.0 * PI * self.uniform()).cos()
    }
}

/// P5: 10,000 vertices, each one of the 19 points moved by a normal offset of 12 mm, with a
/// rotation.
fn vertex_map_apply(c: &mut Criterion) {
    let model = model();
    let rest = model.rest();
    let tip = rest[Point::N3];
    let mut random = Random(15);
    let vertices: Vec<[f64; 3]> = (0..VERTICES)
        .map(|_| {
            let p = rest.as_array()[(random.next() % 19) as usize];
            p.map(|x| x + SPREAD_M * random.normal())
        })
        .collect();
    let map =
        VertexMap::new(&vertices, tip, rest, VertexMapOptions::default()).expect("valid vertices");
    let (sin, cos) = 0.3f64.sin_cos();
    let rotation = [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]];
    let displacement = Points::from(std::array::from_fn(|k| {
        let k = k as f64;
        [0.001 * k, -0.002 * k, 0.0005 * k]
    }));
    let mut out = vec![[0.0; 3]; VERTICES];
    c.bench_function("vertex_map_apply", |b| {
        b.iter(|| {
            map.apply(black_box(&displacement), Some(&rotation), &mut out)
                .expect("one output per vertex");
            black_box(&out);
        })
    });
}

/// P6: the crowd of `examples/crowd.rs`, 1,000 people on one thread, one frame.
fn crowd_1000(c: &mut Criterion) {
    let mut crowd = crowd::Crowd::new(PEOPLE);
    let mut out = vec![crowd::PersonFrame::default(); crowd.len()];
    crowd.step(1, &mut out);
    c.bench_function("crowd_1000", |b| {
        b.iter(|| {
            crowd.step(1, &mut out);
            black_box(&out);
        })
    });
}

criterion_group!(benches, step, run, vertex_map_apply, crowd_1000);
criterion_main!(benches);
