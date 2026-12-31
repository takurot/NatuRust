use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use naturust::{
    BiomechanicsV2, Condition, Drive, Error, Options, Points, SwayModel, V2Config, Volume, GRAVITY,
};

const DT: f64 = 1.0 / 60.0;
const REPEATS: usize = 5;
const FRAMES: usize = 8_192;

fn inputs() -> Vec<(Drive, f64)> {
    (0..FRAMES)
        .map(|i| {
            let t = i as f64 * DT;
            let phase = 1.4 * TAU * t;
            let [sine, cosine] = [phase.sin(), phase.cos()];
            (
                Drive {
                    specific_force: [3.0 * sine, -GRAVITY + 8.0 * (2.0 * phase).sin(), cosine],
                    angular_velocity: [0.0, 0.6 * cosine, 0.0],
                    angular_acceleration: [0.0, -0.6 * 1.4 * TAU * sine, 0.0],
                },
                0.5 * sine,
            )
        })
        .collect()
}

fn sample(
    input: &[(Drive, f64)],
    mut step: impl FnMut(&Drive, f64) -> Result<Points, Error>,
) -> Result<f64, Error> {
    for (drive, arm) in &input[..240] {
        black_box(step(black_box(drive), *arm)?);
    }
    let start = Instant::now();
    for (drive, arm) in input {
        black_box(step(black_box(drive), *arm)?);
    }
    let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
    let result = step(&input[0].0, input[0].1)?;
    assert!(result.as_array().iter().flatten().all(|x| x.is_finite()));
    Ok(elapsed_us / input.len() as f64)
}

fn main() -> Result<(), Error> {
    let input = inputs();
    let modes = [
        ("V1", V2Config::V1),
        ("no_history", V2Config::NoHistory),
        (
            "maxwell",
            V2Config::Maxwell {
                relaxation_seconds: 0.04,
                stiffness_fraction: 0.25,
            },
        ),
    ];
    let options = Options::default();
    for (volume, condition) in [
        (Volume::Ml400, Condition::Bra),
        (Volume::Ml743_54, Condition::None),
    ] {
        let mut samples = [[0.0; 3]; REPEATS];
        for (repeat, times) in samples.iter_mut().enumerate() {
            for offset in 0..modes.len() {
                let i = (repeat + offset) % modes.len();
                times[i] = if modes[i].1 == V2Config::V1 {
                    let mut model = SwayModel::new(volume, condition, true, options)?;
                    sample(&input, |d, p| model.step(DT, d, p))?
                } else {
                    let mut model =
                        BiomechanicsV2::with_config(volume, condition, true, options, modes[i].1)?;
                    sample(&input, |d, p| model.step(DT, d, p))?
                };
            }
        }
        for (i, (mode, _)) in modes.iter().enumerate() {
            let mut times = samples.map(|row| row[i]);
            times.sort_by(f64::total_cmp);
            println!(
                "{} mL {} {mode}: {:.3} µs per step ({:.3}–{:.3})",
                volume.ml(),
                condition.name(),
                times[REPEATS / 2],
                times[0],
                times[REPEATS - 1]
            );
        }
    }
    Ok(())
}
