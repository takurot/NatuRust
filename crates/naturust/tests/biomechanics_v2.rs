use naturust::{
    BiomechanicsV2, Condition, Drive, Error, Options, Points, Side, SwayModel, V2Config, Volume,
};

const DT: f64 = 1.0 / 60.0;
const MAXWELL: V2Config = V2Config::Maxwell {
    relaxation_seconds: 0.04,
    stiffness_fraction: 0.25,
};

fn drive(t: f64) -> Drive {
    Drive {
        specific_force: [
            3.0 * (t * 11.0).sin(),
            -9.80665 + 8.0 * (t * 17.0).cos(),
            2.0,
        ],
        angular_velocity: [0.4, 0.6 * t.sin(), -0.2],
        angular_acceleration: [0.0, 0.6 * t.cos(), 0.0],
    }
}

fn model(config: V2Config) -> BiomechanicsV2 {
    BiomechanicsV2::with_config(
        Volume::Ml400,
        Condition::Bra,
        true,
        Options::default(),
        config,
    )
    .unwrap()
}

fn peak(points: &Points) -> f64 {
    points
        .as_array()
        .iter()
        .flatten()
        .copied()
        .map(f64::abs)
        .fold(0.0, f64::max)
}

#[test]
fn reference_mode_is_exact_for_the_entire_legacy_grid() {
    for volume in Volume::ALL {
        for condition in Condition::ALL {
            for side in [Side::Left, Side::Right] {
                let options = Options {
                    side,
                    ..Options::default()
                };
                let mut legacy = SwayModel::new(volume, condition, true, options).unwrap();
                let mut comparison =
                    BiomechanicsV2::with_config(volume, condition, true, options, V2Config::V1)
                        .unwrap();
                assert_eq!(comparison.rest(), legacy.rest());
                for i in 0..48 {
                    let t = i as f64 * DT;
                    let d = drive(t);
                    let p = (4.0 * t).sin();
                    assert_eq!(
                        comparison.step(DT, &d, p),
                        legacy.step(DT, &d, p),
                        "{volume:?} {condition:?} {side:?} {i}",
                    );
                }
            }
        }
    }
}

#[test]
fn experimental_modes_are_distinct_and_reset_exactly() {
    let mut reference = model(V2Config::V1);
    let mut no_history = model(V2Config::NoHistory);
    let mut maxwell = model(MAXWELL);
    let mut without_learned = false;
    let mut added_relaxation = false;
    for i in 0..90 {
        let input = drive(i as f64 * DT);
        let ref_out = reference.step(DT, &input, 0.25).unwrap();
        let no_history_out = no_history.step(DT, &input, 0.25).unwrap();
        let maxwell_out = maxwell.step(DT, &input, 0.25).unwrap();
        without_learned |= ref_out != no_history_out;
        added_relaxation |= no_history_out != maxwell_out;
    }
    assert!(without_learned && added_relaxation);
    maxwell.reset();
    assert_eq!(
        maxwell.step(DT, &Drive::AT_REST, 0.0).unwrap(),
        Points::default()
    );
    assert_eq!(maxwell.step(DT, &drive(0.1), -0.4), {
        let mut fresh = model(MAXWELL);
        fresh.step(DT, &Drive::AT_REST, 0.0).unwrap();
        fresh.step(DT, &drive(0.1), -0.4)
    },);
}

#[test]
fn invalid_configuration_and_batches_do_not_advance_the_model() {
    for config in [
        V2Config::Maxwell {
            relaxation_seconds: 0.0,
            stiffness_fraction: 0.25,
        },
        V2Config::Maxwell {
            relaxation_seconds: f64::INFINITY,
            stiffness_fraction: 0.25,
        },
        V2Config::Maxwell {
            relaxation_seconds: 0.02,
            stiffness_fraction: -0.25,
        },
        V2Config::Maxwell {
            relaxation_seconds: 0.02,
            stiffness_fraction: f64::NAN,
        },
    ] {
        assert!(BiomechanicsV2::with_config(
            Volume::Ml400,
            Condition::Bra,
            true,
            Options::default(),
            config
        )
        .is_err());
    }
    assert!(matches!(
        BiomechanicsV2::new(Volume::Ml400, Condition::Bra, false, Options::default()),
        Err(Error::NotAdult),
    ));
    let mut a = model(MAXWELL);
    a.step(DT, &drive(0.0), 0.2).unwrap();
    let mut b = a.clone();
    let mut out = [a.step(DT, &drive(0.1), 0.2).unwrap(); 2];
    a = b.clone();
    let saved = out;
    let input = [
        drive(0.1),
        Drive {
            angular_velocity: [f64::MAX; 3],
            ..Drive::AT_REST
        },
    ];
    let error = a.run(DT, &input, &[0.2; 2], &mut out).unwrap_err();
    assert!(matches!(error, Error::InvalidStep { frame: Some(1), .. }));
    assert_eq!(out, saved);
    let error = a
        .run(DT, &[input[1], input[0]], &[0.2, f64::NAN], &mut out)
        .unwrap_err();
    assert!(matches!(error, Error::InvalidStep { frame: Some(0), .. }));
    assert_eq!(out, saved);
    assert!(a.step(1.1, &input[0], 0.2).is_err());
    assert_eq!(a.step(DT, &input[0], 0.2), b.step(DT, &input[0], 0.2));
}

#[test]
fn experimental_modes_stay_finite_after_three_minutes_and_settle() {
    for config in [V2Config::NoHistory, MAXWELL] {
        let mut m = model(config);
        for _ in 0..480 {
            assert_eq!(m.step(DT, &Drive::AT_REST, 0.0).unwrap(), Points::default());
        }
        let mut high = 0.0_f64;
        for i in 0..10_800 {
            let output = m
                .step(DT, &drive(i as f64 * DT), (i as f64 * DT).sin())
                .unwrap();
            assert!(output.as_array().iter().flatten().all(|x| x.is_finite()));
            high = high.max(peak(&output));
        }
        let mut output = Points::default();
        for _ in 0..600 {
            output = m.step(DT, &Drive::AT_REST, 0.0).unwrap();
        }
        assert!(high > 1e-3 && high < 1.0, "{config:?} {high}");
        assert!(peak(&output) < 1e-6, "{config:?} {:?}", output);
    }
}

#[test]
fn experimental_modes_reject_nonfinite_motion_without_committing() {
    const FRAMES: usize = 1500;
    let extreme = Drive {
        angular_velocity: [40.0; 3],
        angular_acceleration: [1000.0; 3],
        ..Drive::AT_REST
    };
    let drives = vec![extreme; FRAMES];
    let mut arms = vec![0.0; FRAMES];
    for config in [V2Config::NoHistory, MAXWELL] {
        let mut baseline = BiomechanicsV2::with_config(
            Volume::Ml400,
            Condition::None,
            true,
            Options {
                softness: 2.0,
                damping: 0.25,
                ..Options::default()
            },
            config,
        )
        .unwrap();
        baseline.step(DT, &Drive::AT_REST, 0.0).unwrap();
        let mut stepped = baseline.clone();
        let frame = (0..FRAMES)
            .find(|&i| {
                let mut previous = stepped.clone();
                match stepped.step(DT, &extreme, 0.0) {
                    Ok(output) => {
                        assert!(
                            output.as_array().iter().flatten().all(|x| x.is_finite()),
                            "{config:?} frame {i}"
                        );
                        false
                    }
                    Err(error) => {
                        assert!(matches!(error, Error::InvalidStep { frame: None, .. }));
                        let output = previous.step(0.0001, &Drive::AT_REST, 0.0).unwrap();
                        assert_eq!(stepped.step(0.0001, &Drive::AT_REST, 0.0).unwrap(), output);
                        true
                    }
                }
            })
            .expect(
                "sustained extreme rotation must be rejected before returning nonfinite output",
            );
        let mut batch = baseline.clone();
        let sentinel = *batch.rest();
        let mut out = vec![sentinel; FRAMES];
        arms[FRAMES - 1] = f64::NAN;
        assert!(frame < FRAMES - 1);
        assert!(matches!(
            batch.run(DT, &drives, &arms, &mut out),
            Err(Error::InvalidStep { frame: Some(i), .. }) if i == frame
        ));
        assert!(out.iter().all(|output| *output == sentinel));
        assert_eq!(
            batch.step(DT, &drive(DT), 0.2),
            baseline.step(DT, &drive(DT), 0.2)
        );
        arms[FRAMES - 1] = 0.0;
    }
}

#[test]
fn successful_experimental_batches_match_repeated_steps_and_continue() {
    let drives: [Drive; 60] = std::array::from_fn(|i| drive((i + 1) as f64 * DT));
    let arms: [f64; 60] = std::array::from_fn(|i| (4.0 * i as f64 * DT).sin());
    for config in [V2Config::NoHistory, MAXWELL] {
        let mut batched = model(config);
        batched.step(DT, &drive(0.0), 0.0).unwrap();
        let mut single = batched.clone();
        let mut out = [Points::default(); 60];
        batched.run(DT, &drives, &arms, &mut out).unwrap();
        for (i, (&drive, &arm)) in drives.iter().zip(&arms).enumerate() {
            assert_eq!(out[i], single.step(DT, &drive, arm).unwrap());
        }
        assert_eq!(
            batched.step(DT, &Drive::AT_REST, 0.0),
            single.step(DT, &Drive::AT_REST, 0.0),
        );
    }
}

#[test]
fn relaxation_refines_toward_a_small_step_trajectory() {
    let t = 0.8;
    let result = |n: usize| {
        let mut m = model(MAXWELL);
        let dt = t / n as f64;
        let mut out = Points::default();
        for i in 0..=n {
            let t = i as f64 * dt;
            out = m.step(dt, &drive(t), (4.0 * t).sin() * 0.25).unwrap();
        }
        out
    };
    let fine = result(1600);
    let error = |n| {
        let candidate = result(n);
        candidate
            .as_array()
            .iter()
            .flatten()
            .zip(fine.as_array().iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    assert!(error(800) < error(400));
}
