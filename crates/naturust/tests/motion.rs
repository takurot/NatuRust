use naturust::{
    drive_from_timed_poses, CausalDriveFilter, Condition, Drive, MotionLimits, Options, Point,
    PoseSample, SwayModel, Volume, GRAVITY,
};
use std::f64::consts::{PI, TAU};

fn yaw(angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn pose(time_s: f64, position_m: [f64; 3], angle: f64) -> PoseSample {
    PoseSample {
        time_s,
        position_m,
        rotation: yaw(angle),
    }
}

fn close(got: f64, want: f64, tolerance: f64) {
    assert!(
        (got - want).abs() <= tolerance,
        "{got} != {want} (tolerance {tolerance})"
    );
}

#[test]
fn irregular_quadratic_poses_produce_analytic_acceleration_in_the_thorax_frame() {
    let poses = [0.0_f64, 0.018, 0.029, 0.053, 0.08]
        .map(|t| pose(3.0 + t, [t * t, 1.0 + 2.0 * t * t, 0.0], PI / 2.0));
    let drives = drive_from_timed_poses(&poses, 50.0, None, None, MotionLimits::default()).unwrap();
    assert_eq!(drives.len(), 5);
    for (i, frame) in drives.iter().enumerate() {
        assert_eq!(frame.time_s, 3.0 + i as f64 / 50.0);
        let [x, y, z] = frame.drive.specific_force;
        close(x, 0.0, 1e-10);
        close(y, -GRAVITY - 4.0, 1e-10);
        close(z, -2.0, 1e-10);
        assert_eq!(frame.drive.angular_acceleration, [0.0; 3]);
    }
}

#[test]
fn repeated_static_poses_neither_move_the_model_nor_produce_a_nonzero_derivative() {
    let poses = [0.0, 0.017, 0.035, 0.057, 0.08].map(|t| pose(t, [0.13, 1.16, -0.1], 0.0));
    let drives =
        drive_from_timed_poses(&poses, 50.0, None, Some(6.0), MotionLimits::default()).unwrap();
    let mut model =
        SwayModel::new(Volume::Ml400, Condition::None, true, Options::default()).unwrap();
    for sample in drives {
        assert_eq!(sample.drive, Drive::AT_REST);
        let output = model.step(1.0 / 50.0, &sample.drive, 0.0).unwrap();
        assert_eq!(output[Point::N3], [0.0; 3]);
    }
}

#[test]
fn constant_rotation_stays_continuous_across_quaternion_sign_changes() {
    let poses: Vec<_> = (0..48)
        .map(|i| {
            let t = i as f64 / 48.0;
            pose(t, [0.0; 3], TAU * t)
        })
        .collect();
    let drives =
        drive_from_timed_poses(&poses, 60.0, Some(1.0), Some(10.0), MotionLimits::default())
            .unwrap();
    assert_eq!(drives.len(), 60);
    for sample in drives {
        close(sample.drive.angular_velocity[1], TAU, 1e-11);
        close(sample.drive.angular_acceleration[1], 0.0, 1e-10);
        close(sample.drive.specific_force[1], -GRAVITY, 1e-11);
    }
}

#[test]
fn half_turns_are_rejected_and_nearby_shortest_arcs_remain_finite() {
    let limits = MotionLimits {
        max_angular_speed_rad_s: 90.0,
        ..MotionLimits::default()
    };
    let samples = [0.0, 0.05, 0.10].map(|t| pose(t, [0.0; 3], 20.0 * (PI - 1e-4) * t));
    let drives = drive_from_timed_poses(&samples, 20.0, None, None, limits).unwrap();
    close(
        drives[1].drive.angular_velocity[1],
        20.0 * (PI - 1e-4),
        1e-10,
    );
    let exact = [0.0, 0.05, 0.10].map(|t| pose(t, [0.0; 3], 20.0 * PI * t));
    assert!(drive_from_timed_poses(&exact, 20.0, None, None, limits).is_err());
}

#[test]
fn invalid_data_and_discontinuous_seams_are_rejected() {
    let valid = [0.0, 0.025, 0.05].map(|t| pose(t, [0.0; 3], 0.0));
    let limits = MotionLimits::default();
    let eval = |poses: &[PoseSample]| drive_from_timed_poses(poses, 50.0, None, None, limits);
    assert!(eval(&valid[..2]).is_err());
    for time_s in [0.025, 0.01, 0.2, f64::NAN] {
        let mut bad = valid;
        bad[2].time_s = time_s;
        assert!(eval(&bad).is_err());
    }
    for position_m in [[f64::NAN; 3], [f64::INFINITY; 3], [10.0; 3]] {
        let mut bad = valid;
        bad[2].position_m = position_m;
        assert!(eval(&bad).is_err());
    }
    let mut bad = valid;
    bad[2].rotation[0][0] = -1.0;
    assert!(eval(&bad).is_err());
    for fps in [0.0, 1.0, 2e6, f64::NAN] {
        assert!(drive_from_timed_poses(&valid, fps, None, None, limits).is_err());
    }
    for period in [0.05, 0.071, 0.3, f64::NAN] {
        assert!(drive_from_timed_poses(&valid, 50.0, Some(period), None, limits).is_err());
    }
    let mut drift = valid;
    drift[1].position_m[0] = 0.3;
    drift[2].position_m[0] = 0.6;
    assert!(eval(&drift).is_ok());
    assert!(drive_from_timed_poses(&drift, 50.0, Some(0.06), None, limits).is_err());
}

#[test]
fn causal_filter_warms_up_uses_only_received_frames_and_leaves_state_on_error() {
    let limits = MotionLimits::default();
    let mut filter = CausalDriveFilter::new(None, limits).unwrap();
    let samples = [0.0, 0.01, 0.025, 0.045, 0.06].map(|t| pose(t, [t * t, 0.0, 0.0], 2.0 * t));
    assert!(filter.push(samples[0]).unwrap().is_none());
    assert!(filter.push(samples[1]).unwrap().is_none());
    let first = filter.push(samples[2]).unwrap().unwrap();
    assert_eq!(first.time_s, samples[2].time_s);
    close(
        first.drive.specific_force[0],
        -2.0 * (0.05_f64).cos(),
        1e-11,
    );
    close(first.drive.angular_velocity[1], 2.0, 1e-11);
    let mut expected = filter.clone();
    assert!(filter.push(pose(0.4, [0.0; 3], 0.0)).is_err());
    assert_eq!(filter.push(samples[3]), expected.push(samples[3]));
    assert_eq!(filter.push(samples[4]), expected.push(samples[4]));
    filter.reset();
    assert!(filter.push(pose(6.0, [0.0; 3], 0.0)).unwrap().is_none());
}

#[test]
fn offline_filter_reduces_high_frequency_noise_and_keeps_periodic_low_frequency_motion() {
    let samples = |noise| {
        (0..240)
            .map(|i| {
                let t = i as f64 / 240.0;
                pose(
                    t,
                    [
                        0.01 * (TAU * 2.0 * t).sin() + noise * (TAU * 70.0 * t).sin(),
                        0.0,
                        0.0,
                    ],
                    0.0,
                )
            })
            .collect::<Vec<_>>()
    };
    let limits = MotionLimits::default();
    let generate = |noise, cutoff| {
        drive_from_timed_poses(&samples(noise), 60.0, Some(1.0), cutoff, limits).unwrap()
    };
    let clean = generate(0.0, None);
    let unfiltered = generate(0.0005, None);
    let filtered = generate(0.0005, Some(8.0));
    let rms = |other: &[naturust::TimedDrive]| {
        (clean
            .iter()
            .zip(other)
            .map(|(a, b)| (a.drive.specific_force[0] - b.drive.specific_force[0]).powi(2))
            .sum::<f64>()
            / clean.len() as f64)
            .sqrt()
    };
    assert!(rms(&filtered) < 0.10 * rms(&unfiltered));
    let correlation: f64 = filtered
        .iter()
        .zip(&clean)
        .map(|(a, b)| a.drive.specific_force[0] * b.drive.specific_force[0])
        .sum();
    let energy: f64 = clean
        .iter()
        .map(|a| a.drive.specific_force[0].powi(2))
        .sum();
    assert!((0.9..=1.01).contains(&(correlation / energy)));
}

#[test]
fn nominal_intervals_at_the_gap_limit_survive_timestamp_rounding() {
    let poses = [
        1_000_000_000.0,
        1_000_000_000.1,
        1_000_000_000.2,
        1_000_000_000.3,
    ]
    .map(|t| pose(t, [0.0; 3], 0.0));
    let result = drive_from_timed_poses(&poses, 10.0, None, None, MotionLimits::default()).unwrap();
    assert_eq!(result.len(), poses.len());
    assert_eq!(result[3].time_s, poses[3].time_s);
    assert_eq!(result[3].drive, Drive::AT_REST);
}

#[test]
fn open_grid_snaps_aligned_endpoints_without_extrapolating() {
    let eval = |times: &[f64], fps| {
        let poses: Vec<_> = times.iter().map(|&t| pose(t, [0.0; 3], 0.0)).collect();
        drive_from_timed_poses(&poses, fps, None, None, MotionLimits::default()).unwrap()
    };
    for (time, fps, count) in [
        ([0.1, 0.2, 0.3], 10.0, 3),
        ([0.05, 0.10, 0.15], 100.0, 11),
        ([-0.19, -0.09, 0.01], 10.0, 3),
    ] {
        let frames = eval(&time, fps);
        assert_eq!(frames.len(), count);
        assert_eq!(frames.last().unwrap().time_s, time[2]);
    }
    let frames = eval(&[-0.345, -0.245, -0.145, -0.045, 0.055, 0.155, 0.205], 20.0);
    assert_eq!(frames.len(), 12);
    assert_eq!(frames.last().unwrap().time_s, 0.205);

    let frames = eval(&[0.05, 0.10, 0.15 - 1e-8], 100.0);
    assert_eq!(frames.len(), 10);
    assert!(frames.last().unwrap().time_s < 0.15 - 1e-8);
}

#[test]
fn nominal_megahertz_intervals_are_accepted_offline_and_causally() {
    let poses = std::array::from_fn::<_, 5, _>(|i| pose(i as f64 / 1e6, [0.0; 3], 0.0));
    let limits = MotionLimits::default();
    let frames = drive_from_timed_poses(&poses, 1e6, None, None, limits).unwrap();
    assert_eq!(frames.len(), poses.len());
    let mut causal = CausalDriveFilter::new(None, limits).unwrap();
    for sample in poses {
        causal.push(sample).unwrap();
    }
    assert!(causal.push(pose(4.999e-6, [0.0; 3], 0.0)).is_err());
    assert!(causal.push(poses[4]).is_err());
}

#[test]
fn timestamp_rounding_preserves_inclusive_translation_and_rotation_limits() {
    let limits = MotionLimits::default();
    for (dt, linear, angular) in [(0.1, 20.0, 0.0), (0.05, 0.0, 40.0)] {
        let times = [0.0, dt, dt * 2.0, dt * 3.0];
        let poses = std::array::from_fn::<_, 4, _>(|i| {
            pose(
                times[i],
                [i as f64 * dt * linear, 0.0, 0.0],
                i as f64 * dt * angular,
            )
        });
        assert!(drive_from_timed_poses(&poses, 1.0 / dt, None, None, limits).is_ok());
        let mut causal = CausalDriveFilter::new(None, limits).unwrap();
        for sample in poses {
            causal.push(sample).unwrap();
        }
        let mut bad = poses;
        bad[3].position_m[0] *= 1.001;
        bad[3].rotation = yaw(3.003 * dt * angular);
        assert!(drive_from_timed_poses(&bad, 1.0 / dt, None, None, limits).is_err());
    }
}

#[test]
fn same_clock_preserves_pose_derivatives_at_unix_scale_timestamps() {
    let fps = 500_000.0;
    let poses = std::array::from_fn::<_, 4, _>(|i| {
        pose(
            1_700_000_000.0 + i as f64 / fps,
            [if i == 3 { 1e-11 } else { 0.0 }, 0.0, 0.0],
            0.0,
        )
    });
    let frames = drive_from_timed_poses(&poses, fps, None, None, MotionLimits::default()).unwrap();
    assert_eq!(frames.len(), poses.len());
    assert_eq!(frames[1].time_s, poses[1].time_s);
    assert_eq!(frames[1].drive, Drive::AT_REST);
    assert!(frames[2].drive.specific_force[0] < -1.0);
}
