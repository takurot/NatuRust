use naturust::{
    BodyProfile, Condition, Drive, Error, Options, Points, ProfileModel, Side, SwayModel, Volume,
};

const DT: f64 = 1.0 / 60.0;
const DRIVES: [Drive; 4] = [
    Drive::AT_REST,
    Drive {
        specific_force: [0.5, -8.0, 0.25],
        angular_velocity: [-0.2, 0.15, 0.1],
        angular_acceleration: [0.4, -0.3, 0.2],
    },
    Drive {
        specific_force: [-0.5, -10.0, 0.5],
        angular_velocity: [0.4, -0.2, 0.5],
        angular_acceleration: [0.6, 0.4, 0.3],
    },
    Drive::AT_REST,
];
const ARMS: [f64; 4] = [0.0, -0.4, 0.7, 0.0];

fn profile(volume: f64, condition: Condition, side: Side) -> BodyProfile {
    BodyProfile::new(
        volume,
        condition,
        Options {
            side,
            ..Options::default()
        },
    )
    .unwrap()
}

fn assert_midpoint(actual: &Points, a: &Points, b: &Points) {
    for ((x, y), z) in a.as_array().iter().zip(b.as_array()).zip(actual.as_array()) {
        for k in 0..3 {
            assert!((z[k] - (x[k] + y[k]) / 2.0).abs() < 1e-14);
        }
    }
}

#[test]
fn each_existing_volume_and_support_matches_v1_exactly() {
    for volume in Volume::ALL {
        for condition in Condition::ALL {
            for side in [Side::Left, Side::Right] {
                let options = Options {
                    side,
                    ..Options::default()
                };
                let mut old = SwayModel::new(volume, condition, true, options).unwrap();
                let mut new =
                    ProfileModel::new(profile(volume.ml(), condition, side), true).unwrap();
                assert_eq!(new.rest(), old.rest());
                for (drive, arm) in DRIVES.iter().zip(ARMS) {
                    assert_eq!(
                        new.step(DT, drive, arm).unwrap(),
                        old.step(DT, drive, arm).unwrap()
                    );
                }
                new.reset();
                old.reset();
                let mut expected = [Points::default(); 4];
                let mut actual = expected;
                old.run(DT, &DRIVES, &ARMS, &mut expected).unwrap();
                new.run(DT, &DRIVES, &ARMS, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn between_nodes_blends_rest_and_each_frames_output() {
    let mut model = ProfileModel::new(
        profile((400.0 + 534.21) / 2.0, Condition::Bra, Side::Right),
        true,
    )
    .unwrap();
    let opts = Options {
        side: Side::Right,
        ..Options::default()
    };
    let mut a = SwayModel::new(Volume::Ml400, Condition::Bra, true, opts).unwrap();
    let mut b = SwayModel::new(Volume::Ml534_21, Condition::Bra, true, opts).unwrap();
    assert_midpoint(model.rest(), a.rest(), b.rest());

    let mut got = [Points::default(); 4];
    let mut lo = got;
    let mut hi = got;
    model.run(DT, &DRIVES, &ARMS, &mut got).unwrap();
    a.run(DT, &DRIVES, &ARMS, &mut lo).unwrap();
    b.run(DT, &DRIVES, &ARMS, &mut hi).unwrap();
    for i in 0..got.len() {
        assert_midpoint(&got[i], &lo[i], &hi[i]);
    }
    assert_midpoint(
        &model.step(DT, &DRIVES[1], 0.8).unwrap(),
        &a.step(DT, &DRIVES[1], 0.8).unwrap(),
        &b.step(DT, &DRIVES[1], 0.8).unwrap(),
    );
}

#[test]
fn invalid_profile_and_unconfirmed_adult_are_rejected() {
    for volume in [99.0, 985.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(matches!(
            BodyProfile::new(volume, Condition::None, Options::default()),
            Err(Error::OutOfRange {
                name: "volume_ml",
                ..
            })
        ));
    }
    assert!(matches!(
        BodyProfile::new(
            500.0,
            Condition::None,
            Options {
                softness: f64::NAN,
                ..Options::default()
            }
        ),
        Err(Error::OutOfRange {
            name: "softness",
            ..
        })
    ));
    assert!(matches!(
        ProfileModel::new(profile(500.0, Condition::None, Side::Left), false),
        Err(Error::NotAdult)
    ));
}

#[test]
fn rejected_input_changes_neither_endpoint_nor_output() {
    let mut model = ProfileModel::new(profile(500.0, Condition::None, Side::Left), true).unwrap();
    model.step(DT, &DRIVES[1], 0.25).unwrap();
    let mut expected = model.clone();
    let mut out = [Points::from([[42.0; 3]; 19]); 4];
    let original = out;
    let mut invalid = ARMS;
    invalid[2] = 2.0;
    assert!(matches!(
        model.run(DT, &DRIVES, &invalid, &mut out),
        Err(Error::ArmOutOfRange { frame: Some(2), .. })
    ));
    assert_eq!(out, original);
    assert!(matches!(
        model.step(f64::NAN, &Drive::AT_REST, 0.0),
        Err(Error::InvalidStep { frame: None, .. })
    ));
    for (drive, arm) in DRIVES.iter().zip(ARMS) {
        assert_eq!(
            model.step(DT, drive, arm).unwrap(),
            expected.step(DT, drive, arm).unwrap()
        );
    }
}

#[test]
fn overflow_drive_is_rejected_before_advancing_a_profile() {
    let mut model = ProfileModel::new(profile(475.0, Condition::Bra, Side::Left), true).unwrap();
    model.step(DT, &Drive::AT_REST, 0.0).unwrap();
    let mut control = model.clone();
    let extreme = Drive {
        angular_velocity: [1e200, 0.0, 0.0],
        ..Drive::AT_REST
    };
    assert!(matches!(
        model.step(DT, &extreme, 0.0),
        Err(Error::InvalidStep { frame: None, .. })
    ));

    let original = [Points::from([[42.0; 3]; 19]); 2];
    let mut out = original;
    assert!(matches!(
        model.run(DT, &[DRIVES[1], extreme], &[0.5, 0.0], &mut out),
        Err(Error::InvalidStep { frame: Some(1), .. })
    ));
    assert_eq!(out, original);

    for (drive, arm) in DRIVES.iter().zip(ARMS) {
        assert_eq!(
            model.step(DT, drive, arm).unwrap(),
            control.step(DT, drive, arm).unwrap()
        );
    }
}

#[test]
fn drive_limits_cover_each_channel_and_match_v1_at_the_boundary() {
    let mut model = ProfileModel::new(profile(400.0, Condition::Bra, Side::Right), true).unwrap();
    let mut control = SwayModel::new(
        Volume::Ml400,
        Condition::Bra,
        true,
        model.profile().options(),
    )
    .unwrap();
    let boundary = Drive {
        specific_force: [100.0, -100.0, 100.0],
        angular_velocity: [-40.0, 40.0, -40.0],
        angular_acceleration: [1000.0, -1000.0, 1000.0],
    };
    for invalid in [
        Drive {
            specific_force: [-100.1, 0.0, 0.0],
            ..Drive::AT_REST
        },
        Drive {
            angular_velocity: [0.0, 40.1, 0.0],
            ..Drive::AT_REST
        },
        Drive {
            angular_acceleration: [0.0, 0.0, -1000.1],
            ..Drive::AT_REST
        },
    ] {
        assert!(matches!(
            model.step(DT, &invalid, 0.0),
            Err(Error::InvalidStep { .. })
        ));
    }
    for drive in [Drive::AT_REST, boundary, Drive::AT_REST] {
        assert_eq!(
            model.step(DT, &drive, 0.0).unwrap(),
            control.step(DT, &drive, 0.0).unwrap()
        );
    }
}

#[test]
fn in_range_drive_that_overflows_the_dynamics_rolls_back_the_batch() {
    let profile = BodyProfile::new(
        475.0,
        Condition::None,
        Options {
            softness: 2.0,
            damping: 0.25,
            ..Options::default()
        },
    )
    .unwrap();
    let mut model = ProfileModel::new(profile, true).unwrap();
    model.step(DT, &Drive::AT_REST, 0.0).unwrap();
    let mut control = model.clone();
    let sustained = Drive {
        specific_force: [100.0, -100.0, 100.0],
        angular_velocity: [40.0, -40.0, 40.0],
        angular_acceleration: [1000.0, -1000.0, 1000.0],
    };
    let sentinel = Points::from([[42.0; 3]; 19]);
    let mut out = vec![sentinel; 300];
    let result = model.run(0.1, &[sustained; 300], &[0.0; 300], &mut out);
    assert!(
        matches!(
            result,
            Err(Error::InvalidStep {
                frame: Some(1..),
                reason: "profile advance produced non-finite values"
            })
        ),
        "{result:?}"
    );
    assert!(out.iter().all(|&points| points == sentinel));
    for (drive, arm) in DRIVES.iter().zip(ARMS) {
        assert_eq!(
            model.step(DT, drive, arm).unwrap(),
            control.step(DT, drive, arm).unwrap()
        );
    }
}

#[test]
fn at_rest_and_reset_are_stable() {
    let mut model =
        ProfileModel::new(profile(820.5, Condition::Sports, Side::Right), true).unwrap();
    let standing = [Drive::AT_REST; 240];
    let mut displacements = [Points::default(); 240];
    let mut cycle = [Points::default(); 4];
    model.run(DT, &DRIVES, &ARMS, &mut cycle).unwrap();
    model.reset();
    model
        .run(DT, &standing, &[0.0; 240], &mut displacements)
        .unwrap();
    assert!(displacements
        .iter()
        .flat_map(|frame| frame.as_array().iter().flatten())
        .all(|&x| x.abs() < 1e-10));
    model.reset();
    let mut replay = [Points::default(); 4];
    model.run(DT, &DRIVES, &ARMS, &mut replay).unwrap();
    assert_eq!(cycle, replay);
}

#[test]
fn displacement_is_continuous_across_a_volume_node() {
    let mut samples = Vec::new();
    for volume in [400.0 - 1e-7, 400.0, 400.0 + 1e-7] {
        let mut model =
            ProfileModel::new(profile(volume, Condition::Bikini, Side::Left), true).unwrap();
        let mut points = [Points::default(); 4];
        model.run(DT, &DRIVES, &ARMS, &mut points).unwrap();
        samples.push(points[3]);
    }
    for index in [0, 2] {
        for (a, b) in samples[index]
            .as_array()
            .iter()
            .flatten()
            .zip(samples[1].as_array().iter().flatten())
        {
            assert!((a - b).abs() < 1e-10);
        }
    }
}
