use std::sync::Arc;

use naturust::{
    AdvancedMeshOptions, MeshFrameViolation, MeshMapError, MeshTracker, MeshTrackingStatus, Points,
    VertexMapAdvanced,
};

type Fixture = (Arc<VertexMapAdvanced>, Vec<[f64; 3]>, [usize; 19]);

fn grid() -> Fixture {
    let rest: Vec<_> = (0..49)
        .map(|i| [0.02 * (i % 7) as f64, 0.02 * (i / 7) as f64, 0.0])
        .collect();
    let triangles: Vec<_> = (0..6)
        .flat_map(|y| {
            (0..6).flat_map(move |x| {
                let i = 7 * y + x;
                [[i, i + 1, i + 8], [i, i + 8, i + 7]]
            })
        })
        .collect();
    let fixed: Vec<_> = (0..rest.len()).map(|i| i < 7).collect();
    let landmarks = std::array::from_fn(|i| 8 + 7 * (i / 5) + i % 5);
    let map = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &fixed,
        landmarks,
        AdvancedMeshOptions {
            collision_plane: Some([0.0, 0.0, 1.0, 0.0]),
            ..Default::default()
        },
    )
    .unwrap();
    (Arc::new(map), rest, landmarks)
}

#[test]
fn exact_updates_match_the_stateless_map() {
    let (map, _, _) = grid();
    let motion = Points::from([[0.0, 0.0, 0.004]; 19]);
    let mut tracker = MeshTracker::new(Arc::clone(&map), None).unwrap();
    let output = tracker.step(&motion).unwrap();
    assert_eq!(output.status, MeshTrackingStatus::Exact);
    assert_eq!(output.frame, map.apply(&motion).unwrap());
    assert_eq!(output.rejection, None);
    assert!(!output.incompatible_pins);
}

#[test]
fn plane_conflict_does_not_stop_unrelated_tangential_motion() {
    let (map, rest, landmarks) = grid();
    let mut tracker = MeshTracker::new(Arc::clone(&map), None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0] = [0.0, 0.0, -0.002];
    motion[18] = [0.004, 0.0, 0.0];

    let output = tracker.step(&Points::from(motion)).unwrap();
    assert_eq!(output.status, MeshTrackingStatus::Partial);
    assert!(output.incompatible_pins);
    assert_eq!(output.rejection, Some(MeshFrameViolation::PlanePenetration));
    assert_eq!(output.pin_conflicts.plane_vertex, Some(landmarks[0]));
    assert!(output.frame.positions[landmarks[18]][0] > rest[landmarks[18]][0]);
    assert_eq!(output.frame.positions[..7], rest[..7]);
    assert_eq!(output.frame.diagnostics.penetrating_vertices, 0);
    assert_eq!(output.frame.diagnostics.inverted_triangles, 0);
    assert_eq!(output.frame.diagnostics.self_intersections, Some(0));
    assert!(output.frame.diagnostics.max_edge_strain <= 0.5);
}

#[test]
fn keeps_tangential_motion_when_the_largest_gap_cannot_shrink() {
    let (map, rest, landmarks) = grid();
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0] = [0.0, 0.0, -0.004];
    motion[18] = [0.004, 0.0, 0.0];

    let output = tracker.step(&Points::from(motion)).unwrap();
    assert_eq!(output.status, MeshTrackingStatus::Partial);
    assert!(output.frame.positions[landmarks[18]][0] > rest[landmarks[18]][0]);
    assert_eq!(output.frame.diagnostics.penetrating_vertices, 0);
}

#[test]
fn projects_independent_landmarks_onto_the_collision_plane() {
    let (_, rest, landmarks) = grid();
    let triangles: Vec<_> = (0..6)
        .flat_map(|y| {
            (0..6).flat_map(move |x| {
                let i = 7 * y + x;
                [[i, i + 1, i + 8], [i, i + 8, i + 7]]
            })
        })
        .collect();
    let fixed: Vec<_> = (0..rest.len()).map(|i| !landmarks.contains(&i)).collect();
    let map = Arc::new(
        VertexMapAdvanced::new(
            &rest,
            &triangles,
            &fixed,
            landmarks,
            AdvancedMeshOptions {
                collision_plane: Some([0.0, 0.0, 1.0, 0.0]),
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0][2] = -0.002;
    motion[1][2] = -0.002;
    motion[18][0] = 0.004;

    let output = tracker.step(&Points::from(motion)).unwrap();
    assert_eq!(output.status, MeshTrackingStatus::Partial);
    assert!(output.frame.positions[landmarks[18]][0] > rest[landmarks[18]][0]);
    assert_eq!(output.frame.diagnostics.penetrating_vertices, 0);
    for (i, &position) in output.frame.positions.iter().enumerate() {
        if fixed[i] {
            assert_eq!(position, rest[i]);
        }
    }
}

#[test]
fn capped_recovery_can_follow_a_rotation_that_a_chord_would_compress() {
    let mut rest = [[0.0; 3]; 19];
    for (i, point) in rest[1..].iter_mut().enumerate() {
        let angle = f64::from(i as u32) * std::f64::consts::TAU / 18.0;
        *point = [0.1 * angle.cos(), 0.1 * angle.sin(), 0.0];
    }
    let triangles = std::array::from_fn::<_, 18, _>(|i| [0, i + 1, (i + 1) % 18 + 1]);
    let map = Arc::new(
        VertexMapAdvanced::new(
            &rest,
            &triangles,
            &[false; 19],
            std::array::from_fn(|i| i),
            AdvancedMeshOptions {
                collision_plane: Some([0.0, 0.0, 1.0, 0.0]),
                max_edge_strain: 0.01,
            },
        )
        .unwrap(),
    );
    let cap = 0.001;
    let mut tracker = MeshTracker::new(Arc::clone(&map), Some(cap)).unwrap();
    assert_eq!(
        tracker
            .step(&Points::from([[0.0, 0.0, -0.02]; 19]))
            .unwrap()
            .status,
        MeshTrackingStatus::Held
    );
    let (sine, cosine) = 20.0_f64.to_radians().sin_cos();
    let target = Points::from(
        rest.map(|[x, y, _]| [cosine * x - sine * y - x, sine * x + cosine * y - y, 0.0]),
    );
    let exact = map.apply(&target).unwrap();
    let mut previous = rest.to_vec();
    for _ in 0..100 {
        let output = tracker.step(&target).unwrap();
        assert!(output.frame.diagnostics.max_edge_strain <= 0.01);
        assert_eq!(output.frame.diagnostics.self_intersections, Some(0));
        for (&a, &b) in output.frame.positions.iter().zip(&previous) {
            let squared: f64 = (0..3).map(|i| (a[i] - b[i]).powi(2)).sum();
            assert!(squared.sqrt() <= cap + 1e-12);
        }
        if output.status == MeshTrackingStatus::Exact {
            assert_eq!(output.frame, exact);
            return;
        }
        previous = output.frame.positions;
    }
    panic!("tracker did not reach the valid rigid rotation");
}

#[test]
fn direct_pin_compression_is_reported_without_moving_the_fixed_row() {
    let (map, rest, landmarks) = grid();
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0] = [0.016, 0.0, 0.0];
    let frame = tracker.step(&Points::from(motion)).unwrap();
    assert!(frame.incompatible_pins);
    let compression = frame.pin_conflicts.compression.unwrap();
    assert!(compression.vertices.contains(&landmarks[0]));
    assert!(compression.distance_m < compression.limit_m);
    assert_ne!(frame.status, MeshTrackingStatus::Exact);
    assert_eq!(frame.frame.positions[..7], rest[..7]);
}

#[test]
fn long_pin_separation_reports_the_graph_distance_bound() {
    let (map, _, landmarks) = grid();
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0] = [0.0, 0.0, 0.05];
    let result = tracker.step(&Points::from(motion)).unwrap();
    let stretch = result.pin_conflicts.stretch.unwrap();
    assert!(stretch.vertices.contains(&landmarks[0]));
    assert!(stretch.distance_m > stretch.limit_m);
    assert_ne!(result.status, MeshTrackingStatus::Exact);
}

#[test]
fn recovery_cap_defers_exact_tracking_and_reset_clears_the_history() {
    let (map, rest, _) = grid();
    let limit = 0.001;
    let mut tracker = MeshTracker::new(Arc::clone(&map), Some(limit)).unwrap();
    let mut conflict = [[0.0; 3]; 19];
    conflict[0][2] = -0.02;
    let held = tracker.step(&Points::from(conflict)).unwrap();
    assert_eq!(held.status, MeshTrackingStatus::Held);

    let motion = Points::from([[0.0, 0.0, 0.004]; 19]);
    let capped = tracker.step(&motion).unwrap();
    assert_eq!(capped.status, MeshTrackingStatus::Partial);
    assert_eq!(capped.rejection, None);
    assert!(capped.recovery_limited);
    assert!(capped.frame.positions.iter().zip(rest).all(|(a, b)| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            <= limit + 1e-12
    }));

    let mut frame = capped;
    for _ in 0..6 {
        frame = tracker.step(&motion).unwrap();
    }
    assert_eq!(frame.status, MeshTrackingStatus::Exact);
    assert_eq!(frame.frame, map.apply(&motion).unwrap());
    assert!(!frame.recovery_limited);

    tracker.reset();
    assert_eq!(
        tracker.step(&motion).unwrap().status,
        MeshTrackingStatus::Exact
    );
}

#[test]
fn invalid_requests_leave_the_last_valid_frame_unchanged() {
    let (map, _, _) = grid();
    assert!(MeshTracker::new(Arc::clone(&map), Some(0.0)).is_err());
    assert!(MeshTracker::new(Arc::clone(&map), Some(f64::NAN)).is_err());
    let mut tracker = MeshTracker::new(Arc::clone(&map), None).unwrap();
    let mut control = MeshTracker::new(map, None).unwrap();
    let still = Points::from([[0.0; 3]; 19]);
    tracker.step(&still).unwrap();
    control.step(&still).unwrap();
    assert!(matches!(
        tracker.step(&Points::from([[f64::NAN, 0.0, 0.0]; 19])),
        Err(MeshMapError::InvalidDisplacements)
    ));
    let mut conflict = [[0.0; 3]; 19];
    conflict[0] = [0.004, 0.0, -0.01];
    let conflict = Points::from(conflict);
    let actual = tracker.step(&conflict).unwrap();
    let expected = control.step(&conflict).unwrap();
    assert_eq!(actual.status, expected.status);
    assert_eq!(actual.frame, expected.frame);
}

fn sparse_grid() -> Fixture {
    let n = 13;
    let rest: Vec<_> = (0..n * n)
        .map(|i| [0.02 * (i % n) as f64, 0.02 * (i / n) as f64, 0.0])
        .collect();
    let triangles: Vec<_> = (0..n - 1)
        .flat_map(|y| {
            (0..n - 1).flat_map(move |x| {
                let i = n * y + x;
                [[i, i + 1, i + n + 1], [i, i + n + 1, i + n]]
            })
        })
        .collect();
    let fixed: Vec<_> = (0..rest.len()).map(|i| i < n).collect();
    let landmarks = std::array::from_fn(|i| (2 + 3 * (i / 5)) * n + 2 + 2 * (i % 5));
    let map = Arc::new(
        VertexMapAdvanced::new(
            &rest,
            &triangles,
            &fixed,
            landmarks,
            AdvancedMeshOptions {
                collision_plane: Some([0.0, 0.0, 1.0, 0.0]),
                ..Default::default()
            },
        )
        .unwrap(),
    );
    (map, rest, landmarks)
}

#[test]
fn repairs_a_feasible_rejection_without_moving_the_hard_pins() {
    let (map, rest, landmarks) = sparse_grid();
    let n = 13;
    let mut motion = [[0.0; 3]; 19];
    motion[0] = [0.016, 0.0, 0.0];
    let displacement = Points::from(motion);
    assert!(matches!(
        map.apply(&displacement),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::EdgeStrain,
            ..
        })
    ));
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let recovered = tracker.step(&displacement).unwrap();
    assert_eq!(recovered.status, MeshTrackingStatus::Exact);
    assert_eq!(recovered.rejection, Some(MeshFrameViolation::EdgeStrain));
    assert!(!recovered.incompatible_pins);
    assert!(!recovered.recovery_limited);
    assert_eq!(recovered.frame.positions[..n], rest[..n]);
    for (vertex, delta) in landmarks.into_iter().zip(motion) {
        assert_eq!(
            recovered.frame.positions[vertex],
            std::array::from_fn(|axis| rest[vertex][axis] + delta[axis]),
        );
    }
    assert!(recovered.frame.diagnostics.max_edge_strain <= 0.5);
    assert_eq!(recovered.frame.diagnostics.inverted_triangles, 0);
    assert_eq!(recovered.frame.diagnostics.penetrating_vertices, 0);
    assert_eq!(recovered.frame.diagnostics.self_intersections, Some(0));
}

#[test]
fn reports_finite_pin_distance_when_naive_squaring_overflows() {
    let (map, _, landmarks) = grid();
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0][2] = -1e200;
    let frame = tracker.step(&Points::from(motion)).unwrap();
    let stretch = frame.pin_conflicts.stretch.unwrap();
    assert!(stretch.distance_m.is_finite());
    assert!((stretch.distance_m / 1e200 - 1.0).abs() < 1e-12);
    assert_eq!(frame.pin_conflicts.plane_vertex, Some(landmarks[0]));
    assert_eq!(frame.status, MeshTrackingStatus::Held);
}

#[test]
fn a_free_vertex_recovery_with_matching_landmarks_stays_capped_and_exact() {
    let max_move = |a: &[[f64; 3]], b: &[[f64; 3]]| {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt())
            .fold(0.0, f64::max)
    };
    let (map, rest, landmarks) = sparse_grid();
    let cap = 0.0001;
    let mut tracker = MeshTracker::new(Arc::clone(&map), Some(cap)).unwrap();
    assert_eq!(
        tracker
            .step(&Points::from([[0.0, 0.0, -0.02]; 19]))
            .unwrap()
            .status,
        MeshTrackingStatus::Held
    );
    let mut motion = [[0.0; 3]; 19];
    motion[0][0] = 0.016;
    let target = Points::from(motion);
    for _ in 0..150 {
        let previous = tracker.step(&target).unwrap();
        let pins = Points::from(landmarks.map(|id| {
            std::array::from_fn(|axis| previous.frame.positions[id][axis] - rest[id][axis])
        }));
        let Ok(full) = map.apply(&pins) else {
            continue;
        };
        if max_move(&full.positions, &previous.frame.positions) <= 3.0 * cap {
            continue;
        }

        let step = tracker.step(&pins).unwrap();
        assert_eq!(step.status, MeshTrackingStatus::Exact);
        assert!(step.recovery_limited);
        assert!(max_move(&step.frame.positions, &previous.frame.positions) <= cap + 1e-12);
        let next = tracker.step(&pins).unwrap();
        assert_eq!(next.status, MeshTrackingStatus::Exact);
        assert!(next.recovery_limited);
        assert!(max_move(&next.frame.positions, &step.frame.positions) <= cap + 1e-12);
        return;
    }

    panic!("fixture never reached a capped free-vertex transition");
}

#[test]
fn small_tangential_updates_can_make_enough_aggregate_progress() {
    let (map, rest, landmarks) = grid();
    let mut tracker = MeshTracker::new(map, None).unwrap();
    let mut motion = [[0.0; 3]; 19];
    motion[0][2] = -0.0015;
    motion[9][0] = 0.0015;
    motion[18][0] = 0.0015;
    let tracked = tracker.step(&Points::from(motion)).unwrap();
    assert_eq!(tracked.status, MeshTrackingStatus::Partial);
    assert!(tracked.frame.positions[landmarks[9]][0] > rest[landmarks[9]][0]);
    assert!(tracked.frame.positions[landmarks[18]][0] > rest[landmarks[18]][0]);
}

#[test]
fn a_rounded_recovery_step_that_reaches_the_target_clears_the_cap() {
    let mut rest = [[0.0, 0.0, 0.1]; 19];
    for (i, point) in rest[1..].iter_mut().enumerate() {
        let angle = f64::from(i as u32) * std::f64::consts::TAU / 18.0;
        *point = [0.1 * angle.cos(), 0.1 * angle.sin(), 0.1];
    }
    let triangles = std::array::from_fn::<_, 18, _>(|i| [0, i + 1, (i + 1) % 18 + 1]);
    let map = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &[false; 19],
        std::array::from_fn(|i| i),
        AdvancedMeshOptions {
            collision_plane: Some([0.0, 0.0, 1.0, 0.1]),
            ..AdvancedMeshOptions::default()
        },
    )
    .unwrap();
    let mut tracker = MeshTracker::new(Arc::new(map), Some(0.001)).unwrap();
    let held = tracker
        .step(&Points::from([[0.0, 0.0, -0.01]; 19]))
        .unwrap();
    assert_eq!(held.status, MeshTrackingStatus::Held);
    let reached = tracker
        .step(&Points::from([[0.0, 0.0, 0.001]; 19]))
        .unwrap();
    assert_eq!(reached.status, MeshTrackingStatus::Exact);
    assert!(!reached.recovery_limited);
    let ordinary = tracker
        .step(&Points::from([[0.0, 0.0, 0.003]; 19]))
        .unwrap();
    assert_eq!(ordinary.status, MeshTrackingStatus::Exact);
    assert!(!ordinary.recovery_limited);
}
