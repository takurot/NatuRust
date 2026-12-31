use naturust::{AdvancedMeshOptions, MeshFrameViolation, MeshMapError, Points, VertexMapAdvanced};

type Grid = (Vec<[f64; 3]>, Vec<[usize; 3]>, [usize; 19]);

fn grid() -> Grid {
    let vertices = (0..49)
        .map(|i| [0.02 * (i % 7) as f64, 0.02 * (i / 7) as f64, 0.0])
        .collect();
    let triangles = (0..6)
        .flat_map(|y| {
            (0..6).flat_map(move |x| {
                let i = 7 * y + x;
                [[i, i + 1, i + 8], [i, i + 8, i + 7]]
            })
        })
        .collect();
    let landmarks = std::array::from_fn(|i| 8 + 7 * (i / 5) + i % 5);
    (vertices, triangles, landmarks)
}

#[test]
fn keeps_ids_pins_and_exact_targets_on_an_open_surface() {
    let (rest, triangles, landmarks) = grid();
    let fixed: Vec<_> = (0..rest.len())
        .map(|i| !(7..42).contains(&i) || i % 7 == 0 || i % 7 == 6)
        .collect();
    let mesh = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &fixed,
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    let zero = Points::from([[0.0; 3]; 19]);
    let still = mesh.apply(&zero).unwrap();
    assert_eq!(still.positions, rest);
    assert_eq!(still.normals, vec![[0.0, 0.0, 1.0]; rest.len()]);
    assert_eq!(still.diagnostics.volume_error, None);

    let displacement = Points::from([[0.0, 0.0, 0.002]; 19]);
    let moved = mesh.apply(&displacement).unwrap();
    for (i, pinned) in fixed.into_iter().enumerate() {
        if pinned {
            assert_eq!(moved.positions[i], rest[i]);
        }
    }
    for i in landmarks {
        assert_eq!(moved.positions[i], [rest[i][0], rest[i][1], 0.002]);
    }
    assert_ne!(moved.normals, still.normals);
    assert!(moved
        .normals
        .iter()
        .all(|n| (n.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12));
    assert_eq!(moved, mesh.apply(&displacement).unwrap());
}

#[test]
fn influence_does_not_leak_to_a_nearby_disconnected_part() {
    let (mut rest, mut triangles, landmarks) = grid();
    let offset = rest.len();
    rest.extend([
        [0.031, 0.032, 0.0005],
        [0.031, 0.034, 0.0005],
        [0.033, 0.032, 0.0005],
    ]);
    triangles.push([offset, offset + 1, offset + 2]);
    let mesh = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &vec![false; rest.len()],
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    let moved = mesh.apply(&Points::from([[0.0, 0.0, -0.001]; 19])).unwrap();
    assert!(moved.positions[0][2] < 0.0);
    assert_eq!(moved.positions[offset..], rest[offset..]);
}

#[test]
fn rejects_self_intersection_and_returns_to_same_rest() {
    let (mut rest, mut triangles, landmarks) = grid();
    let offset = rest.len();
    rest.extend([
        [0.031, 0.032, 0.001],
        [0.031, 0.034, 0.001],
        [0.033, 0.032, 0.001],
    ]);
    triangles.push([offset, offset + 1, offset + 2]);
    let mesh = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &vec![false; rest.len()],
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        mesh.apply(&Points::from([[0.0, 0.0, 0.001]; 19])),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::SelfIntersection,
            ..
        })
    ));
    assert_eq!(
        mesh.apply(&Points::from([[0.0; 3]; 19])).unwrap().positions,
        rest
    );
}

#[test]
fn rejects_conflicting_and_invalid_inputs() {
    let (rest, triangles, landmarks) = grid();
    let mut fixed = vec![false; rest.len()];
    fixed[landmarks[0]] = true;
    let mesh = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &fixed,
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    let mut requested = [[0.0; 3]; 19];
    requested[0][2] = 0.002;
    assert!(matches!(
        mesh.apply(&Points::from(requested)),
        Err(MeshMapError::ConflictingLandmark { point: 0, .. })
    ));
    requested[0][2] = f64::NAN;
    assert!(matches!(
        mesh.apply(&Points::from(requested)),
        Err(MeshMapError::InvalidDisplacements)
    ));
    let mut repeated = landmarks;
    repeated[1] = repeated[0];
    assert!(matches!(
        VertexMapAdvanced::new(
            &rest,
            &triangles,
            &fixed,
            repeated,
            AdvancedMeshOptions::default()
        ),
        Err(MeshMapError::InvalidMesh { .. })
    ));
    let mut repeated_face = triangles.clone();
    repeated_face.push(triangles[0]);
    assert!(matches!(
        VertexMapAdvanced::new(
            &rest,
            &repeated_face,
            &fixed,
            landmarks,
            AdvancedMeshOptions::default()
        ),
        Err(MeshMapError::InvalidMesh { .. })
    ));
    let mut bad_winding = triangles.clone();
    bad_winding[0].swap(0, 1);
    assert!(matches!(
        VertexMapAdvanced::new(
            &rest,
            &bad_winding,
            &fixed,
            landmarks,
            AdvancedMeshOptions::default()
        ),
        Err(MeshMapError::InvalidMesh { .. })
    ));
}

#[test]
fn rejects_penetration_inversion_and_excessive_stretch() {
    let (rest, triangles, landmarks) = grid();
    let fixed = vec![false; rest.len()];
    let options = AdvancedMeshOptions {
        collision_plane: Some([0.0, 0.0, 1.0, 0.0]),
        ..AdvancedMeshOptions::default()
    };
    let mesh = VertexMapAdvanced::new(&rest, &triangles, &fixed, landmarks, options).unwrap();
    assert!(matches!(
        mesh.apply(&Points::from([[0.0, 0.0, -0.002]; 19])),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::PlanePenetration,
            ..
        })
    ));
    let mut displacement = [[0.0; 3]; 19];
    displacement[0][0] = 0.024;
    assert!(matches!(
        mesh.apply(&Points::from(displacement)),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::InvertedTriangle,
            ..
        })
    ));
    displacement[0] = [0.0, 0.0, 0.06];
    assert!(matches!(
        mesh.apply(&Points::from(displacement)),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::EdgeStrain,
            ..
        })
    ));
}

fn closed_cage() -> Grid {
    let (mut rest, mut triangles, landmarks) = grid();
    rest.extend(rest.clone().into_iter().map(|[x, y, _]| [x, y, -0.03]));
    triangles.extend(
        triangles
            .clone()
            .into_iter()
            .map(|[a, b, c]| [a + 49, c + 49, b + 49]),
    );
    let boundary = [
        0, 1, 2, 3, 4, 5, 6, 13, 20, 27, 34, 41, 48, 47, 46, 45, 44, 43, 42, 35, 28, 21, 14, 7,
    ];
    for (&a, &b) in boundary.iter().zip(boundary.iter().cycle().skip(1)) {
        triangles.extend([[b, a, a + 49], [b, a + 49, b + 49]]);
    }
    (rest, triangles, landmarks)
}

#[test]
fn projects_a_closed_cage_back_toward_its_rest_volume() {
    let (rest, triangles, landmarks) = closed_cage();
    let fixed: Vec<_> = (0..rest.len()).map(|i| i >= 49).collect();
    let options = AdvancedMeshOptions {
        collision_plane: Some([0.0, 0.0, 1.0, -0.03]),
        ..AdvancedMeshOptions::default()
    };
    let mesh = VertexMapAdvanced::new(&rest, &triangles, &fixed, landmarks, options).unwrap();
    let moved = mesh.apply(&Points::from([[0.0, 0.0, 0.007]; 19])).unwrap();
    let volume: f64 = triangles
        .iter()
        .map(|ids| {
            let [a, b, c] = ids.map(|i| moved.positions[i]);
            let projected_area =
                ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0;
            projected_area * (a[2] + b[2] + c[2]) / 3.0
        })
        .sum();
    let volume_error = (volume / (0.12 * 0.12 * 0.03) - 1.0).abs();
    assert!(volume_error < 0.05);
    assert!((moved.diagnostics.volume_error.unwrap() - volume_error).abs() < 1e-12);
    assert_eq!(moved.positions[49..], rest[49..]);
    for i in landmarks {
        assert_eq!(moved.positions[i][2], 0.007);
    }
    assert_eq!(moved.diagnostics.inverted_triangles, 0);
    assert!(moved.positions.iter().all(|p| p[2] >= -0.03));
    assert_eq!(moved.diagnostics.self_intersections, Some(0));
}

#[test]
fn rejects_excess_cage_volume_when_every_vertex_is_constrained() {
    let (rest, triangles, landmarks) = closed_cage();
    let fixed: Vec<_> = (0..rest.len()).map(|i| !landmarks.contains(&i)).collect();
    let mesh = VertexMapAdvanced::new(
        &rest,
        &triangles,
        &fixed,
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    let result = mesh.apply(&Points::from([[0.0, 0.0, 0.007]; 19]));
    assert!(matches!(result, Err(MeshMapError::RejectedFrame {
        violation: MeshFrameViolation::Volume,
        diagnostics,
    }) if diagnostics.volume_error.unwrap() > 0.05));
}

fn isolate_geometry(mut points: Vec<[f64; 3]>, mut faces: Vec<[usize; 3]>) -> Grid {
    let start = points.len();
    let (rest, triangles, landmarks) = grid();
    points.extend(rest.into_iter().map(|[x, y, z]| [x + 5.0, y, z]));
    faces.extend(triangles.into_iter().map(|face| face.map(|i| start + i)));
    (points, faces, landmarks.map(|i| start + i))
}

#[test]
fn accepts_a_nearly_planar_fan_meeting_only_at_its_shared_vertex() {
    let (rest, faces, landmarks) = isolate_geometry(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-0.25, 1.0, 0.75],
            [-1.0, 1.0, 1e-14],
        ],
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 4]],
    );
    let mesh = VertexMapAdvanced::new(
        &rest,
        &faces,
        &vec![false; rest.len()],
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    assert_eq!(
        mesh.apply(&Points::from([[0.0; 3]; 19]))
            .unwrap()
            .diagnostics
            .self_intersections,
        Some(0)
    );
}

#[test]
fn rejects_an_edge_crossing_beyond_a_shared_vertex() {
    let (rest, faces, mut landmarks) = isolate_geometry(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.05, 0.25, 0.0],
            [0.0, 0.0, -1.0],
        ],
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]],
    );
    landmarks[0] = 4;
    let fixed: Vec<_> = (0..rest.len()).map(|i| i < 6 && i != 4).collect();
    let mesh = VertexMapAdvanced::new(
        &rest,
        &faces,
        &fixed,
        landmarks,
        AdvancedMeshOptions::default(),
    )
    .unwrap();
    let mut moves = [[0.0; 3]; 19];
    moves[0] = [0.1, 0.0, 0.0];
    assert!(matches!(
        mesh.apply(&Points::from(moves)),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::SelfIntersection,
            ..
        })
    ));
}

#[test]
fn rejects_overlapping_tilted_coplanar_faces_in_either_order() {
    let (rest, mut faces, landmarks) = isolate_geometry(
        vec![
            [0.0, 0.0, 0.0],
            [0.125, 0.0, 0.125],
            [0.0, 0.1, 0.1],
            [5.0 / 128.0, 1.0 / 128.0, 6.0 / 128.0],
            [1.0 / 128.0, 5.0 / 128.0, 6.0 / 128.0],
            [10.0 / 128.0, 2.0 / 128.0, 12.0 / 128.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    );
    for _ in 0..2 {
        assert!(matches!(
            VertexMapAdvanced::new(
                &rest,
                &faces,
                &vec![false; rest.len()],
                landmarks,
                AdvancedMeshOptions::default(),
            ),
            Err(MeshMapError::InvalidMesh {
                reason: "rest mesh intersects itself"
            })
        ));
        faces.swap(0, 1);
    }
}

#[test]
fn rejects_a_collapsed_face_despite_roundoff_in_the_cross_product() {
    let e = f64::EPSILON / 2.0;
    let (mut rest, faces, mut landmarks) = isolate_geometry(
        vec![
            [1.0, 3.0, 0.0],
            [0.5, 1.625, 0.0],
            [-0.25 - e, -0.75 - 3.0 * e, 0.0],
        ],
        vec![[0, 1, 2]],
    );
    landmarks[0] = 1;
    let fixed: Vec<_> = (0..rest.len()).map(|i| i == 0 || i == 2).collect();
    let options = AdvancedMeshOptions::default();
    let mesh = VertexMapAdvanced::new(&rest, &faces, &fixed, landmarks, options).unwrap();
    let mut moves = [[0.0; 3]; 19];
    moves[0] = [0.0, -0.125, 0.0];
    assert!(matches!(
        mesh.apply(&Points::from(moves)),
        Err(MeshMapError::RejectedFrame {
            violation: MeshFrameViolation::InvertedTriangle,
            ..
        })
    ));
    rest[1][1] = 1.5;
    assert!(matches!(
        VertexMapAdvanced::new(&rest, &faces, &fixed, landmarks, options),
        Err(MeshMapError::InvalidMesh { .. })
    ));
}

#[test]
fn collision_tolerance_is_independent_of_plane_scale() {
    let (rest, triangles, landmarks) = grid();
    for scale in [1.0, 1.6e-162, 1e200, f64::from_bits(1)] {
        let options = AdvancedMeshOptions {
            collision_plane: Some([0.0, 0.0, scale, 0.0]),
            ..AdvancedMeshOptions::default()
        };
        let mesh = VertexMapAdvanced::new(
            &rest,
            &triangles,
            &vec![false; rest.len()],
            landmarks,
            options,
        )
        .unwrap();
        assert!(mesh.apply(&Points::from([[0.0, 0.0, -0.8e-9]; 19])).is_ok());
        assert!(matches!(
            mesh.apply(&Points::from([[0.0, 0.0, -1.2e-9]; 19])),
            Err(MeshMapError::RejectedFrame {
                violation: MeshFrameViolation::PlanePenetration,
                ..
            })
        ));
    }
}
