import numpy as np
import pytest

from naturust import MeshFrameError, VertexMapAdvanced


def grid():
    vertices = [(x * 0.02, y * 0.02, 0.0) for y in range(7) for x in range(7)]
    triangles = []
    for y in range(6):
        for x in range(6):
            i = 7 * y + x
            triangles.extend(((i, i + 1, i + 8), (i, i + 8, i + 7)))
    fixed = np.array([i < 7 or i >= 42 or i % 7 in (0, 6) for i in range(49)])
    landmarks = np.array([8 + 7 * (i // 5) + i % 5 for i in range(19)])
    return np.array(vertices), np.array(triangles), fixed, landmarks


def test_advanced_vertex_map_outputs_and_plane_rejection():
    vertices, triangles, fixed, landmarks = grid()
    mesh = VertexMapAdvanced(vertices, triangles, fixed, landmarks,
                             collision_plane=[0.0, 0.0, 1.0, 0.0])
    assert len(mesh) == len(vertices)
    assert mesh.storage_bytes > 0
    points = np.zeros((19, 3))
    positions, normals, diagnostics = mesh.apply(points)
    np.testing.assert_array_equal(positions, vertices)
    np.testing.assert_array_equal(normals, np.broadcast_to([0, 0, 1], positions.shape))
    assert diagnostics == {
        "max_edge_strain": 0.0,
        "volume_error": None,
        "inverted_triangles": 0,
        "penetrating_vertices": 0,
        "self_intersections": 0,
    }
    points[:, 2] = 0.002
    moved, normals, diagnostics = mesh.apply(points)
    np.testing.assert_array_equal(moved[fixed], vertices[fixed])
    np.testing.assert_array_equal(moved[landmarks], vertices[landmarks] + points)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    points[:, 2] = -0.002
    with pytest.raises(MeshFrameError, match="plane") as rejected:
        mesh.apply(points)
    assert rejected.value.diagnostics["penetrating_vertices"] > 0
    assert rejected.value.diagnostics["self_intersections"] is None
    np.testing.assert_array_equal(mesh.apply(np.zeros_like(points))[0], vertices)


@pytest.mark.parametrize("bad_field,bad_value", [
    ("triangles", [[0.5, 1, 2]]),
    ("fixed", [0, 1, 2]),
    ("landmarks", [0] * 19),
])
def test_advanced_vertex_map_rejects_invalid_geometry(bad_field, bad_value):
    args = dict(zip(("vertices", "triangles", "fixed", "landmarks"), grid()))
    args[bad_field] = bad_value
    with pytest.raises(ValueError):
        VertexMapAdvanced(**args)


@pytest.mark.parametrize(("field", "shape", "dtype"), [
    ("triangles", (4096, 2), np.int64),
    ("triangles", (4096, 3), np.int64),
    ("fixed", (4096,), np.bool_),
    ("landmarks", (4096,), np.int64),
])
def test_rejects_wrong_shape_before_reading_broadcast_view(monkeypatch, field, shape, dtype):
    class ShapeOnlyArray(np.ndarray):
        def tolist(self):
            pytest.fail("invalid shape was read")

    bad = np.broadcast_to(dtype(0), shape).view(ShapeOnlyArray)
    asarray = np.asarray
    monkeypatch.setattr(np, "asarray", lambda array, *a, **kw:
                        array if array is bad else asarray(array, *a, **kw))
    args = dict(zip(("vertices", "triangles", "fixed", "landmarks"), grid()))
    args[field] = bad
    with pytest.raises(ValueError, match=field):
        VertexMapAdvanced(**args)


def test_tracker_shares_geometry_but_keeps_playback_state_independent():
    vertices, triangles, fixed, landmarks = grid()
    mesh = VertexMapAdvanced(vertices, triangles, fixed, landmarks,
                             collision_plane=[0.0, 0.0, 1.0, 0.0])
    tracker = mesh.tracker()
    other = mesh.tracker()
    points = np.zeros((19, 3))
    points[:, 2] = .002
    positions, _, diagnostics = tracker.step(points)
    assert diagnostics["status"] == "exact"
    assert diagnostics["rejection"] is None
    assert not diagnostics["incompatible_pins"]
    np.testing.assert_array_equal(positions, mesh.apply(points)[0])

    points[0, 2] = -.002
    positions, _, diagnostics = tracker.step(points)
    assert diagnostics["status"] in ("partial", "held")
    assert diagnostics["incompatible_pins"]
    assert diagnostics["pin_conflicts"]["plane_vertex"] == landmarks[0]
    assert "plane" in diagnostics["rejection"]
    np.testing.assert_array_equal(positions[fixed], vertices[fixed])
    assert np.all(positions[:, 2] >= -1e-9)
    assert diagnostics["self_intersections"] == 0
    with pytest.raises(MeshFrameError, match="plane"):
        mesh.apply(points)

    tracker.reset()
    expected = other.step(points)
    actual = tracker.step(points)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[2] == expected[2]


@pytest.mark.parametrize("step", [0., -.01, float("nan"), float("inf")])
def test_tracker_rejects_invalid_recovery_limit(step):
    mesh = VertexMapAdvanced(*grid())
    with pytest.raises(ValueError):
        mesh.tracker(max_recovery_step_m=step)


def test_tracker_recovers_without_exceeding_explicit_display_step():
    vertices, triangles, fixed, landmarks = grid()
    mesh = VertexMapAdvanced(vertices, triangles, fixed, landmarks,
                             collision_plane=[0.0, 0.0, 1.0, 0.0])
    tracker = mesh.tracker(max_recovery_step_m=.003)
    displacement = np.zeros((19, 3))
    displacement[:, 2] = -.004
    last, _, diagnostics = tracker.step(displacement)
    assert diagnostics["status"] == "held"

    displacement[:, 2] = .008
    for expected in ("partial", "partial", "exact"):
        current, _, diagnostics = tracker.step(displacement)
        assert diagnostics["status"] == expected
        assert diagnostics["recovery_limited"] == (expected == "partial")
        assert np.max(np.linalg.norm(current - last, axis=1)) <= .003 + 1e-10
        np.testing.assert_array_equal(current[fixed], vertices[fixed])
        last = current
    np.testing.assert_array_equal(last[landmarks], vertices[landmarks] + displacement)


def test_tracker_pin_diagnostics_are_serializable_for_extreme_finite_targets():
    from json import dumps

    mesh = VertexMapAdvanced(*grid(), collision_plane=[0., 0., 1., 0.])
    displacement = np.zeros((19, 3))
    displacement[0] = [-1.7e308, 0., -1.7e308]
    _, _, diagnostics = mesh.tracker().step(displacement)
    assert diagnostics["status"] == "held"
    assert diagnostics["incompatible_pins"]
    assert diagnostics["pin_conflicts"]["stretch"] is not None
    assert diagnostics["pin_conflicts"]["stretch"]["distance_m"] is None
    dumps(diagnostics, allow_nan=False)
