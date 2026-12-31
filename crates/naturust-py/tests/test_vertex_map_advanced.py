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
