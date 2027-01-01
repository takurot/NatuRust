# Experimental surface deformation

`VertexMapAdvanced` deforms a triangle mesh in chest coordinates from the
same 19 displacements the model computes. It is an experimental display
option. The constraints characterize the technical mesh. Human motion
accuracy and FEM agreement require separate validation.

## Mesh inputs

Give the map rest vertices in metres, triangle indices with consistent
winding, a Boolean fixed mask, and 19 distinct vertex IDs in `POINTS`
order. Refine the rest mesh at the landmark locations before construction
when the landmarks lie inside triangles. Fixed vertices remain in place.
A landmark on a fixed vertex can request only zero displacement.

```python
from naturust import MeshFrameError, VertexMapAdvanced

mesh = VertexMapAdvanced(rest, triangles, fixed, landmark_ids)
try:
    positions, normals, diagnostics = mesh.apply(displacement)
except MeshFrameError as error:
    print(error, error.diagnostics)
```

An optional plane `[nx, ny, nz, offset]` keeps vertices in the half-space
`n · position >= offset`, with a 1 nm tolerance. Use a unit inward normal
and the offset in metres. A nonunit normal rescales the offset with it.
The plane is a caller-supplied chest proxy. It can represent a locally
planar attachment region.

The corresponding Rust constructor is
`VertexMapAdvanced::new(&rest, &triangles, &fixed, landmark_ids, options)`.
`apply(&displacement)` returns absolute positions and unit, area-weighted
normals. Both arrays use the original vertex ID order. An error gives the
caller a stable choice to keep the last accepted frame or show the rest
mesh. The map holds no playback history.

## Interpolation and checks

Preprocessing rejects degenerate triangles, nonmanifold edges or vertex
fans, inconsistent winding, intersections, and proxy-plane penetration in
the rest mesh. It assigns each vertex inverse-square weights derived from
shortest edge paths to the landmarks. It adds a zero-displacement weight
derived from the distance to the nearest fixed vertex. A disconnected
component with no landmarks stays at rest. Nearby disconnected parts can
carry motion independently. The Gaussian `VertexMap` uses Euclidean
distances, a reach fade, and sparse weights.

A single closed, consistently oriented cage gets a signed volume reference.
The volume projection makes up to eight corrections along the volume
gradient at free vertices. It skips fixed and landmark vertices. The target
is within 0.5% of the reference and the frame limit is 5%. Open and
disconnected inputs report `None` for volume. A capped display proxy has
its own volume, which applies only to that proxy.

Each frame checks the absolute edge strain `abs(length / rest_length - 1)`,
triangle orientation against the rest normal, cage volume, and the optional
plane. The default edge limit is 0.5, or a 50% change in length. A
rest-triangle bounding volume hierarchy refits to the current positions
before checking intersections. Edges and vertices shared by adjacent faces
are allowed to touch. For a shared vertex, the check looks for a common
ray from that vertex through both triangles. For a shared edge, it checks
for coplanar overlap. Separating projections and triangle areas use
scale-dependent roundoff bounds. The intersection check works on
individual frames. Orientation against the rest normal deliberately rejects
large local turns. These limits can reject legitimate motion on a coarse or
thin technical surface.

Rejected frames expose the violation and the diagnostics reached before
rejection. A missing intersection count means an earlier limit failed
before the triangle-pair check. Accepted frames have zero inversions,
penetration, and self-intersections. The 19 requested vertices are exact
within floating-point arithmetic. The closed cage fixture checks the 5%
threshold using a surface flux calculation independent of the solver's
volume formula.

Preprocessing uses one Dijkstra search per landmark and a multi-source
search for the fixed mask. With `V` vertices and `E` edges, those searches
take `O(20 (V + E) log V)` and the map retains `19 V` weights. Each frame
blends those weights and checks edges and faces in linear passes.
Intersection cost depends on the number of overlapping bounding boxes.
Dense overlaps can require quadratic triangle-pair checks. Cage projection
adds at most eight linear passes.

## 10,000-vertex benchmark

```sh
cargo run --locked --release -p naturust-bench --example mesh_advanced
```

The benchmark uses a 100 × 100 planar grid, 19,602 triangles, a fixed
boundary on one side, and a varying 0.3–0.5 mm landmark displacement. It
alternates V1 and advanced measurements within each of five release runs
on an Apple M2 with 8 cores, macOS arm64, and Rust 1.92.0. The table gives
the median across the five run medians and the range of those medians.
P95 is the median across the five per-run p95 values. The benchmark
checks each frame's output and records zero frame failures.

| Mode and stage | Samples per run | Median (ms) | Run median range (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Gaussian preprocessing | 10 | 1.230 | 1.226–1.246 | 1.308 |
| Advanced preprocessing | 10 | 22.372 | 22.306–22.948 | 23.005 |
| Gaussian displacement | 50 | 0.069 | 0.068–0.073 | 0.076 |
| Advanced positions, normals and checks | 50 | 8.264 | 8.236–8.870 | 8.629 |

The V1 map's estimated storage is 1,485,968 bytes. The advanced map
reports 5,174,888 bytes. The respective output arrays use 240,000 and
480,000 bytes. One run peaked at 20,037,632 bytes resident for the process
that measured both maps, including its inputs and scratch buffers.
The benchmark times mesh operations on the same grid. Its frame times
include different outputs and checks and exclude the model and renderer.

## Track a sequence

The experimental `MeshTracker` uses the stateless map as its first attempt at
each frame. When the map rejects a frame, it checks incompatible hard pins before
trying a bounded local repair. Repair moves only free vertices and checks the
result against the original rest geometry. When the target remains infeasible,
a direction-selective partial update can move the surface toward it. The
tracker also supports a maximum vertex move per frame when returning from a
partial update or hold. This limit is in metres and applies only during
recovery. Partial and held surfaces retain the previous valid shape wherever
the constraints prevent movement.

A tracked frame reports its displayed geometry and one of three statuses.
`exact` satisfies the current landmark targets, `partial` updates the surface
without satisfying every target, and `held` keeps the previous surface. Plot
the original landmarks independently of tracked geometry. The rejection reason
describes the original stateless attempt and can be present on an exactly
repaired frame. Construct a separate tracker per side and reset it before each
new sequence.

In Rust, construct a tracker with
`MeshTracker::new(Arc::new(map), max_recovery_step_m)` and call `step` for
each landmark displacement. In Python, use:

```python
tracker = mesh.tracker(max_recovery_step_m=0.06)
positions, normals, diagnostics = tracker.step(displacement)
tracker.reset()
```

Add `--mesh-repair` to the comparison viewer to select the tracked surface in
panel B. `--mesh-recovery-step-mm` sets an optional limit. The viewer uses
the limit per displayed frame. The 60 mm value used in the validation below
is an engineering comparison setting.

```sh
python -m pip install ezc3d
curl -fLO https://accad.osu.edu/sites/accad.osu.edu/files/Female1Running_c3d.zip
python -m validation.realism_accad Female1Running_c3d.zip \
    -o accad-100.html --report accad-100.json --recovery-step-mm 60
cargo run --release --locked -p naturust-bench --example mesh_advanced
```

The ACCAD validation uses the installed NatuRust wheel with NumPy support. It
checks the archive checksum, derives 60 Hz chest and arm input from the 120 Hz
stop and left 90° turn captures, and exports an offline comparison of 100
people using 36 repeated body configurations. The audit reports the longest
hold, partial updates, missed landmark targets, surface-to-target deviations and
recovery motion. ACCAD provides the body motion input. The 19 landmarks and
surface displacements are NatuRust model outputs. The motion data comes from
the [ACCAD Open Motion Project](https://accad.osu.edu/research/motion-lab/mocap-system-and-data)
under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
