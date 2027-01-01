# Realism evaluation

This specification fixes the V1 comparison for the realism work. It gives motion
input and surface changes separate checks. The archived baseline describes the
adult left-side model at its default softness and damping.

## Reproduce the baseline

Install NumPy for the offline evaluator, then run these commands from the
repository root.

```sh
python validation/validate.py --check
python validation/realism_eval.py --check
```

`validation/results.csv` still holds the legacy results. The new schema is
version 1 in [realism_baseline.json](../validation/realism_baseline.json). The
default evaluator uses NatuPy 0.1.0, the V1 reference ported to Rust. To check the
Rust build, install the NatuRust wheel and use the same inputs and report.

```sh
python tools/with_naturust.py validation/realism_eval.py --check
```

For a new model, call `build_report(simulator, model_version=...)` from
`validation.realism_eval`. The simulator receives a `Case` with its complete
time, drive, and arm-swing arrays. Return the scored frames starting at
`case.score_from` in an array of shape `(frames, 19, 3)`, in `POINTS` order.
Use `compare_trajectories` to compare two aligned trajectories outside the
archive. It accepts one shared timeline. Align other sources before calling it
and check their frame timestamps and coordinate transforms at import.

To regenerate the default baseline, run the evaluator without `--check`. Use
`--output PATH` to generate a separate report. The check allows small floating
point differences across platforms and verifies data hashes and case labels
exactly.

## Archive and split

The 52 comparisons use the 16 running references and 36 dance references in
[validation](../validation/README.md). The input and FEM member SHA-256 hashes
are part of each case record. CSV hashes use LF line endings across checkouts.
The evaluator checks archived column order, frame count, finite values, and the
expected input time grid. The FEM files contain displacements in millimetres
without timestamps. Their samples inherit the archived input grid and scoring
window.

The split follows the archive labels. `fitted` contributed to the model fit,
`development` was used during model development, and `unseen` was originally
held from fitting. Running uses the fourth lap after the original half-lap
ramp. Dance starts from rest and scores from the first frame at or after
0.12 s. Peak times are measured relative to the first scored sample.

The six `doubtful` cases retain the archive's warning about crushed FEM
elements or cloth self-intersection. The archive does not identify the exact
failure for each flagged case. `ok` records the absence of a warning in the
archive. The primary comparison is the mean of case RMSEs over quality-`ok`
`unseen` cases. This excludes questionable comparisons from pass/fail and
fitting.

Freeze the quality-`ok` `unseen` cases as whole trajectories and exclude them
from new fits. The four frozen frame rate cases use the unseen running input.
They are `400_none_run_unseen`, `400_bra_run_unseen`, `400_bikini_run_unseen`,
and `743.54_bra_run_unseen`. The archive covers one adult shape, so this
historical split cannot establish independence by participant or shape.
Issue #56 tracks acquiring and freezing data grouped by participant or shape
and motion. Keep the historical FEM and any future human measurements under
separate provenance and split manifests.

## Metrics

The common frame is fixed to the thorax. Positive X is the body's left,
positive Y is up, and positive Z is forward. Time is in seconds and FEM
displacements are divided by 1,000 to obtain metres. The direction of the
drive is the model's specific-force convention, gravity minus acceleration.

| Metric | Definition |
|---|---|
| Axis RMSE per point | Square root of the mean squared displacement error over time for each axis. |
| Vector RMSE per point | Square root of the mean squared Euclidean error over time. |
| Case RMSE | Square root of the mean squared displacement error over frames, points and axes. |
| Peak-to-peak range and time | Maximum minus minimum per axis, and time of the largest signed displacement. A tie within 1 pm uses the first frame. |
| Relative range error | Absolute peak-to-peak difference divided by the reference range for motions spanning a complete declared period. |
| Phase lag | Fit a constant and the sine and cosine at the dominant eligible same-axis drive harmonic to both trajectories and the drive. Subtract point phase from input phase and wrap to `[-π, π)`. Positive values indicate lag. |
| Velocity and acceleration | Apply the same three-point derivatives on the shared time grid, with second-order one-sided ends and no smoothing. Differentiate once for velocity and twice for acceleration. Report each trajectory's peak absolute component and axis RMSE. |
| Stop response per point | Compute the largest displacement norm after the declared stop. Settling is the time from stop to the first sample after the last exit from the band. The band is 5% of the post-stop peak with a floor of 0.1 mm around standing. The remaining observation must cover 0.25 s. Report the final 0.25 s RMS norm as a fraction of the peak to show residual motion. |

A JSON `null` means unavailable. Peak time and relative range require at
least 0.1 mm peak-to-peak motion on the relevant axes. Phase requires a
declared period and at least one cycle of samples. Consider the first four
harmonics below half the inverse of the largest sample gap. Select the
harmonic that explains the most variance in the drive, preferring the lower
frequency on a tie. The selected frequency per axis is in `phase_driver_hz`.
It must explain at least half of the variance in each trace whose phase is
reported. Require a displacement harmonic of at least 0.1 mm peak-to-peak
and a drive harmonic of at least 1 μm/s² peak-to-peak. The unseen running
sequence has a dominant 3 Hz vertical input and a 1.5 Hz stride frequency.
Dance has no declared period.
The archive has no controlled stopping input, so it has no stop score.

## Checks and limits

The rate test derives 30, 60, and 120 Hz from one 240 Hz fixture per motion.
The fixtures cover rest, a single axis sine, mixed axes, angular velocity,
an abrupt input direction change, and a stop. They use high-rate V1 as the
engineering reference. The comparisons check input and integration behavior
under a known drive. They supply no new FEM or human accuracy evidence.

The initial R2 target for the four frozen running cases is at most 3%
absolute N3 Y range difference at 60 Hz, and 8% at 30 Hz, against a common
high-frequency input. These are sampling targets. The original archived
unseen drive is approximately 167 Hz and has no pose history. Interpolating
that drive onto a denser grid adds samples under the chosen interpolation
rule. A pose-to-drive comparison needs a source with pose records.

The initial R3 targets apply to representative engineering meshes. They
require zero displacement at fixed vertices and at most 1 mm landmark error.
Closed, consistently oriented cages target at most 5% relative volume error.
Triangle inversions and penetration of the specified collision proxy are
failures. Surface checks describe the display geometry.

| Evidence | Scope |
|---|---|
| Human accuracy | No independently measured adult trajectory is available here. |
| FEM agreement | Compare the archived 19 points. The reference has one shape, one material parameter set, and coarse elements. |
| Appearance | Evaluate the technical mesh and its constraints in the viewer. |
| Performance | Measure step, run, and vertex mapping independently from FEM agreement and display quality. |

## V1 performance

Run the release Criterion target and collect the sample distribution.

```sh
cargo bench --locked -p naturust-bench --bench perf
python validation/realism_perf.py --output validation/realism_performance.json
```

The step and run benchmarks use the same 400 mL `none` model, 160 inputs,
60 Hz step size, and warm state. A run operation advances all 160 input
frames. The vertex benchmark uses the existing 10,000 vertices and
`VertexMap::apply` rotation. It excludes construction. Criterion reports
batches of iterations. The collector divides each batch time by its
iteration count and reports the median and nearest-rank p95 across batches.
The committed measurements describe one release benchmark run and its machine.
[Machine metadata and sample statistics](../validation/realism_performance.json)

Existing CI speed gates continue to use `tools/bench_ratio.py`.

## Experimental A/B viewer

Generate the page with the Python bindings installed with NumPy. The page
loads from disk and starts paused.

```sh
python tools/mesh_viewer.py --adult --compare -o comparison.html
python tools/mesh_viewer.py --adult --compare --people 100 -o crowd-comparison.html
```

The scenario selector includes synthetic multiaxis, walk, run, stop, and
turn poses, plus archived running and dance inputs. A always uses the V1
Gaussian map. B can isolate timestamped input, constrained geometry, or
both. These options use V1 physics. For synthetic poses, A samples
the pose uniformly at 60 Hz. The timestamped path processes the same pose
trajectory sampled near 240 Hz with deterministic jitter and a 10 Hz
offline cutoff. Archived inputs already contain chest drives. Their
comparison offers Gaussian and constrained geometry.

Pass `--experimental-v2` to add an explicit V2 choice in B. This compares
the V2 no-history prototype against V1 on the same drive, arms and Gaussian
mesh. The viewer keeps input processing, surface mapping, and physics as
separate comparison choices. The archived score uses the original 19-point
evaluation window for both models.

```sh
python tools/mesh_viewer.py --adult --compare --people 100 --experimental-v2 -o comparison-v2.html
```

Both panels use the same open technical grid. The default attachment band is
35 mm wide. The optional `--local-attachment` flag keeps 35 mm through U3,
widens linearly to 45 mm at U4, and uses 45 mm through U5. The constrained
mode pins the outer row.

With the local ACCAD Female 1 Running C3D archive, reproduce the 100-person
stop and left-turn comparison using the Rust tracker. Run the same command
without `--local-attachment` and with distinct output paths for the 35 mm baseline.

```sh
python -m validation.realism_accad Female1Running_c3d.zip --local-attachment --recovery-step-mm 60 -o accad-local.html --report accad-local.json
```

The collision proxies pass through the chest-coordinate origin. The left plane keeps `Z + 0.20 X ≥ 0`.
The right plane keeps `Z - 0.20 X ≥ 0`. The slope came from the fitted running drive
across 36 volume and support configurations and both sides. The required
slope for 1 mm of axial clearance was approximately 0.1632 over those
landmark trajectories, including warm-up. The viewer rounds it up to the next
0.05 step and uses the same plane for every scenario and grid resolution.
The planes represent technical display geometry. The open grid has no
volume measurement.

A rejected frame holds the last accepted mesh or the rest mesh at startup.
The readout identifies held sides and any requested landmarks beyond the
proxy. White markers and N3 plots track the current model landmarks
independently of the mesh. The displayed shape uses 0.01 mm quantization.
The charts and archived metrics use the original landmark values.

In the 100-person export, the held-out running sequence has 5,800 displayed
side-frames. Moving from the rest-mesh-based plane to the mirrored chest
planes reduced requested-landmark conflicts from 1,153 to zero and
plane-related holds from 1,161 to zero. The corrected plane still led to
2,852 holds, compared with 2,855 with the prior plane. The remaining holds
were excessive edge strain (1,718), inversion or degeneracy (1,122),
and self-intersection (12) with the former 20 mm strip. These counts assign
each hold to its first failed check.

At 35 mm, the same sequence holds 1,028 of 5,800 side-frames (17.7%).
The separate fitted running wave holds 1,466 of 6,400 (22.9%), down from
2,656 (41.5%). Export it with `--scenario run-fitted`. The longest hold in
the held-out run is 11 displayed frames. The fitted waveform informs the
attachment choice. The archived unseen waveform was also inspected while
comparing widths and remains a V1 holdout.

The viewer reports impossible pin separation before interpreting mesh
rejections. If the distance between two prescribed vertices exceeds 1.5
times the shortest rest path between them, some edge must expand beyond
the 50% limit. This is a necessary condition for acceptance. The original
vertices, normal, collision and self-intersection checks still decide
whether to display the mesh. At 35 mm, 208 held-out running side-frames
violate the pin bound, down from 2,049 at 20 mm.

The offline edge-projection trial runs 32 sweeps on rejected frames whose
pins pass the distance bound. It keeps fixed vertices and landmarks pinned
and checks strain, face orientation, contact, and internal crossings before
counting a recovered frame. It recovered 268 of 820 such held-out running
frames and 117 of 498 fitted running frames. The viewer uses the widened
strip and its existing held-frame policy. Compare the prototype separately.

```sh
python validation/realism_mesh_repair.py --output edge-projection.json
```

Archived FEM overlay applies to the 400 mL unsupported left specimen.
Only cases labeled `ok` produce a reference overlay and RMSE. The viewer
uses the evaluation function and full scoring window above. A surface
change leaves the 19-point trajectory used for that score intact.

The release mesh benchmark with 10,000 vertices and 19,602 triangles completed
with zero rejected frames on Apple M2. Median preprocessing time across
10 samples was 1.33 ms for the Gaussian map and 26.69 ms for the constrained
map. Over 50 frame samples, median mapping took 74.00 µs and 8.92 ms,
respectively. This uses an open planar grid and measures the map separately
from playback.

```sh
cargo run --locked --release -p naturust-bench --example mesh_advanced
```

### Release gates

| Change | Status |
|---|---|
| V1 release path | Continue to use the frozen archive, golden results, and existing performance gates. |
| Timestamped input | Experimental. See [motion processing and the rate targets](REALISM_MOTION.md). |
| Constrained mesh | Experimental. See [mesh constraints and results](REALISM_MESH.md). |
| Profiles and independent left/right playback | Experimental. See [continuous volume profiles and evaluation](REALISM_PROFILE.md). |
| V2 physics | Experimental. See [ROM ablation and engineering gates](REALISM_V2.md). |
| Human accuracy | Pending independent adult measurements with appropriate authorization and a frozen split. See [data eligibility and availability](REALISM_DATA.md). |

### Viewer performance

The standard page retains its original V1 loop and crowd tiers. Comparison
uses the fine grid up to 16 people and the coarse grid above that.
Identical volume and support configurations share simulated data in the
comparison crowd. Every displayed person still draws in both panels.

Use `--profile` on a comparison export for Rust model run time, mesh
construction and per-frame mapping time, map storage, and total output.
The profile counts displayed side-frames with landmark/proxy conflicts,
pin-strain conflicts and mesh holds by reason. It also reports each sequence's
longest hold. Generation time includes input processing and packing.
Run the separate offline benchmark to record export wall time and browser
draw for 1 and 100 people.

```sh
python tools/benchmark_mesh_compare.py --repeats 5
```

The legacy benchmark plays the original V1 bounce. The comparison
benchmark plays the synthetic multiaxis case with the default constrained
mesh in B. Browser callback timings include WebGL submission and page
updates. FPS describes completed animation callbacks. The benchmark
uses SwiftShader and does not report GPU execution time.

One release run on an Apple M2 used Python 3.11.2, Rust 1.92.0, Chromium
161, and SwiftShader at 1200 × 800. Five runs per mode alternated export
order. Export time includes the Python process startup. FPS shows the
median and observed range. Callback p95 is the median of each run's p95.

| Mode | People | Export median | Drawn FPS | Callback p95 | HTML | WebGL buffers |
|---|---:|---:|---:|---:|---:|---:|
| Legacy | 1 | 0.076 s | 58.1 (49.7–60.0) | 0.1 ms | 0.19 MB | 0.14 MB |
| A/B, one scenario | 1 | 0.205 s | 27.0 (25.3–32.4) | 0.8 ms | 1.14 MB | 0.58 MB |
| Legacy | 100 | 0.612 s | 13.4 (7.0–15.5) | 0.3 ms | 7.06 MB | 5.28 MB |
| A/B, one scenario | 100 | 1.534 s | 6.1 (3.5–6.7) | 1.1 ms | 12.65 MB | 8.86 MB |

WebGL buffers count bytes supplied to WebGL for vertices, mesh indices,
and playback tracks. The 100-person A/B export retained 6.28 MB of
Rust mesh map storage. Use `--scenario NAME` to export a subset of the
seven scenarios. The single-person
synthetic walk, run, stop, and turn accepted every constrained frame.
The archived unseen run rejected frames against the display constraints.
Those frames show the last accepted mesh alongside the current landmarks
in the charts. The comparison has two panes and extra plots. The FPS rows
describe complete configurations on this machine.
