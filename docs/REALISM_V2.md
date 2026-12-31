# Experimental biomechanics V2

V2 keeps the five FEM-derived generalized coordinates and the V1 standing geometry, thorax frame and ordered 19-point readout. The default model remains `SwayModel`. Select `BiomechanicsV2` explicitly to compare these three modes.

| Rust configuration | Python `residual` | Dynamics and readout |
|---|---|---|
| `V2Config::V1` | `v1` | Complete V1, including the ridge history and the extra 400 mL bra readout |
| `V2Config::NoHistory` | `no_history` | V1 dynamics and base readout, including the 15 ms lag of specific force where V1 uses it |
| `V2Config::Maxwell { .. }` | `maxwell` | `no_history` plus one finite-relaxation branch per coordinate |

`BiomechanicsV2::new` and the Python constructor without a `residual` use `no_history`. V2 uses the same SI input and arm convention as [V1](MODEL.md). The `step` output is displacement from standing, `run` returns ordered `(frames, 19, 3)` displacements, and `positions` adds the standing geometry. `reset` also clears any branch strain. In the experimental modes the maximum step is 0.1 s and the absolute limits per component are 100 m/s², 40 rad/s and 1,000 rad/s² for specific force, angular velocity and angular acceleration. The `v1` mode accepts the original V1 ranges.

```python
from naturust import AT_REST, BiomechanicsV2

model = BiomechanicsV2(400, "bra", adult=True)
positions = model.positions(model.step(1 / 60, AT_REST))
```

## Dynamics and coefficients

In the normalized V1 coordinates the equation is

```text
M q̈ + C(q) q̇ + ∇U(q) + f_branch(q, a) = F(drive, arm, q, q̇)
M = I₅
```

`U` includes the quadratic tissue term, the integrated smooth unilateral straps with standing preload removed, and the radial stop. The strap slope lies between zero and one, so the strap damping adds nonnegative rank-one terms to `C`. `F` keeps gravity, Euler, centrifugal and Coriolis terms and arm drive in the thorax frame.

For the Maxwell mode `f_branch,i = kᵢ(qᵢ − aᵢ)` and `ȧᵢ = (qᵢ − aᵢ)/τ`. The stiffness `kᵢ` multiplies the positive part of the tuned V1 stiffness diagonal by the caller's `stiffness_fraction` in `[0, 1]`. The branch stores `½ kᵢ(qᵢ − aᵢ)²` and dissipates at a rate of `kᵢ(qᵢ − aᵢ)²/τ`. Each substep holds `q` fixed for the exact exponential relaxation update and then treats the added spring at the updated `q`. This adds a nonnegative `h² kᵢ` to the diagonal of the existing implicit velocity solve. The existing linear interpolation and 2 ms substep limit are used, with at most 50 substeps in an experimental-mode call. Drive can add energy to the system. The numerical checks below exercise unforced rest and settling after drive stops.

Configuration schema version 1 is exposed by Rust `V2_SCHEMA_VERSION` and Python `model.schema_version`. The unchanged [V1 packer](../tools/pack_coefficients.py) and its 36 JSON inputs supply the coefficient binary `crates/naturust/data/coefficients.bin` with SHA-256 `58ea6080c6493f56a6ee64e13d9b9dc0ce2d24ddf6b3ca86f8a67f7fbf1eae04`. The evaluator repacks the inputs in memory and checks the binary. It audits matrix symmetry, stiffness at standing equilibrium, and damping. For the archived coefficients, the smallest equilibrium stiffness eigenvalue was 199.51, the smallest linear damping eigenvalue was 4.72 × 10⁻⁷, and the smallest strap damping coefficient was 2.72 × 10⁻¹¹ in the inherited normalized coordinates.

The fixed engineering trial uses `relaxation_seconds=0.04` and `stiffness_fraction=0.25`. These values were declared before evaluating any archive split. They carry no measured material properties and have no fitted parameters. The trial uses the same 19 points and five coordinates across all modes.

## Historical FEM ablation

Each case uses the original drives, warm-up and scoring interval. The score is the root mean square of the three-dimensional error magnitude over scored frames and 19 points, then averaged with equal weight per case. The archived `train`, `validation` and `test` partitions preserve the earlier fitted, development and unseen labels. All three share the FEM source geometry. Six cases flagged for crushed elements or cloth self-intersection are listed in the JSON and excluded from scoring.

| Archive split | Usable cases | V1 mean RMSE | No history mean RMSE | Maxwell mean RMSE |
|---|---:|---:|---:|---:|
| Train | 10 | 1.1445 mm | 1.5426 mm (+34.78%) | 2.8744 mm (+151.14%) |
| Validation | 11 | 1.0900 mm | 1.1414 mm (+4.71%) | 1.4162 mm (+29.92%) |
| Test | 25 | 1.4610 mm | 1.4644 mm (+0.23%) | 1.9043 mm (+30.34%) |

The test threshold requires at least 20% lower mean RMSE, at most 10% regression in any case, and measured phase errors within 0.1 cycle. Phase is the wrapped lag difference of each observable point-axis divided by the declared motion period. Four test cases had measurable periodic phase. The JSON includes each case and its source SHA-256, per-axis amplitude, velocity, acceleration and phase with unavailable phase marked `null`. Each case gives the number of reference phase axes and the number of axes measurable in both trajectories.

| Test candidate | Cases with >10% error increase | Largest case error increase | Cases >0.1 cycle | Largest measured phase error |
|---|---:|---|---:|---:|
| No history | 5 | 20.54%, `400_bra_run_unseen` | 0 | 0.0402 cycle |
| Maxwell | 16 | 92.09%, `400_bra_run_unseen` | 1 | 0.1459 cycle |

Both candidates failed the numeric threshold. The shared-geometry archive also fails the independent dataset requirement. Keep V2 experimental. The largest degradation in both candidates was in the 400 mL bra case, so removing its fitted memory and adding relaxation should be tested as separate changes when independent data are available.

## Engineering validation

The reference mode matched V1 exactly for both sides of all 36 anchors in the Rust test. The two experimental modes stayed at zero for an 8 s rest, produced finite bounded displacements during a 180 s mixed linear and angular drive, and settled below 1 µm within the subsequent 10 s at rest in the 400 mL bra test. Rust tests cover reset, invalid inputs leaving both state and output untouched, and no heap allocations during `step` or `run` for either experimental mode.

At sustained extreme rotation, simultaneous 40 rad/s angular velocity and 1,000 rad/s² angular acceleration on each axis can drive the experimental model outside its numerical range even though each component is within the input limits. Both experimental modes reject a step that produces non-finite state or positions. A failed step preserves its prior state. Batch calls simulate once on a copy to find the first failure without changing the state or output, then replay successful batches to write the output without allocating. This costs an extra integration pass for successful experimental batches. Use `reset` to resume from standing if continued inputs fail from the preserved state.

Across the six 400 mL unsupported synthetic fixtures, the largest 3D RMSE with each mode's 240 Hz trajectory as its reference decreased as the sampling rate increased. Synthetic stop fixtures also report settling time and residual displacement ratios per point.

| Mode | 30 Hz | 60 Hz | 120 Hz |
|---|---:|---:|---:|
| V1 | 0.0487 mm | 0.0128 mm | 0.0053 mm |
| No history | 0.0469 mm | 0.0132 mm | 0.0054 mm |
| Maxwell | 0.0386 mm | 0.0097 mm | 0.0031 mm |

Release timings below are a local single-thread measurement on an Apple M2 with Rust 1.92.0. Each timing sample covers 8,192 steps of 60 Hz mixed input, after 240 warm-up steps. Five samples per mode were interleaved in rotating order under shared machine load. The median and range are in µs per side per step. Both candidates were below the provisional 10 µs target on these two anchors.

| Anchor | V1 | No history | Maxwell |
|---|---:|---:|---:|
| 400 mL bra | 3.615 (3.612–3.672) | 1.996 (1.995–2.005) | 2.230 (2.229–2.315) |
| 743.54 mL unsupported | 2.916 (2.915–2.918) | 1.953 (1.951–1.953) | 2.185 (2.183–2.190) |

## Reproduce

Build and install the current `naturust` Python package from `crates/naturust-py`. From the repository root, run

```sh
cargo test --locked -p naturust --test biomechanics_v2 --test no_alloc
cargo run --locked --release -p naturust --example v2_timing
python -m pytest crates/naturust-py/tests/test_biomechanics_v2.py crates/naturust-py/tests/test_realism_v2.py
for split in train validation test synthetic; do
    python -m validation.realism_v2 --split "$split" --output "/tmp/naturust-v2-$split.json"
done
```

Re-identification needs displacement fields or measured motion from independent shapes, with geometry, support, motion and correspondence recorded by the [dataset workflow](../validation/datasets/). If those fields become available, fit positive mass, stiffness and dissipative parameters on the training split, use development data to compare asymmetric and anisotropic responses, and compare 5, 8, 12 and 16 modes on accuracy and runtime. Freeze those coefficients and their data hashes before scoring a separate holdout.
