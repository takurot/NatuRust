# Timestamped thorax motion

`drive_from_timed_poses` and `CausalDriveFilter` are experimental Rust and Python APIs.
Both output the existing chest-frame specific force, angular velocity, and angular acceleration.
The V1 `drive_from_poses` and `SwayModel.step` remain the default interfaces.

## Input and output clock

Pass strictly increasing timestamps in seconds, world positions in metres with Y up, and
3 × 3 rotation matrices whose columns are the thorax's left, up, and forward axes.
Use matrices within 10⁻⁶ of orthonormal and right handed.
Divide the world positions by model size before conversion when the size is different from 1.
Arm swing has its own channel. Sample it on the same clock as the output drives.

For offline input, supply at least three poses. The converter returns a uniform clock starting
at the first timestamp. An open track ends at the last output clock tick inside the supplied
pose interval. If rounding puts an aligned final tick next to the last pose timestamp, the
converter uses the last pose timestamp. At either end it uses the nearest interior derivative
estimate. A loop requires an explicit period covering a whole number of output frames.
Omit the duplicate loop endpoint.
The converter checks the interval across the seam for the same gap, translation speed, and
rotation speed limits as any other interval. The seam must connect the same continuous motion.

Both interfaces reject invalid matrices, nonfinite data, nonincreasing timestamps, and intervals
shorter than one microsecond. They reject a missing-frame gap above 0.1 s, translation above
20 m/s, or rotation above 40 rad/s by default. Override these three limits to suit the input
track. The gap limit can be at most one second. These are plausibility checks based on the
interval speed, so a discontinuity within the configured limits can still produce a spike.
Relative turns within 10⁻⁷ rad of 180° are ambiguous and raise an error.
The offline converter bounds output to 10 through 1,000,000 Hz and at most 1,000,000 frames.

Rust reports `Error::InvalidPoses` and Python raises `ValueError` for rejected numeric input.
The causal filter retains the previous valid state after an error. Reset both the filter and
model after a long gap, a teleport, or a track change. Start the model on the first available
drive, then advance it by the difference between successive drive timestamps.

## Differentiation, filtering, and latency

For neighbouring intervals of lengths `h₀` and `h₁`, take position secants `v₀` and
`v₁` in world space. The position acceleration estimate is `2(v₁ − v₀) / (h₀ + h₁)`.
Use the same formula for angular acceleration with angular velocities in place of position
secants. Each angular velocity comes from a quaternion logarithm of the world-relative
rotation, divided by the interval length. Align quaternion signs for the shortest arc
before differentiation and interpolation.

The offline converter estimates derivatives on the original clock, interpolates the world
derivatives at each output timestamp, and interpolates orientation on SO(3). It subtracts
world acceleration from gravity and projects the resulting force and angular derivatives
into the thorax frame. The caller can choose a one-pole cutoff below output Nyquist. The
converter filters derivatives forwards and backwards before putting them on the output clock.
A periodic track uses the steady periodic state in both passes. The two passes have zero
phase shift for uniform periodic data. Their combined −3 dB bandwidth is lower than the
one-pole cutoff parameter. For an open track, each pass starts with its first sample,
so the start and end transients are less reliable than the interior. Use a source sampled fast
enough to capture the motion and choose a cutoff appropriate to the output clock.
A one-pole filter in two passes reduces aliasing with finite attenuation.

The causal filter accepts one pose at a time and emits its first drive on the third pose.
It uses the incoming and preceding secants, with no lookahead. For constant intervals the
unfiltered second derivative represents acceleration one frame before the arrival timestamp.
The optional smoothing coefficient is `1 − exp(−2π f_c h)`, where `f_c` is the cutoff in
Hz and `h` is the latest interval in seconds. At a regular sampling rate the one-pole
filter adds a frequency-dependent phase delay. At irregular rates the delay also depends on
recent intervals. A higher cutoff reduces smoothing delay and increases sensitivity to noise.
Without a cutoff both interfaces still differentiate the sampled poses.

Executable examples are `cargo run --locked -p naturust --example timed_motion` and
`python examples/timed_motion.py`. The Python example requires the NatuRust wheel.

## Archived drive frame rate check

`python validation/realism_motion.py --output motion_report.json` runs the comparison with
the NatuRust wheel and NumPy. It replays the four frozen quality-OK unseen running cases
from [the realism specification](REALISM_SPEC.md). The archive has 111 specific-force,
angular-motion, and arm samples per 2/3 s lap. It has no original pose tracks. The instrument
interpolates the 166.5 Hz archived drive onto 240 Hz and derives 30, 60, and 120 Hz from that
common stream. The 240 Hz clock adds no measured information. Each model begins from the
same standing blend, runs four laps, and measures N3 along thorax Y in the last lap.
Phase delay uses the first harmonic against the 240 Hz reference.

| Frozen case | 30 Hz amplitude difference | 60 Hz amplitude difference | 120 Hz amplitude difference |
| --- | ---: | ---: | ---: |
| 400 mL bikini | −10.66% | −2.21% | −0.28% |
| 400 mL bra | −10.93% | −2.50% | −0.27% |
| 400 mL none | −10.40% | −1.70% | −0.10% |
| 743.54 mL bra | −4.66% | −1.37% | −0.14% |

All four pass the 3% target at 60 Hz. One passes the 8% target at 30 Hz.
The 30 Hz input and output grids miss part of the running waveform and some output peaks.
Grounding the interpolation in the archived drive preserves the timing of that signal but
cannot recover the original pose trajectory. The 30 Hz target remains open for the
experimental pose path on comparable original captures.

## Synthetic response and convergence

The noise fixture generates a 2 Hz translation and a 0.5 mm perturbation at 70 Hz on a
240 Hz clock. It measures X specific force against the analytic clean signal over the final
three seconds. Legacy and causal paths receive the target-rate poses. The offline path
receives the full source and filters at 8 Hz before resampling. The causal cutoff is also
8 Hz. Delay measures the phase of the 2 Hz component.

| Output rate | Legacy force RMSE | Offline force RMSE | Causal force RMSE | Offline delay | Causal delay |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 Hz | 1.909 m/s² | 0.884 m/s² | 0.895 m/s² | <0.001 ms | 40.62 ms |
| 60 Hz | 1.527 m/s² | 0.884 m/s² | 0.922 m/s² | <0.001 ms | 28.98 ms |
| 120 Hz | 50.267 m/s² | 0.884 m/s² | 4.068 m/s² | <0.001 ms | 23.95 ms |

The 120 Hz poses already alias the 70 Hz perturbation. The offline result retains some force
noise and attenuates the clean component. Synthetic results characterize the signal processing.

The instrument tests the existing integrator and an experimental exterior midpoint scheme.
The scheme inserts one linearly interpolated drive and calls the public V1 `step` twice per
interval. It does not change V1 substeps. The reference advances the existing integrator
at 960 Hz on the known analytic input. Errors are the largest 3D displacement difference at
any of the 19 points, evaluated only on the coarser output clock. Standing-still errors are
zero for both methods. Representative values in millimetres follow.

| Input | 30 Hz existing / midpoint | 60 Hz existing / midpoint | 120 Hz existing / midpoint | 240 Hz existing / midpoint |
| --- | ---: | ---: | ---: | ---: |
| Constant acceleration | 0.0416 / 0.0367 | 0.0397 / 0.0306 | 0.0306 / 0.0170 | 0.0170 / <0.0001 |
| Constant yaw speed | 0.0035 / 0.0031 | 0.0031 / 0.0024 | 0.0024 / 0.0013 | 0.0013 / <0.0001 |
| Periodic acceleration | 0.1216 / 0.1246 | 0.0502 / 0.0459 | 0.0335 / 0.0202 | 0.0183 / 0.0017 |

The midpoint proposal helps on the constant-input fixtures and does not consistently
help on periodic input. Doubling model calls cannot restore details absent in coarse
input samples. The proposal remains a measurement in the validation tool.

The tool measures Python wall time for complete conversion of a four-second synthetic track.
In one 20-sample release-wheel run on Apple M2, CPython 3.11.2 and Rust 1.92.0, the median and
p95 were 0.45 ms and 0.45 ms for legacy conversion of 240 poses, 1.81 ms and 1.83 ms for
offline conversion of 960 poses to 240 drives, and 1.97 ms and 1.99 ms for 960 causal calls.
The respective observed ranges were 0.44 to 0.45 ms, 1.81 to 1.84 ms, and 1.97 to 2.06 ms.
The timings include Python argument and return conversion. The workloads differ by input
size and call pattern. The report records a local Rust version when the compiler is available.
