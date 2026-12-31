# Continuous-volume body profiles

`BodyProfile` and `ProfileModel` are experimental Rust and Python APIs for character
animation. Version 1 of the profile uses model ID `v1-output-space`. It accepts the
existing support conditions and finite volumes from 100 to 984.55 mL per side.
Use one profile and one model per side. Each side has its own volume, support,
softness, damping and arm input. The chest drive can be shared when the sides
belong to the same character.

The profile's side, support and volume bounds identify the V1 coefficient sets.
Softness and damping keep the V1 ranges and retain their engineering meanings.
The two endpoint models receive the same drive and the arm channel for that
side. Their states evolve separately. The model blends their 19 thorax-frame
displacements and standing points using the volume fraction between the endpoints.
At a table volume it runs a single V1 model and returns the same values as V1
for inputs in the profile's operating range.

The standing shape uses the same landmark correspondence as the V1 table.
Profiles describe a volume and support with the table's adult shape. Other
shapes, arbitrary tissue properties, independent human-motion references and
outside-table volumes require additional data. The curves vary continuously
with volume. The slopes may change at table volumes.

## Use a profile

In Rust, construct a `BodyProfile::new(volume_ml, condition, options)`, then pass it
to `ProfileModel::new(profile, true)` to confirm the body is adult. Use `step` for
one frame or `run` with a caller-supplied output slice for a sequence. Use
`reset` to start a new sequence at rest. The absolute limits for each drive
component are 100 m/s² for specific force, 40 rad/s for angular velocity and
1000 rad/s² for angular acceleration. These are engineering limits. The step
interval follows the V1 range and must be positive, finite and at most 3600 s.

The model checks the full input batch before advancing either endpoint. It
rejects any non-finite endpoint dynamics or displacement during playback,
including overflow under sustained extreme drive. An error preserves the
previous state and, in Rust, the caller's output buffer. Rust `run` uses one
temporary displacement buffer to commit a batch after every frame succeeds.

```python
from naturust import AT_REST, BodyProfile, ProfileModel

left = ProfileModel(BodyProfile(475, "none", side="L"), adult=True)
right = ProfileModel(BodyProfile(590, "bra", side="R"), adult=True)
left_displacement = left.step(1 / 60, AT_REST, arm=0.1)
right_displacement = right.step(1 / 60, AT_REST, arm=-0.2)
```

Each displacement is a mapping of the 19 landmark names to thorax coordinates
in metres, relative to the side's `rest` mapping. Python's `run` takes `(N, 9)`
drives and optional `(N,)` arms, and returns a `(N, 19, 3)` NumPy array. Python's
`positions` accepts a mapping or `(19, 3)` NumPy-compatible displacement and adds
the standing shape. The package, profile constructor and `step` also work
without NumPy.

## Archive and playback checks

```sh
python validation/realism_profiles.py --people 100 --samples 5 --output profiles.json
```

The leave-one-volume-out check skips the target table volume and uses its
nearest neighbours of the same support condition. It compares that output to
both the FEM record and the matched V1 model with the R1 trajectory metrics.
The report preserves the archived split and quality flag for every scored case.
It lists the excluded cases with reasons. Six doubtful FEM cases and eight
edge-volume cases were excluded. Edge volumes have no neighbours on both
sides after the target volume is removed.

| Archived split | Cases | Mean case RMSE, matched V1 | Mean case RMSE, volume left out |
| --- | ---: | ---: | ---: |
| Fitted | 10 | 0.661 mm | 1.112 mm |
| Development | 6 | 0.576 mm | 0.526 mm |
| Unseen | 22 | 0.882 mm | 0.923 mm |

On the historical unseen split the mean case error increased 4.7% and four
of 22 cases increased more than 10%. The largest increase was 78.8% for
`743.54_sports_dance`. Its matched and left-out errors were 0.560 mm and
1.001 mm. These are diagnostics within the existing FEM specimen and do
not establish accuracy at an independent volume or shape. No additional
coefficients were fitted to the archive.

The report also plays a 241-frame 60 Hz synthetic drive through independently
configured sides and checks finite outputs and byte-identical replays after
reset. It alternates the V1 endpoint and profile playback order over five
samples following one warm-up. Times include Python batch conversion, native
model work and return arrays. Construction, reset, replay hashing and mesh
rendering run outside the timed regions.

| People | V1 endpoint median (range) | Interpolated profile median (range) |
| --- | ---: | ---: |
| 1 | 1.57 ms (1.56–1.61) | 3.59 ms (3.48–3.95) |
| 100 | 151.34 ms (151.30–151.76) | 340.19 ms (338.87–345.40) |

These ranges are from one Apple M2 machine with CPython 3.11.2 and a release
wheel built using Rust 1.92.0. Interpolated sides run two V1 endpoints, so
they do more model work per frame. The 100-person run processed 48,200 side
frames per sample.
