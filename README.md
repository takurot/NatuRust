# NatuRust

**Natural Breast Motion Physics in Rust**

NatuRust is a Rust port of [NatuPy](https://github.com/mino-minomushi/NatuPy) by るー. It reproduces the natural breast
motion of 3D avatars with lightweight equations, based on finite-deformation finite element analysis (FEM). It can be
used from Rust, from Python (package `naturust`) and from the command line.

![NatuRust: the surface mesh and the 19 computed points, coloured by distance from the standing position](docs/banner-naturust.png)

Give it the motion of the thorax; it returns the displacement of 19 points on the breast surface. One step takes about
3 µs on an Apple M2. For adult bodies only.

[日本語の説明](README.ja.md) · **[How to use NatuRust](docs/RUST.md)** · [Model usage: axes and bones](docs/USAGE.md) · [Equations](docs/MODEL.md) · **[Paper (PDF)](paper/NatuPy_paper_en.pdf)** ([Japanese](paper/NatuPy_paper_ja.pdf))

![100 adult models moving at once in a 10-by-10 grid, with 200 breast surface meshes](docs/naturust-100-people.gif)

*The 100 models vary in size, support condition, and motion phase. Each surface is interpolated from 19 computed points.*

- **Same equations and coefficients as NatuPy, about 200 times faster.** The results agree within 1e-9 mm
- 9 sizes from 100 mL to **984.55 mL per breast (the largest size)** x 4 conditions (`none`, `bra`, `sports`, `bikini`)
- `softness` and `damping` parameters for a stronger, longer sway
- Causal: one call per frame, so it can run during playback
- Many people or many frames at once: `run()`, `VertexMap` for mesh vertices, crowd demos and a mesh viewer

> **Status: experimental (0.1.0).** The model was compared with FEM, **not with measurements on people**.
> Do not use it for medical decisions or to claim the performance of a garment.

## Install

With CPython 3.9 or later, install [`naturust` from PyPI](https://pypi.org/project/naturust/):

```bash
python -m pip install naturust
```

Use `python -m pip install 'naturust[numpy]'` for `SwayModel.run()` and `VertexMap`. PyPI provides wheels for Linux
x86-64 (glibc 2.28 or later) and Windows x86-64. Building from the source distribution or this checkout, including on
macOS, requires [Rust](https://rustup.rs) 1.85 or later.

To install from this repository:

```bash
git clone https://github.com/takurot/NatuRust
cd NatuRust
python3 -m venv .venv
. .venv/bin/activate
pip install "./crates/naturust-py[numpy]"
```

## Use

```python
from naturust import SwayModel, drive_from_poses

drives = drive_from_poses(positions, rotations, fps=60, loop=True)   # animated thorax
model = SwayModel(400, "sports", adult=True, side="L")
for d in drives:
    moved = model.step(1 / 60, d, arm=0.0)      # metres, thorax frame
    print(moved["N3"])                          # tip: (left, up, forward)
```

Code written for NatuPy runs with `import naturust as natupy`. From Rust and for `run()` and `VertexMap`, see
**[docs/RUST.md](docs/RUST.md)**. `python tools/with_naturust.py examples/character.py` runs the whole path from a chest
bone to moved vertices, and [docs/USAGE.md](docs/USAGE.md) explains every step: axes for Blender, Unity, Unreal and
glTF, bone offsets, loops and troubleshooting. From the command line, a CSV goes in and a CSV comes out:

```bash
cargo run --release -p naturust-cli -- validation/run_unseen.csv --volume 400 --condition bra --adult -o out.csv
```

To watch the motion, write a self-contained page and open it in a browser (`--people 1` to 120, 64 by default):

```bash
python tools/mesh_viewer.py --adult -o mesh.html
```

The experimental comparison uses the same time and camera for both panes. Select a synthetic walk, run, stop,
or turn, or compare the archived run and dance with their FEM landmarks. Use `--people 100` for the crowd tier.

```bash
python tools/mesh_viewer.py --adult --compare -o comparison.html
```

Add `--experimental-v2` to compare the experimental V2 dynamics on the same drive and surface.
The [body profile API](docs/REALISM_PROFILE.md) offers continuous volume and independent sides.
See the [realism evaluation specification](docs/REALISM_SPEC.md) for the measured results and release gates.

### Input

| Value | Meaning |
|---|---|
| `drive[0:3]` | gravity minus acceleration of the thorax, m/s². Standing still is `(0, -9.80665, 0)` |
| `drive[3:6]` | angular velocity, rad/s |
| `drive[6:9]` | angular acceleration, rad/s² |
| `arm` | arm swing, −1 to 1. `arm_swing(left_deg, right_deg)` computes it from the upper-arm angles |

All in the thorax frame: x = body's left, y = up, z = forward. Put the origin on the midline of the trunk so that the
standing tip lands at `model.rest["N3"]`. Use one instance per side and per motion, or call `reset()`.
Smooth captured motion first: the input contains second derivatives.

### Sizes

One breast, in mL: 100, 200, 300, 400, 534.21, 635.07, 743.54, 859.93, **984.55 (largest)**. Other values raise an error.

### Stronger sway

```python
SwayModel(400, "bra", adult=True, softness=1.5, damping=0.5)
```

| Parameter | Range | Effect |
|---|---|---|
| `softness` | 1 (standard) to 2 | larger = wider sway, by roughly the same factor |
| `damping` | 1 (standard) down to 0.25 | smaller = the sway lasts longer after a stop |

They are for the look: only the standard values were compared with FEM. [How much they change](docs/USAGE.md#6-make-the-sway-stronger)

## How close is it to FEM?

Vertical range of the tip in one running cycle (mm, FEM → model). Only the "unseen" run says how the model does on new motion.

| Volume | Condition | Unseen run | Run used for fitting |
|---|---|---|---|
| 400 mL | none | 57.4 → 61.1 (+6%) | 52.7 → 54.4 |
| 400 mL | bra | 37.1 → 33.3 (−10%) | 22.4 → 22.5 |
| 400 mL | bikini | 49.4 → 42.9 (−13%) | 37.7 → 34.5 |
| 400 mL | sports | 30.2 → 18.5 (−39%) * | 18.9 → 13.9 * |
| 743.54 mL | none | 84.8 → 97.2 (+15%) * | 84.8 → 84.2 |
| 743.54 mL | bra | 73.7 → 60.3 (−18%) | 51.8 → 50.8 |
| 743.54 mL | bikini | 73.8 → 74.4 (+1%) * | 65.9 → 66.5 |
| 743.54 mL | sports | 54.8 → 46.5 (−15%) * | 39.7 → 38.1 * |

\* The FEM run itself is doubtful (crushed elements or cloth passing through itself).

In a gentle dance, all nine sizes were compared. Over the 21 size and condition pairs that had not been evaluated before
on motion outside the fit, the mean error was 0.61 mm (RMSE over 19 points) and 0.59 mm (tip range).

`python tools/with_naturust.py validation/validate.py` recomputes all 52 comparisons from the FEM displacements in `validation/fem/`
([results](validation/results.csv)).

### Limits

- **Sports bra results are not reliable yet.** In running, the model moves too little.
- Nothing above 984.55 mL, and no sizes in between. The two largest sizes were compared with FEM in the dance only.
- The right side is an exact mirror image of the left. No separate FEM was run for it.
- Raising the arms, touching, lying down and being upside down are not modelled.
- Large rotation jumps and impacts beyond running are not part of the checks in this package.
- Frame rate matters. Compared with 167 fps input, the tip range in running was 1 to 4% smaller at 60 fps and 4 to 12%
  smaller at 30 fps. Use 60 fps or more.
- The FEM used one adult body shape, one set of material values and a coarse mesh. People differ.

## Speed

Apple M2 (8 cores), macOS 27.2, rustc 1.92.0, Python 3.11.2, release builds, with other programs running.
[Conditions and how to measure](docs/RUST.md#7-speed)

| | NatuPy | NatuRust |
|---|---|---|
| One step, 400 mL `none`, 60 Hz | 663 µs | 2.95 µs from Rust (225 times faster); 5.33 µs with `step()` from Python |
| One person (two models) per frame, in the crowd | 1.36 ms | 6.19 µs (about 220 times faster) |
| People computed within one 60 fps frame (16.7 ms), no drawing | about 12 | about 2,560 on 1 thread; about 9,000 to 11,000 on 8 threads |
| Spreading one frame over 10,000 vertices, with rotation | | 108 µs |

The speed does not change the accuracy against FEM. Not included: new sizes, conditions or physics, more points in the
model (these need new FEM data), a GPU version, WebAssembly, and a C interface for engines such as Unity and Unreal.

## Paper

The derivation, the fitting procedure and the full validation are described in a three-page report, in English and in Japanese:

> るー, "Nonlinear Reduced-Order Fitting and Verification of FEM-Based Breast Surface Displacement for 3D Avatars",
> 29 December 2026. [English](paper/NatuPy_paper_en.pdf) · [Japanese](paper/NatuPy_paper_ja.pdf)

| In the paper | In NatuPy and NatuRust |
|---|---|
| individual formula (個別式) | `SwayModel` with the standard `softness=1`, `damping=1` |
| new / legacy running input | `validation/run_unseen.csv` / `run_fitted.csv` |
| first-eval; tuned; additional and previously evaluated (dance) | `unseen`; `fitted`; `development` in `validation/results.csv` |
| bare, bra, sports bra, bikini | `none`, `bra`, `sports`, `bikini` |

The interpolation between the nine sizes (`coeff_root`) in the paper is not part of NatuPy or NatuRust.

## Adults only

The model describes an adult body. The constructor requires `adult=True`; please attach it to adult characters only.
This is a request from the authors and not an extra condition on the license.

## Development

The Python reference, NatuPy, stays in `src/natupy/` as the standard of comparison.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install . './crates/naturust-py[numpy]' pytest mypy
python -m pytest tests
python -m pytest crates/naturust-py/tests
cargo test --locked --workspace
python tools/with_naturust.py validation/validate.py --check
```

The tests compare all 36 cases with the output of the original research code (agreement within 1e-6 mm). CI tests Linux
and Windows. macOS is not in CI for now (issue #34) and is checked by hand on an Apple M2.

## Credits and license

NatuPy, the model, its coefficients, the FEM data and the paper are the work of るー
([@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru) on X). NatuRust is a port of it.

[MIT](LICENSE), for the code, the coefficients and the FEM displacements.
Copyright (c) 2026 るー ([@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru) on X)

One validation motion is based on another MIT project: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
