# naturust (Python)

The NatuPy breast sway model for adult 3D characters, computed in Rust. A drop-in for `natupy`:
`import naturust as natupy` runs the same code with the same results (within 1e-9 mm), so the accuracy against FEM is
unchanged. It adds `SwayModel.run()`, which computes many frames at once from NumPy arrays, and `VertexMap`, which
spreads the displacement of the 19 points over mesh vertices.

- Experimental. The model was compared with FEM, not with measurements on people.
- Adult bodies only: `SwayModel` requires `adult=True`.

## Install

Install from PyPI with CPython 3.9 or later:

```bash
python -m pip install naturust
```

Use `python -m pip install 'naturust[numpy]'` for `SwayModel.run()` and `VertexMap`. Wheels are available for
Linux x86-64 (glibc 2.28 or later) and Windows x86-64. Building from the source distribution, including on macOS,
requires Rust 1.85 or later. To install from a clone with Rust:

```bash
pip install "./crates/naturust-py[numpy]"
```

Usage and measured speed: [docs/RUST.md](https://github.com/takurot/NatuRust/blob/main/docs/RUST.md). License: MIT.
