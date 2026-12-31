# naturust-cli

The command-line program `naturust`: reads thorax motion from a CSV and writes the displacement of the 19 points of
the NatuPy model, computed by the [naturust](https://github.com/takurot/NatuRust/blob/main/crates/naturust/README.md) library. It reads and writes the same CSV
as `python -m natupy`.

```bash
cargo build --release -p naturust-cli
target/release/naturust validation/run_unseen.csv --volume 400 --condition bra --adult -o out.csv
```

- Use `--model experimental-v2` to export the V2 prototype without learned history.
  See the [V2 evaluation](https://github.com/takurot/NatuRust/blob/main/docs/REALISM_V2.md).
- `--adult` is required: the model is for adult bodies only.
- Errors print `naturust: <reason>` and exit with code 2.
- Experimental. The model was compared with FEM, not with measurements on people.
- Not published on crates.io. Build it from a clone of the repository, or install it with
  `cargo install --path crates/naturust-cli`.

Details: [docs/RUST.md](https://github.com/takurot/NatuRust/blob/main/docs/RUST.md#5-command-line). License: MIT.
