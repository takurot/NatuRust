# Validation data / 検証データ

| File | Contents |
|---|---|
| `run_fitted.csv`, `run_unseen.csv`, `dance.csv` | thorax input: time (s), the nine drive values, arm swing |
| `dance_roles.csv` | whether each dance case was used for fitting |
| `fem/*.csv` | FEM displacement of the 19 points in running, mm |
| `fem/dance.zip` | the same for the dance: 36 files of plain numbers, no programs |
| `results.csv`, `tuning.csv` | output of `validate.py` and `tuning.py` |

`fem/dance.zip` is the only binary data file in this repository. Each `<volume>_<condition>.f32` in it holds 330 frames x
57 values (x, y, z of each point, in the column order of `fem/*.csv`) as little-endian 32-bit floats. `validate.py` reads
it directly. It is not installed with the package.

`fem/dance.zip` は、このリポジトリでただ1つのバイナリのデータです。ダンスのFEM結果（表面19点のずれ、mm）の数値だけが入っていて、
プログラムは入っていません。`validate.py` がそのまま読みます。`pip install` では入りません。

## Additional evaluation data

See the [realism data contract](../docs/REALISM_DATA.md) to register and verify
authorized numeric trajectories. The registry reports the historical FEM
archive and independent FEM and human evidence separately.
