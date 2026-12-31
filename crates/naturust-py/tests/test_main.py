"""python -m naturust: the port of natupy's __main__.py (SPEC 6.1)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

import natupy.__main__ as reference
import naturust.__main__ as ours

ROOT = Path(__file__).resolve().parents[3]
VALIDATION = ROOT / "validation"


def test_exports_columns_and_main():
    assert ours.COLUMNS == reference.COLUMNS
    assert callable(ours.main)


@pytest.mark.parametrize("source,options", [
    ("run_unseen.csv", ["--volume", "400", "--condition", "bra"]),
    ("run_unseen.csv", ["--volume", "743.54", "--side", "R", "--softness", "1.5", "--damping", "0.5"]),
    ("dance.csv", ["--volume", "984.55", "--condition", "bikini"]),
    ("dance.csv", ["--vol", "1_00", "--condition", "sports"]),
])
def test_output_is_byte_identical_to_natupy(tmp_path, source, options):
    for module, name in [(reference, "expected.csv"), (ours, "got.csv")]:
        module.main([str(VALIDATION / source), *options, "--adult", "-o", str(tmp_path / name)])
    assert (tmp_path / "got.csv").read_bytes() == (tmp_path / "expected.csv").read_bytes()


@pytest.mark.parametrize("options", [
    ["--volume", "400"],
    ["--volume", "401", "--adult"],
    ["--volume", "400", "--adult", "--softness", "3"],
    ["--volume", "400", "--adult", "--condition", "nope"],
])
def test_errors_exit_2_naming_naturust(tmp_path, capsys, options):
    with pytest.raises(SystemExit) as e:
        reference.main([str(VALIDATION / "dance.csv"), *options])
    expected = capsys.readouterr().err
    with pytest.raises(SystemExit) as f:
        ours.main([str(VALIDATION / "dance.csv"), *options])
    got = capsys.readouterr().err
    assert e.value.code == f.value.code == 2
    # argparse indents the usage by the length of the program name, so compare the message line.
    assert got.splitlines()[-1] == expected.splitlines()[-1].replace("natupy", "naturust")


def test_non_finite_result_exits_2_and_writes_nothing(tmp_path, capsys):
    source, out = tmp_path / "in.csv", tmp_path / "out.csv"
    rows = [",".join(ours.COLUMNS)] + [",".join([str(i / 60)] + ["1e200"] * 9 + ["0"]) for i in range(5)]
    source.write_text("\n".join(rows) + "\n")
    with pytest.raises(SystemExit) as e:
        ours.main([str(source), "--volume", "400", "--adult", "-o", str(out)])
    assert e.value.code == 2
    assert re.fullmatch(r"naturust: row \d+: the result is not finite\n", capsys.readouterr().err)
    assert not out.exists()


def test_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "naturust", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.startswith("usage: naturust ")


def test_experimental_v2_cli_matches_explicit_python_model(tmp_path):
    import csv

    from naturust import POINTS, BiomechanicsV2

    drive = VALIDATION / "run_unseen.csv"
    out = tmp_path / "v2.csv"
    ours.main([str(drive), "--volume", "400", "--adult", "--model", "experimental-v2", "-o", str(out)])
    with drive.open() as stream:
        rows = [[float(row[key]) for key in ours.COLUMNS] for row in csv.DictReader(stream)]
    with out.open() as stream:
        got = list(csv.reader(stream))[1:]
    assert len(got) == len(rows)
    model = BiomechanicsV2(400, "none", adult=True)
    for index, (time_s, *values, arm) in enumerate(rows):
        dt = time_s - rows[index - 1][0] if index else rows[1][0] - time_s
        points = model.step(dt, values, arm)
        assert got[index][1:] == [f"{value * 1000:.6f}" for point in POINTS for value in points[point]]


@pytest.mark.parametrize("offset", [0.0, 1_700_000_000.0])
def test_experimental_v2_accepts_csv_intervals_at_ten_hertz(tmp_path, capsys, offset):
    source = tmp_path / "10hz.csv"
    output = tmp_path / "v2.csv"
    options = [str(source), "--volume", "400", "--adult", "--model", "experimental-v2", "-o", str(output)]
    rest = ",0,-9.81,0,0,0,0,0,0,0,0"
    rows = [",".join(ours.COLUMNS)] + [f"{offset + i / 10:.1f}{rest}" for i in range(9)]
    source.write_text("\n".join(rows) + "\n")
    ours.main(options)
    assert len(output.read_text().splitlines()) == 10
    output.unlink()

    rows[-1] = f"{offset + 0.800001:.6f}{rest}"
    source.write_text("\n".join(rows) + "\n")
    with pytest.raises(SystemExit) as exc:
        ours.main(options)
    assert exc.value.code == 2
    assert "0.1" in capsys.readouterr().err
    assert not output.exists()
