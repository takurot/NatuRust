use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const COLUMNS: &str = "t,fx,fy,fz,wx,wy,wz,ax,ay,az,p";
const POINTS: [&str; 19] = [
    "T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5", "N1", "N2", "N3", "N4",
    "N5", "B2", "B3",
];

fn run_unseen() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/run_unseen.csv")
}

fn run(args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_naturust"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stdin.take().unwrap();
    let input = stdin.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = pipe.write_all(&input);
    });
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    output
}

fn run_stdin(csv: &str) -> Output {
    run(&["-", "--volume", "400", "--adult"], csv.as_bytes())
}

fn stdout(output: &Output) -> &str {
    assert!(
        output.status.success(),
        "exit {:?}: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    std::str::from_utf8(&output.stdout).unwrap()
}

fn assert_fails(output: &Output, reason: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert!(output.stdout.is_empty(), "stdout: {:?}", output.stdout);
    assert!(
        stderr.starts_with("naturust: ") && stderr.contains(reason),
        "stderr {stderr:?} does not give the reason {reason:?}"
    );
}

fn assert_clap_error(output: &Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.starts_with("error: "),
        "not clap's format: {stderr:?}"
    );
}

/// The first `rows` data rows of run_unseen.csv, with its header.
fn sample(rows: usize) -> String {
    let text = fs::read_to_string(run_unseen()).unwrap();
    let lines: Vec<&str> = text.lines().take(rows + 1).collect();
    lines.join("\n") + "\n"
}

fn edit_row(csv: &str, row: usize, change: impl Fn(&str) -> String) -> String {
    csv.lines()
        .enumerate()
        .map(|(i, line)| if i == row { change(line) } else { line.to_string() } + "\n")
        .collect()
}

fn set_cell(csv: &str, row: usize, column: usize, value: &str) -> String {
    edit_row(csv, row, |line| {
        let mut cells: Vec<&str> = line.split(',').collect();
        cells[column] = value;
        cells.join(",")
    })
}

#[test]
fn writes_the_header_and_one_line_per_row() {
    let path = run_unseen();
    let output = run(&[path.to_str().unwrap(), "--volume", "400", "--adult"], b"");
    let text = stdout(&output);
    assert!(!text.contains('\r'));
    let lines: Vec<&str> = text.lines().collect();
    let header: Vec<String> = std::iter::once("t".to_string())
        .chain(
            POINTS
                .iter()
                .flat_map(|p| ["x", "y", "z"].map(|a| format!("{p}_{a}_mm"))),
        )
        .collect();
    assert_eq!(lines[0], header.join(","));
    assert_eq!(lines.len(), 112);
    assert_eq!(&lines[1][..2], "0,");
    assert!(lines[2].starts_with("0.00600600601,"), "{}", lines[2]);
    for line in &lines[1..] {
        let cells: Vec<&str> = line.split(',').collect();
        assert_eq!(cells.len(), 58);
        for cell in &cells[1..] {
            let (_, decimals) = cell.split_once('.').unwrap();
            assert_eq!(decimals.len(), 6, "{cell}");
            assert!(cell.parse::<f64>().unwrap().abs() < 300.0, "{cell}");
        }
    }
}

#[test]
fn stdout_and_an_output_file_hold_the_same_text() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.csv");
    let csv = sample(20);
    let to_file = run(
        &[
            "-",
            "--volume",
            "400",
            "--adult",
            "-o",
            out.to_str().unwrap(),
        ],
        csv.as_bytes(),
    );
    assert!(stdout(&to_file).is_empty());
    assert_eq!(fs::read_to_string(&out).unwrap(), stdout(&run_stdin(&csv)));
}

#[test]
fn accepts_a_bom_on_stdin_and_in_a_file() {
    let csv = sample(10);
    let plain = run_stdin(&csv);
    let want = stdout(&plain);
    assert_eq!(stdout(&run_stdin(&format!("\u{feff}{csv}"))), want);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.csv");
    fs::write(&path, format!("\u{feff}{csv}")).unwrap();
    let from_file = run(&[path.to_str().unwrap(), "--volume", "400", "--adult"], b"");
    assert_eq!(stdout(&from_file), want);
}

#[test]
fn strips_only_one_bom() {
    let csv = format!("\u{feff}\u{feff}{}", sample(5));
    assert_fails(&run_stdin(&csv), "missing t\n");
}

#[test]
fn ignores_empty_lines_extra_values_extra_columns_order_and_spaces() {
    let csv = sample(10);
    let want = stdout(&run_stdin(&csv)).to_string();

    let empty_lines = csv
        .replace('\n', "\n\n")
        .replacen(COLUMNS, &format!("\n{COLUMNS}"), 1);
    assert_eq!(stdout(&run_stdin(&empty_lines)), want);

    let long_row = edit_row(&csv, 3, |line| format!("{line},1,2,3"));
    assert_eq!(stdout(&run_stdin(&long_row)), want);

    let reordered: String = csv
        .lines()
        .map(|line| {
            let mut cells: Vec<&str> = line.split(',').collect();
            cells.reverse();
            let extra = if line.starts_with('t') { "note" } else { "x" };
            format!("{extra},{}\n", cells.join(","))
        })
        .collect();
    assert_eq!(stdout(&run_stdin(&reordered)), want);

    let spaced = edit_row(&csv, 2, |line| line.replace(',', " , "));
    assert_eq!(stdout(&run_stdin(&spaced)), want);

    let crlf = csv.replace('\n', "\r\n");
    assert_eq!(stdout(&run_stdin(&crlf)), want);
}

#[test]
fn rejects_a_short_row() {
    let csv = edit_row(&sample(10), 4, |line| {
        line.rsplit_once(',').unwrap().0.to_string()
    });
    assert_fails(&run_stdin(&csv), "row 4");
}

#[test]
fn rejects_a_t_that_does_not_increase() {
    let csv = sample(10);
    let third_t = csv.lines().nth(3).unwrap().split(',').next().unwrap();
    let repeated = set_cell(&csv, 4, 0, third_t);
    assert_fails(&run_stdin(&repeated), "row 4");
    assert_fails(&run_stdin(&repeated), "t must increase");
}

#[test]
fn rejects_nan_and_unparsable_values() {
    let csv = sample(10);
    assert_fails(&run_stdin(&set_cell(&csv, 5, 1, "nan")), "row 5");
    assert_fails(&run_stdin(&set_cell(&csv, 2, 2, "abc")), "abc");
    assert_fails(&run_stdin(&set_cell(&csv, 2, 3, "1_0")), "1_0");
}

#[test]
fn an_input_that_overflows_to_nan_is_a_computation_error() {
    assert_fails(&run_stdin(&set_cell(&sample(10), 3, 1, "1e200")), "row 3");
}

#[test]
fn rejects_a_dt_over_an_hour() {
    assert_fails(&run_stdin(&set_cell(&sample(4), 4, 0, "4000")), "row 4");
}

#[test]
fn rejects_missing_columns_and_fewer_than_two_rows() {
    let csv = sample(5).replacen(",p\n", ",q\n", 1);
    assert_fails(&run_stdin(&csv), "p");
    assert_fails(&run_stdin(&sample(1)), "two rows");
    assert_fails(&run_stdin(""), "missing t,");
}

#[test]
fn an_unopenable_input_or_output_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.csv");
    let output = run(
        &[missing.to_str().unwrap(), "--volume", "400", "--adult"],
        b"",
    );
    assert_fails(&output, "missing.csv");

    let out = dir.path().join("no/such/dir/out.csv");
    let output = run(
        &[
            "-",
            "--volume",
            "400",
            "--adult",
            "-o",
            out.to_str().unwrap(),
        ],
        sample(5).as_bytes(),
    );
    assert_fails(&output, "out.csv");
}

#[test]
fn a_failed_run_leaves_the_output_file_alone() {
    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("existing.csv");
    fs::write(&existing, "keep me\n").unwrap();
    let absent = dir.path().join("absent.csv");
    let bad = sample(1);
    for out in [&existing, &absent] {
        let output = run(
            &[
                "-",
                "--volume",
                "400",
                "--adult",
                "-o",
                out.to_str().unwrap(),
            ],
            bad.as_bytes(),
        );
        assert_fails(&output, "two rows");
    }
    assert_eq!(fs::read_to_string(&existing).unwrap(), "keep me\n");
    assert!(!absent.exists());
}

/// 5,000 rows: far more output than a pipe buffers.
fn long_input() -> String {
    let rows = sample(1);
    let mut lines = rows.lines();
    let mut csv = lines.next().unwrap().to_string() + "\n";
    let template = lines.next().unwrap().split_once(',').unwrap().1;
    for i in 0..5000 {
        csv += &format!("{},{template}\n", i as f64 / 100.0);
    }
    csv
}

#[test]
fn a_closed_pipe_ends_the_run_without_a_panic() {
    let csv = long_input();
    let mut child = Command::new(env!("CARGO_BIN_EXE_naturust"))
        .args(["-", "--volume", "400", "--adult"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let _ = child.stdin.take().unwrap().write_all(csv.as_bytes());
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.is_empty(), "stderr: {stderr}");
}

#[test]
fn requires_adult() {
    let output = run(&["-", "--volume", "400"], sample(5).as_bytes());
    assert_fails(&output, "--adult");
}

#[test]
fn rejects_unknown_volumes_and_out_of_range_tuning() {
    let csv = sample(5);
    assert_fails(
        &run(&["-", "--volume", "450", "--adult"], csv.as_bytes()),
        "450",
    );
    for (flag, value) in [
        ("--softness", "2.5"),
        ("--damping", "0.1"),
        ("--softness", "nan"),
    ] {
        let output = run(
            &["-", "--volume", "400", "--adult", flag, value],
            csv.as_bytes(),
        );
        assert_fails(&output, &flag[2..]);
    }
}

#[test]
fn rejects_abbreviations_underscores_and_non_english_conditions() {
    let csv = sample(5);
    for args in [
        &["-", "--vol", "400", "--adult"][..],
        &["-", "--volume", "400", "--adu"],
        &["-", "--volume", "4_00", "--adult"],
        &["-", "--volume", "400", "--adult", "--softness", "1_0"],
        &["-", "--volume", "400", "--adult", "--condition", "ブラ"],
        &["-", "--volume", "400", "--adult", "--side", "left"],
    ] {
        assert_clap_error(&run(args, csv.as_bytes()));
    }
}

#[test]
fn the_right_side_mirrors_x() {
    let csv = sample(10);
    let left = run(&["-", "--volume", "400", "--adult"], csv.as_bytes());
    let right = run(
        &["-", "--volume", "400", "--adult", "--side", "R"],
        csv.as_bytes(),
    );
    assert_ne!(stdout(&left), stdout(&right));
}

#[cfg(unix)]
#[test]
fn a_closed_pipe_named_by_path_also_ends_the_run_quietly() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_naturust"))
        .args(["-", "--volume", "400", "--adult", "-o", "/dev/stdout"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let _ = child
        .stdin
        .take()
        .unwrap()
        .write_all(long_input().as_bytes());
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.is_empty(), "stderr: {stderr}");
}

#[test]
fn experimental_v2_is_an_explicit_model_choice() {
    let csv = sample(35);
    let bytes = csv.as_bytes();
    let options = ["-", "--volume", "400", "--adult"];
    let original = run(&options, bytes);
    let explicit = run(&["-", "--volume", "400", "--adult", "--model", "v1"], bytes);
    let trial = run(
        &[
            "-",
            "--volume",
            "400",
            "--adult",
            "--model",
            "experimental-v2",
        ],
        bytes,
    );
    let trial = stdout(&trial);
    assert_eq!(stdout(&original), stdout(&explicit));
    assert_eq!(trial.lines().count(), 36);
    assert_eq!(trial.lines().next(), stdout(&original).lines().next());
    assert_ne!(trial, stdout(&original));

    let missing_adult = run(
        &["-", "--volume", "400", "--model", "experimental-v2"],
        bytes,
    );
    assert_fails(&missing_adult, "pass --adult to confirm");
}

#[test]
fn experimental_v2_accepts_csv_intervals_at_ten_hertz() {
    let options = [
        "-",
        "--volume",
        "400",
        "--adult",
        "--model",
        "experimental-v2",
    ];
    for offset in [0.0, 1_700_000_000.0] {
        let csv = (0..9).fold(sample(9), |csv, i| {
            set_cell(&csv, i + 1, 0, &format!("{:.1}", offset + i as f64 / 10.0))
        });
        assert_eq!(stdout(&run(&options, csv.as_bytes())).lines().count(), 10);
        let too_long = set_cell(&csv, 9, 0, &format!("{:.6}", offset + 0.800001));
        assert_fails(&run(&options, too_long.as_bytes()), "0.1");
    }
}
