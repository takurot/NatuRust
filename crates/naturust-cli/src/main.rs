//! `naturust`: a CSV of thorax input to a CSV of displacements in millimetres.

mod g9;
mod input;

use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use naturust::{
    BiomechanicsV2, Condition, Drive, Error, Options, Point, Points, Side, SwayModel, Volume,
};

#[derive(Parser)]
#[command(name = "naturust", version, about)]
struct Args {
    /// CSV with the header t,fx,fy,fz,wx,wy,wz,ax,ay,az,p (use - for stdin)
    input: PathBuf,
    /// Output CSV (use - for stdout)
    #[arg(short, long, default_value = "-")]
    output: PathBuf,
    /// mL of one breast: 100, 200, 300, 400, 534.21, 635.07, 743.54, 859.93 or 984.55
    #[arg(long, allow_negative_numbers = true)]
    volume: f64,
    #[arg(long, value_enum, default_value_t = ConditionArg::None)]
    condition: ConditionArg,
    #[arg(long, value_enum, default_value_t = SideArg::L)]
    side: SideArg,
    /// 1 (standard) to 2: larger = stronger sway
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    softness: f64,
    /// 1 (standard) down to 0.25: smaller = longer sway
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    damping: f64,
    /// Choose V1 or experimental V2 without learned history.
    #[arg(long, value_enum, default_value_t = ModelArg::V1)]
    model: ModelArg,
    /// Required: confirms that the body is an adult
    #[arg(long)]
    adult: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum ConditionArg {
    None,
    Bra,
    Sports,
    Bikini,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModelArg {
    V1,
    ExperimentalV2,
}

#[derive(Clone, Copy, ValueEnum)]
enum SideArg {
    #[value(name = "L")]
    L,
    #[value(name = "R")]
    R,
}

enum Failure {
    Message(String),
    /// The reader of standard output went away; there is nobody left to tell.
    ClosedPipe,
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Failure::Message(message)
    }
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) | Err(Failure::ClosedPipe) => ExitCode::SUCCESS,
        Err(Failure::Message(message)) => {
            let _ = writeln!(io::stderr(), "naturust: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &Args) -> Result<(), Failure> {
    let (volume, condition, options) = model_options(args).map_err(model_error)?;
    match args.model {
        ModelArg::V1 => {
            let mut model =
                SwayModel::new(volume, condition, args.adult, options).map_err(model_error)?;
            run_steps(args, |dt, drive, arm| model.step(dt, drive, arm))
        }
        ModelArg::ExperimentalV2 => {
            let mut model =
                BiomechanicsV2::new(volume, condition, args.adult, options).map_err(model_error)?;
            run_steps(args, |dt, drive, arm| model.step(dt, drive, arm))
        }
    }
}

fn model_error(error: Error) -> Failure {
    match error {
        Error::NotAdult => "this model is for adult bodies only; pass --adult to confirm".into(),
        error => error.to_string(),
    }
    .into()
}

fn run_steps(
    args: &Args,
    step: impl FnMut(f64, &Drive, f64) -> Result<Points, Error>,
) -> Result<(), Failure> {
    let rows = input::read(&args.input)?;
    let text = render(&rows, args.model, step)?;
    write_output(&args.output, text.as_bytes())
}

fn model_options(args: &Args) -> Result<(Volume, Condition, Options), Error> {
    let condition = match args.condition {
        ConditionArg::None => Condition::None,
        ConditionArg::Bra => Condition::Bra,
        ConditionArg::Sports => Condition::Sports,
        ConditionArg::Bikini => Condition::Bikini,
    };
    let side = match args.side {
        SideArg::L => Side::Left,
        SideArg::R => Side::Right,
    };
    let options = Options {
        side,
        softness: args.softness,
        damping: args.damping,
    };
    Ok((Volume::try_from(args.volume)?, condition, options))
}

fn render(
    rows: &[input::Row],
    model: ModelArg,
    mut step: impl FnMut(f64, &Drive, f64) -> Result<Points, Error>,
) -> Result<String, String> {
    let mut text = String::from("t");
    for point in Point::ALL {
        for axis in ["x", "y", "z"] {
            write!(text, ",{}_{axis}_mm", point.name()).expect("writing to a String");
        }
    }
    text.push('\n');
    for (i, row) in rows.iter().enumerate() {
        let (start, end) = if i == 0 {
            (row.t, rows[1].t)
        } else {
            (rows[i - 1].t, row.t)
        };
        let dt = step_seconds(start, end, model);
        let moved = step(dt, &row.drive, row.arm).map_err(|e| format!("row {}: {e}", i + 1))?;
        if moved
            .iter()
            .flat_map(|(_, xyz)| xyz)
            .any(|x| !x.is_finite())
        {
            return Err(format!("row {}: the result is not finite", i + 1));
        }
        text.push_str(&g9::format_g9(row.t));
        for x in moved.iter().flat_map(|(_, xyz)| xyz) {
            write!(text, ",{:.6}", 1000.0 * x).expect("writing to a String");
        }
        text.push('\n');
    }
    Ok(text)
}

fn step_seconds(start: f64, end: f64, model: ModelArg) -> f64 {
    const EXPERIMENTAL_MAX_STEP_S: f64 = 0.1;
    const MAX_TIMESTAMP_ROUNDOFF_S: f64 = 1e-6;
    let dt = end - start;
    if matches!(model, ModelArg::V1) || dt <= EXPERIMENTAL_MAX_STEP_S {
        return dt;
    }
    let scale = start.abs().max(end.abs()).max(EXPERIMENTAL_MAX_STEP_S);
    let roundoff = (scale * f64::EPSILON).min(MAX_TIMESTAMP_ROUNDOFF_S);
    if dt - EXPERIMENTAL_MAX_STEP_S <= roundoff {
        EXPERIMENTAL_MAX_STEP_S
    } else {
        dt
    }
}

fn write_output(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    let (result, name) = if path.as_os_str() == "-" {
        let mut stdout = io::stdout().lock();
        let result = stdout.write_all(bytes).and_then(|()| stdout.flush());
        (result, "standard output".to_string())
    } else {
        let mut file =
            File::create(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let result = file.write_all(bytes).and_then(|()| file.flush());
        (result, path.display().to_string())
    };
    result.map_err(|e| match e.kind() {
        io::ErrorKind::BrokenPipe => Failure::ClosedPipe,
        _ => Failure::Message(format!("cannot write {name}: {e}")),
    })
}
