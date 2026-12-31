use naturust::{
    drive_from_timed_poses, CausalDriveFilter, Condition, MotionLimits, Options, Point, PoseSample,
    SwayModel, Volume,
};

fn main() -> Result<(), naturust::Error> {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let samples = [0.0, 0.018, 0.034, 0.049, 0.073, 0.097].map(|time_s| PoseSample {
        time_s,
        position_m: [0.0, 1.2 + 0.3 * time_s * time_s, 0.0],
        rotation: identity,
    });
    let limits = MotionLimits::default();
    let frames = drive_from_timed_poses(&samples, 60.0, None, None, limits)?;
    let mut model = SwayModel::new(Volume::Ml400, Condition::None, true, Options::default())?;
    for frame in frames {
        let displacement = model.step(1.0 / 60.0, &frame.drive, 0.0)?;
        println!(
            "offline {:.6} s N3 {:?} m",
            frame.time_s,
            displacement[Point::N3]
        );
    }

    let mut stream = CausalDriveFilter::new(Some(8.0), limits)?;
    model.reset();
    let mut last = None;
    for sample in samples {
        if let Some(frame) = stream.push(sample)? {
            // The first model call establishes the initial drive without advancing the model.
            let dt = last.map_or(1.0 / 60.0, |t| frame.time_s - t);
            let displacement = model.step(dt, &frame.drive, 0.0)?;
            println!(
                "causal {:.6} s N3 {:?} m",
                frame.time_s,
                displacement[Point::N3]
            );
            last = Some(frame.time_s);
        }
    }
    Ok(())
}
