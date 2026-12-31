"""Feed experimental timestamped motion into the Rust model from Python."""

from naturust import CausalDriveFilter, SwayModel, drive_from_timed_poses

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
times = [0, 0.018, 0.034, 0.049, 0.073, 0.097]
positions = [(0, 1.2 + 0.3 * t**2, 0) for t in times]
rotations = [IDENTITY] * len(times)

model = SwayModel(400, "none", adult=True)
clock, drives = drive_from_timed_poses(times, positions, rotations, 60)
for t, drive in zip(clock, drives):
    print(f"offline {t:.6f} s N3 {model.step(1 / 60, drive)['N3']} m")

stream = CausalDriveFilter(cutoff_hz=8)
model.reset()
last = None
for t, position, rotation in zip(times, positions, rotations):
    output = stream.push(t, position, rotation)
    if output is not None:
        t, drive = output
        dt = 1 / 60 if last is None else t - last
        print(f"causal {t:.6f} s N3 {model.step(dt, drive)['N3']} m")
        last = t
