use std::hint::black_box;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;
use std::time::Instant;

use naturust::{
    AdvancedMeshOptions, MeshTracker, MeshTrackingStatus, Point, Points, VertexMap,
    VertexMapAdvanced, VertexMapOptions,
};

const WIDTH: usize = 100;
const PREP_SAMPLES: usize = 10;
const FRAME_SAMPLES: usize = 50;

fn micros<T>(clock: &mut Vec<f64>, action: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = action();
    clock.push(start.elapsed().as_secs_f64() * 1e6);
    result
}

fn report(mode: &str, stage: &str, times: &mut [f64]) {
    times.sort_unstable_by(f64::total_cmp);
    let n = times.len();
    let median = (times[(n - 1) / 2] + times[n / 2]) / 2.0;
    let p95 = times[(95 * n).div_ceil(100) - 1];
    println!(
        "{mode},{stage},{n},{median:.2},{p95:.2},{:.2},{:.2}",
        times[0],
        times[n - 1]
    );
}

fn main() {
    let rest: Vec<_> = (0..WIDTH * WIDTH)
        .map(|i| [0.002 * (i % WIDTH) as f64, 0.002 * (i / WIDTH) as f64, 0.0])
        .collect();
    let triangles: Vec<_> = (0..WIDTH - 1)
        .flat_map(|y| {
            (0..WIDTH - 1).flat_map(move |x| {
                let a = WIDTH * y + x;
                [[a, a + 1, a + WIDTH + 1], [a, a + WIDTH + 1, a + WIDTH]]
            })
        })
        .collect();
    let fixed: Vec<_> = (0..rest.len()).map(|i| i % WIDTH == 0).collect();
    let landmarks = std::array::from_fn(|i| WIDTH * (15 + 16 * (i / 5)) + 15 + 16 * (i % 5));
    let point_rest = Points::from(landmarks.map(|i| rest[i]));
    let gaussian = || {
        VertexMap::new(
            black_box(&rest),
            point_rest[Point::N3],
            &point_rest,
            VertexMapOptions::default(),
        )
        .expect("V1 grid")
    };
    let advanced = || {
        VertexMapAdvanced::new(
            black_box(&rest),
            &triangles,
            &fixed,
            landmarks,
            AdvancedMeshOptions::default(),
        )
        .expect("advanced grid")
    };

    let v1 = gaussian();
    let constrained = Arc::new(advanced());
    let [mut v1_prep, mut advanced_prep, mut v1_frame, mut advanced_frame] =
        std::array::from_fn(|_| Vec::new());
    for _ in 0..PREP_SAMPLES {
        black_box(micros(&mut v1_prep, gaussian));
        black_box(micros(&mut advanced_prep, advanced));
    }
    let mut output = vec![[0.0; 3]; rest.len()];
    let mut check = 0.0;
    for frame in 0..FRAME_SAMPLES {
        let z = 0.0004 + 0.0001 * (frame as f64).sin();
        let displacement = Points::from([[0.0, 0.0, z]; 19]);
        micros(&mut v1_frame, || {
            v1.apply(black_box(&displacement), None, &mut output)
        })
        .expect("successful V1 frame");
        let accepted = micros(&mut advanced_frame, || {
            constrained.apply(black_box(&displacement))
        })
        .expect("constraints satisfied");
        assert_eq!(accepted.positions.len(), rest.len());
        assert_eq!(accepted.normals.len(), rest.len());
        assert_eq!(accepted.positions[landmarks[4]][2], z);
        assert_eq!(accepted.positions[WIDTH], rest[WIDTH]);
        assert_eq!(accepted.diagnostics.self_intersections, Some(0));
        let gaussian_z = black_box(output[landmarks[4]][2]);
        assert!(gaussian_z > 0.0);
        check += black_box(accepted.positions[landmarks[4]][2]) + gaussian_z;
    }
    assert!(check.is_finite() && check > 0.0);
    let mut tracked_prep = Vec::new();
    let mut tracked_frame = Vec::new();
    let mut tracked_fallback = Vec::new();
    for _ in 0..PREP_SAMPLES {
        black_box(micros(&mut tracked_prep, || {
            MeshTracker::new(Arc::clone(&constrained), Some(0.06)).expect("tracker")
        }));
    }
    let mut tracker = MeshTracker::new(Arc::clone(&constrained), Some(0.06)).expect("tracker");
    let mut partial = 0;
    for frame in 0..FRAME_SAMPLES {
        tracker.reset();
        let displacement = Points::from([[0.0, 0.0, 0.0004 + 0.0001 * (frame as f64).sin()]; 19]);
        let exact = micros(&mut tracked_frame, || {
            tracker.step(black_box(&displacement))
        })
        .expect("tracked normal frame");
        assert_eq!(exact.status, MeshTrackingStatus::Exact);
        let mut infeasible = [[0.0, 0.0, 0.0004]; 19];
        infeasible[0][0] = 0.20;
        let requested = Points::from(infeasible);
        let fallback = micros(&mut tracked_fallback, || {
            tracker.step(black_box(&requested))
        })
        .expect("tracked fallback frame");
        assert_ne!(fallback.status, MeshTrackingStatus::Exact);
        assert_eq!(fallback.frame.diagnostics.self_intersections, Some(0));
        partial += usize::from(fallback.status == MeshTrackingStatus::Partial);
    }

    let v1_bytes = size_of_val(&v1)
        + (v1.len() + 1) * size_of::<usize>()
        + (0..v1.len()).map(|i| v1.weights(i).count()).sum::<usize>() * size_of::<(Point, f64)>();
    println!(
        "vertices={} triangles={} failures=0",
        rest.len(),
        triangles.len()
    );
    println!("mode,stage,samples,median_us,p95_us,min_us,max_us");
    report("v1", "preprocess", &mut v1_prep);
    report("advanced", "preprocess", &mut advanced_prep);
    report("v1", "frame", &mut v1_frame);
    report("advanced", "frame", &mut advanced_frame);
    report("tracked", "preprocess", &mut tracked_prep);
    report("tracked", "frame", &mut tracked_frame);
    report("tracked", "fallback", &mut tracked_fallback);
    println!(
        "tracked_partial={partial} tracked_held={}",
        FRAME_SAMPLES - partial
    );
    println!(
        "v1_map_bytes={v1_bytes} advanced_map_bytes={}",
        constrained.storage_bytes()
    );
    println!(
        "v1_output_bytes={} advanced_output_bytes={}",
        size_of_val(output.as_slice()),
        2 * size_of_val(output.as_slice())
    );
}
