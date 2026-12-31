mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{cases, left, right, synthetic, DT};
use naturust::{BiomechanicsV2, Condition, Drive, Options, Points, V2Config, Volume};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

const FRAMES: usize = 1000;

#[test]
fn step_and_run_do_not_allocate() {
    let (drives, arms): (Vec<Drive>, Vec<f64>) =
        (0..FRAMES).map(|i| synthetic(i as f64 * DT)).unzip();
    let mut out = vec![Points::default(); FRAMES];
    for (volume, condition) in cases() {
        for mut model in [left(volume, condition), right(volume, condition)] {
            let side = model.side();
            let n = allocations_during(|| {
                for (drive, arm) in drives.iter().zip(&arms) {
                    model.step(DT, drive, *arm).unwrap();
                }
            });
            assert_eq!(n, 0, "step {volume:?} {condition:?} {side:?}");

            model.reset();
            let n = allocations_during(|| model.run(DT, &drives, &arms, &mut out).unwrap());
            assert_eq!(n, 0, "run {volume:?} {condition:?} {side:?}");
            assert!(out[FRAMES - 1] != Points::default());
        }
    }
}

#[test]
fn v2_step_and_run_do_not_allocate() {
    let (drives, arms): (Vec<Drive>, Vec<f64>) =
        (0..FRAMES).map(|i| synthetic(i as f64 * DT)).unzip();
    let mut out = vec![Points::default(); FRAMES];
    for config in [
        V2Config::NoHistory,
        V2Config::Maxwell {
            relaxation_seconds: 0.04,
            stiffness_fraction: 0.25,
        },
    ] {
        let mut model = BiomechanicsV2::with_config(
            Volume::Ml400,
            Condition::Bra,
            true,
            Options::default(),
            config,
        )
        .unwrap();
        let steps = allocations_during(|| {
            for (drive, arm) in drives.iter().zip(&arms) {
                model.step(DT, drive, *arm).unwrap();
            }
        });
        model.reset();
        let batch = allocations_during(|| model.run(DT, &drives, &arms, &mut out).unwrap());
        assert_eq!((steps, batch), (0, 0), "{config:?}");
        assert_ne!(out[FRAMES - 1], Points::default());
    }
}
