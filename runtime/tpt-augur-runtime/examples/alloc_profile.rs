//! Count heap allocations made by the sampler hot path, per iteration.
//!
//! Run with: `cargo run --release -p tpt-augur-runtime --example alloc_profile`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use tpt_augur_frontend::parse;
use tpt_augur_ir::lower;
use tpt_augur_runtime::{engine::InferOptions, hmc, mh};

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every call unchanged to the system allocator; only adds a counter increment.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn main() {
    let src = "let mu ~ Normal(0, 1)\nlet sigma ~ Normal(0, 1)\nobserve Normal(mu, 1) = 0.5";
    let parsed = parse(src);
    let model = lower(&parsed.program).model;
    let iters = 20_000usize;
    let opts = InferOptions {
        num_warmup: 0,
        num_samples: iters,
        ..InferOptions::default()
    };
    type Engine = fn(&tpt_augur_ir::Model, &InferOptions, usize, &mut Vec<Vec<f64>>);
    let engines: [(&str, Engine); 2] = [("MH", mh::run), ("HMC", hmc::run)];
    for (name, run) in engines {
        let mut out = Vec::with_capacity(iters);
        let before = ALLOCS.load(Ordering::Relaxed);
        run(&model, &opts, 0, &mut out);
        let after = ALLOCS.load(Ordering::Relaxed);
        let per_iter = (after - before) as f64 / iters as f64;
        println!(
            "{name}: {iters} iterations, {} allocations, {per_iter:.2} per iteration (kept {})",
            after - before,
            out.len()
        );
    }
}
