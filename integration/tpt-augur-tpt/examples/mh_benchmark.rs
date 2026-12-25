//! Measure Metropolis–Hastings sampling throughput on the NVIDIA GPU and on the CPU, for the same
//! Normal target and the same number of chains and steps.
//!
//! Run with: `cargo run --release -p tpt-augur-tpt --example mh_benchmark`

use tpt_augur_tpt::gpu::{benchmark_normal_mh, McmcConfig};

fn main() {
    let cpu_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cfg = McmcConfig {
        mu: 0.25,
        sigma: 0.5,
        step: 0.6,
        seed: 2026,
        warmup: 500,
        steps: 2000,
        chains: 65_536,
    };
    match benchmark_normal_mh(&cfg, 0, cpu_threads) {
        Ok((gpu, cpu)) => {
            for report in [&gpu, &cpu] {
                println!(
                    "{:<8} {:>12} samples in {:>8.3} s  => {:>14.0} samples/s",
                    report.hardware.as_str(),
                    report.total_samples,
                    report.elapsed_secs,
                    report.samples_per_sec
                );
            }
            println!(
                "speed-up (GPU / CPU, {cpu_threads} threads): {:.1}x",
                gpu.samples_per_sec / cpu.samples_per_sec
            );
        }
        Err(e) => println!("GPU benchmark not run: {e}"),
    }
}
