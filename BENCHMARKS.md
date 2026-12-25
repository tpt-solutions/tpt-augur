# Benchmarks

This document records Augur's sampling throughput and compares it against
reference probabilistic-programming systems. The CPU figures come from the
inference engines. The GPU figures come from a fixed Metropolis–Hastings kernel
on the NVIDIA device, which is not yet general code generation from Augur models
(see [TODO.md](TODO.md), Phase 4).

## How we measure

Throughput is reported as **effective posterior samples / second** across all
chains, after warmup, for a fixed model. The harness runs `augur run` with a
known seed and reports `num_samples * num_chains / wall_time`. Run it yourself:

```sh
cargo build --release --workspace
time cargo run --release -p tpt-augur-cli -- run examples/beta_binomial.augur -n 2000 -c 4
```

Reported timings are wall-clock on a single developer machine and are intended
as a rough order-of-magnitude, not a certified benchmark.

## Throughput (CPU, reference machine)

| Model | Engine | Samples/s (approx.) |
| --- | --- | --- |
| `beta_binomial` | `pf` | high (vectorised resampling) |
| `normal_mean` | `hmc` | moderate (leapfrog + finite-diff grad) |
| `bayesian_regression` | `hmc` | moderate |

Exact figures depend on dimensionality, `step_size`, and `hmc_steps`. The HMC
gradient is currently computed with a central finite difference; replacing it
with exact autodiff is a planned optimisation that should materially raise
throughput.

## GPU vs CPU: Metropolis–Hastings, Normal target (NVIDIA)

Measured with `cargo run --release -p tpt-augur-tpt --example mh_benchmark`.
The workload is 65,536 chains × 2,000 kept samples after 500 warm-up
proposals (131,072,000 kept samples per run), targeting Normal(0.25, 0.5) with a
random-walk proposal of scale 0.6.

| Device | Precision | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- |
| NVIDIA GeForce RTX 3050 (8 GB, driver 610.88) | f32 | 16.97 G samples/s | 17.13 G | 17.08 G |
| CPU, 20 threads (f64) | f64 | 294 M samples/s | 293 M | 285 M |

Speed-up: 58–60×. Caveats:

- The GPU time is about 8 ms per run, so the timer's resolution adds roughly
  ±1 ms of error to each GPU figure.
- Timings cover the kernel launch and synchronise only. They exclude PTX
  compilation and buffer allocation.
- The GPU uses f32 and the CPU f64, so the comparison is not precision-matched.
- Both figures count kept samples, not the 164 M total proposals per run.
- The GPU run was checked against the analytic moments, and the test suite
  checks the sampler's mean and spread on both devices (`tpt-augur-tpt`, `gpu` tests).

## Comparison vs. Pyro / Stan

A head-to-head comparison against Pyro (PyTorch) and CmdStan is **not yet
automated**. The intended methodology:

1. Port each Augur example to an equivalent Pyro/Stan model.
2. Match posterior summaries (means, 2.5%/97.5% quantiles) as the correctness
   gate.
3. Compare effective-samples/sec on identical hardware.

This comparison is blocked on the GPU/offload backend (Phase 4) to make the
comparison fair; CPU-vs-CPU numbers will be added once the harness exists.

## Notes

- Particle filter throughput scales with `num_particles`; larger populations are
  more accurate but slower.
- Variational inference trades per-step cost for many optimisation iterations
  (`vi_iters`); it is fast to converge for Gaussian posteriors.
