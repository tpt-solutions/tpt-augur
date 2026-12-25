# tpt-augur-tpt

Hardware-target dispatch and TPTIR handoff for the
[Augur](https://github.com/tpt-solutions/tpt-augur) probabilistic programming
language, bridging to `tpt-gpu`.

## What it provides

- **Hardware targets**: `HardwareTarget` covers NVIDIA, AMD, Apple Silicon and CPU.
  `select_hardware_target` resolves a requested target, and `handoff_model` lowers a
  model to Augur TPTIR tagged with that target.
- **TPTIR validation**: `validate_tptir` runs the structural checks that the
  tpt-gpu TPTIR consumer expects.
- **Throughput measurement**: `benchmark_throughput` reports sampling throughput
  for a target. Only the CPU path is measured here; GPU dispatch is handled by
  tpt-gpu.
- **NVIDIA kernel**: `kernels/mh_normal.cu` (with the compiled `mh_normal.ptx`)
  is a fixed Metropolis–Hastings kernel for a Normal target. It is not general
  code generation from Augur models.

## Benchmark

```sh
cargo run --release -p tpt-augur-tpt --example mh_benchmark
```

Results and caveats are in [BENCHMARKS.md](../../BENCHMARKS.md).

Part of the Augur workspace — see the
[main repository](https://github.com/tpt-solutions/tpt-augur) for the language
overview and other crates (`tpt-augur-frontend`, `tpt-augur-ir`, `tpt-augur-mlir`,
`tpt-augur-runtime`).

## License

MIT OR Apache-2.0
