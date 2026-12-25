# Changelog

All notable changes to this project are documented in this file. The format is
loosely based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- `tpt-augur-intel` crate: backend-independent inference and decision API
  (`InferenceBackend`, `DecisionBackend`, validated decisions with a deterministic
  `Policy`, decision graphs, cascades, pools, caches, and conformance suites).
- NVIDIA Metropolis–Hastings kernel and a GPU vs CPU throughput benchmark
  (`cargo run --release -p tpt-augur-tpt --example mh_benchmark`).
- Language server with diagnostics, hover documentation, and the
  `augur/inferenceGraph` request; VS Code extension and Neovim setup.
- MLIR codegen and TPTIR lowering (`tpt-augur-mlir`), with `augur build`.
- Local package registry: `augur publish` and `augur install`.
- Integration crates for TPT Keystone DB, Locus, and tpt-gpu handoff.
- Test suites for the LSP, runtime, stdlib, and CLI.

### Changed
- Crates renamed with a `tpt-` prefix; crates.io keyword shortened to fit its limit.
- Project licensed under MIT OR Apache-2.0.
- `tpt-augur-keystone` uses the real `tpt-keystone-sdk` instead of a stub.
- HMC and Metropolis–Hastings samplers, distribution instantiation, and the
  log-joint evaluation reduce per-iteration allocations.
- CI checks out the sibling repositories `tpt-axiom`, `tpt-keystone-db`, and
  `tpt-locus`.

### Fixed
- `tpt-augur-locus` depends on the renamed `tpt-locus-core` crate.
- `Row::new` calls pass slice references; `cargo fmt --check` passes.
- CI checkout path escaping and the TODO.md LICENSE verify tag.
- README quickstart commands, posterior example, and sibling-checkout notes.

### Removed
- `CODE_OF_CONDUCT.md` and `SECURITY.md` policy files.

## [0.1.0] - Unreleased

### Added
- Workspace scaffolding: `tpt-augur-frontend`, `tpt-augur-ir`, `tpt-augur-runtime`,
  `tpt-augur-std`, `tpt-augur-pkg`, `tpt-augur-cli`.
- Error-tolerant recursive-descent parser and canonical formatter.
- Typed IR with lowering, type-checking, degenerate-parameter static analysis,
  and uncertainty propagation through standard math operations.
- Inference engines: Hamiltonian Monte Carlo, mean-field variational
  inference, bootstrap particle filter, and random-walk Metropolis–Hastings.
- Automatic engine selection from model topology, with explicit overrides.
- Standard library of concrete distributions with exact log-densities and
  samplers (Normal, HalfNormal, Beta, Gamma, Uniform, Exponential, Binomial,
  Poisson, Bernoulli).
- `augur` CLI with `run`, `check`, `fmt`, and `repl` subcommands.
- `Augur.toml` package manifest format and parser.
- Worked examples: Beta–Binomial, Normal–Normal, Bayesian regression, AR(1).
- CI (build + test + clippy + fmt + TODO-drift guard) and project docs.
- Evidence sessions (`Session`): `observe` appends validated evidence and `infer` re-runs
  deterministically. `Residual` and `residual_of` report posterior spread and convergence.
