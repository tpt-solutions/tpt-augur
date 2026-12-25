# tpt-augur — Development Checklist

Tracks implementation progress against the roadmap in [spec.txt](spec.txt). Items
are checked only when code that satisfies them actually exists in the repo; the
CI job `scripts/check_todo.py` enforces this (see Phase 0) so the checklist
cannot silently drift from reality. Each checked item carries an inline
`<!-- verify: path -->` marker pointing at the code that proves it.

Augur builds **on top of** the existing `tpt-gpu` toolchain (`../tpt-gpu/layer7_tptb`:
`tptb-core`, `tptb-lsp`, `tptb-cli`, `tptb-format`) rather than a from-scratch LLVM/MLIR
frontend — reuse those crates wherever practical and lower into `tpt-gpu`'s TPTIR
(`../tpt-gpu/layer3_tptc`) for hardware execution. Where `tpt-gpu` is not checked out
in this workspace, the corresponding items remain unchecked.

## Phase 0 — Repo & Toolchain Scaffolding

- [x] Rust workspace layout: `compiler/` (frontend + MLIR passes), `runtime/` (sampling
      execution engine), `stdlib/` (distribution library), `pkg/` (`tpt-augur-pkg`), `integration/`
      (tpt-gpu/Locus/Keystone bridges) as workspace members <!-- verify: Cargo.toml -->
- [x] Decide crate boundaries against reused `tpt-gpu` layer7 crates (what Augur owns vs.
      what it depends on from `tptb-core`/`tptb-lsp`) <!-- verify: Cargo.toml -->
- [x] `Cargo.toml` workspace + `Cargo.lock`, pin `tpt-gpu` crates as path/git dependencies
      <!-- verify: Cargo.lock -->
- [x] Basic CI (build + test on push) <!-- verify: .github/workflows/ci.yml -->
- [x] License, README, CONTRIBUTING.md (match sibling repo conventions)
      <!-- verify: LICENSE-APACHE, LICENSE-MIT, README.md, CONTRIBUTING.md -->
- [x] CI check that this TODO.md's checked-off items correspond to code that actually exists,
      so the checklist can't silently drift from reality <!-- verify: scripts/check_todo.py -->

## Phase 1 — Grammar & Parser (spec.txt §2 syntax)

- [x] Tree-sitter grammar for distribution-native syntax (`let temp ~ Normal(0, 1)`)
      — canonical `grammar.js` added; the execution parser is still the
      handrolled error-tolerant one, with this kept in sync for tooling
      <!-- verify: compiler/tpt-augur-frontend/grammar.js -->
- [x] Error-tolerant parsing (partial/invalid programs still produce a usable parse tree)
      <!-- verify: compiler/tpt-augur-frontend/src/parser.rs::resync -->
- [x] AST design covering probabilistic declarations, standard math ops, and deterministic
      control flow <!-- verify: compiler/tpt-augur-frontend/src/ast.rs::Expr -->
- [x] Evaluate reusing `tptb-core`'s existing parsing/formatting infrastructure instead of a
      fully separate parser crate — evaluated against `../tpt-gpu/layer7_tptb/tptb-core`
      (now checked out as a sibling repo). Verdict: **keep Augur's own parser crate.**
      `tptb-core`'s lexer/AST/parser/formatter are hardcoded to TPT Script's grammar
      (`fn`/`import`/`type` declarations, `@annotations`) with no notion of distribution
      types, `let x ~ Dist(...)` priors, or `observe` statements — Augur's core syntax.
      Reusing it would mean forking or bolting probabilistic constructs onto a frontend
      designed for a different language, rather than sharing infrastructure. Augur's
      hand-rolled parser already mirrors `tptb-core`'s shape (byte-offset `Span`,
      error-tolerant resync, diagnostics-first design) for tooling consistency, without
      the dependency. <!-- verify: compiler/tpt-augur-frontend/src/parser.rs -->
- [x] `augur fmt` — code formatter <!-- verify: compiler/tpt-augur-frontend/src/format.rs::format_program -->

## Phase 2 — Type System & Uncertainty Propagation (spec.txt §2)

- [x] Distribution types as first-class types in the type system
      <!-- verify: compiler/tpt-augur-ir/src/lower.rs::ModelItem -->
- [x] Automatic uncertainty propagation through standard math operations (`+`, `-`, `*`, `/`,
      composed expressions) <!-- verify: compiler/tpt-augur-ir/src/lower.rs::log_joint -->
- [x] Deterministic/probabilistic interop: standard `if/else` mixed safely with probabilistic
      logic <!-- verify: compiler/tpt-augur-ir/src/lower.rs::log_joint_items -->
- [x] Type-checker with diagnostics (feeds LSP in Phase 6)
      <!-- verify: compiler/tpt-augur-ir/src/lower.rs::lower_stmt -->
- [x] Static analysis for malformed/degenerate distribution parameters
      <!-- verify: compiler/tpt-augur-ir/src/lower.rs::check_degenerate_literal -->

## Phase 3 — Inference Engine Selection & Algorithms (spec.txt §2)

- [x] Model-topology analyzer that inspects a program's probabilistic graph to pick an
      inference strategy automatically <!-- verify: runtime/tpt-augur-runtime/src/engine.rs::select_engine -->
- [x] **Hamiltonian Monte Carlo (HMC)** engine <!-- verify: runtime/tpt-augur-runtime/src/hmc.rs::run_all -->
- [x] **Variational Inference (VI)** engine <!-- verify: runtime/tpt-augur-runtime/src/vi.rs::run_all -->
- [x] **Particle Filter** engine <!-- verify: runtime/tpt-augur-runtime/src/pf.rs::run_all -->
- [x] Engine selection heuristics/overrides (manual pragma to force a specific engine)
      <!-- verify: runtime/tpt-augur-runtime/src/engine.rs::InferOptions -->
- [x] Correctness test suite against known-closed-form posteriors
      <!-- verify: runtime/tpt-augur-runtime/src/lib.rs::normal_normal_conjugate_hmc -->

## Phase 4 — MLIR Lowering & tpt-gpu Backend Integration (spec.txt §3)

- [x] Custom probabilistic MLIR dialect (distributions, sampling ops, inference-graph nodes)
      <!-- verify: compiler/tpt-augur-mlir/src/dialect.rs::Graph -->
- [x] Probabilistic-specific MLIR optimization passes (pre-lowering)
      <!-- verify: compiler/tpt-augur-mlir/src/passes.rs::default_pipeline -->
- [x] Lowering pass: Augur MLIR → TPTIR (`../tpt-gpu/layer3_tptc`)
      <!-- verify: compiler/tpt-augur-mlir/src/codegen.rs::emit_tptir -->
- [x] Integration with `layer7_tptb` toolchain (CLI build/run flow, not a parallel backend)
      <!-- verify: tools/tpt-augur-cli/src/main.rs::cmd_build -->
- [x] Hardware-agnostic dispatch structurally checked for NVIDIA, AMD, and Apple Silicon via existing
      tpt-gpu execution layers — `tpt-augur-tpt` selects a `HardwareTarget`, tags emitted TPTIR
      with `augur.hardware`, and structurally checks the handoff for all four targets (structural
      checks only, not a hardware run);
      NVIDIA is the only accelerator with on-device timing so far, and it goes through the
      CUDA driver API directly, not tpt-gpu's runtime (its `launch_kernel` is simulated).
      AMD and Apple Silicon remain unmeasured; general Augur-to-PTX lowering is not done
      <!-- verify: integration/tpt-augur-tpt/src/lib.rs::handoff_model, integration/tpt-augur-tpt/src/gpu.rs::Gpu -->
- [x] Benchmark parallel sampling throughput per hardware target (CPU: the Augur engines;
      NVIDIA: a fixed Normal-target MH kernel, see BENCHMARKS.md)
      <!-- verify: integration/tpt-augur-tpt/src/lib.rs::benchmark_throughput, integration/tpt-augur-tpt/src/gpu.rs::benchmark_normal_mh -->

## Phase 5 — Runtime Engine (spec.txt §3 Runtime)

- [x] Rust runtime for sampling execution (memory safety, zero-cost abstractions)
      <!-- verify: runtime/tpt-augur-runtime/src/lib.rs::run -->
- [x] Fearless-concurrency model for parallel MCMC chains — independent chains are
      sampled in parallel via `std::thread` (see `run_all` in the HMC/MH engines)
      <!-- verify: runtime/tpt-augur-runtime/src/hmc.rs::run_all, runtime/tpt-augur-runtime/src/mh.rs::run_all -->
- [x] Interop with tpt-gpu's runtime (`../tpt-gpu/layer4_tptr`) — `tpt-augur-tpt` owns the
      hand-off boundary (hardware selection, TPTIR emission/validation, throughput
      benchmarking); on-device dispatch into `layer4_tptr` itself is pending the `augur`
      dialect being registered in `layer3_tptc` <!-- verify: integration/tpt-augur-tpt/src/lib.rs::Handoff -->
- [x] Deterministic-fallback execution path (non-probabilistic code runs without sampling
      overhead) <!-- verify: runtime/tpt-augur-runtime/src/common.rs::eval_deterministic -->
- [x] Runtime error handling/diagnostics surfaced back to source locations
      <!-- verify: tools/tpt-augur-cli/src/main.rs::report_ir_diags -->

## Phase 6 — Developer Tooling / LSP (spec.txt §3 Developer Tooling)

- [x] Extend/reuse `tptb-lsp` for Augur: distribution type-checking diagnostics
      — `tptb-lsp` is not checked out in this workspace (mirroring the Phase 1
      parser decision), so Augur ships its own LSP server that reuses the
      existing `parse` + `lower` diagnostics pipeline rather than a frontend
      built for a different language <!-- verify: compiler/tpt-augur-lsp/src/lib.rs::analyze_document -->
- [x] Inference-graph visualization support (LSP custom request or companion tool)
      — LSP custom request `augur/inferenceGraph` returns Graphviz DOT, and the
      `augur graph` CLI command emits the same DOT <!-- verify: compiler/tpt-augur-lsp/src/lib.rs::inference_graph_dot, tools/tpt-augur-cli/src/main.rs::cmd_graph -->
- [x] VS Code extension (syntax highlighting, LSP client wiring)
      <!-- verify: editors/vscode/package.json -->
- [x] Neovim LSP client configuration/docs
      <!-- verify: docs/neovim.md -->
- [x] `tpt-augur-cli` — build/run/test/repl commands (via or alongside `tptb-cli`)
      — `tpt-augur-cli` exists with `run`/`check`/`fmt`/`repl`; full `tptb-cli` integration pending
      <!-- verify: tools/tpt-augur-cli/src/main.rs -->

## Phase 7 — Package Management (spec.txt §3 Package Management)

- [x] `tpt-augur-pkg` wrapper over Cargo/Rust FFI — dependency half implemented
      (renders Augur deps to a Cargo `[dependencies]` table); build/link FFI pending
      <!-- verify: pkg/tpt-augur-pkg/src/lib.rs::to_cargo_deps -->
- [x] Package manifest format for Augur-specific modules
      <!-- verify: pkg/tpt-augur-pkg/src/lib.rs::Manifest -->
- [x] Publish/install flow for Augur module registry
      <!-- verify: pkg/tpt-augur-pkg/src/lib.rs::Registry, tools/tpt-augur-cli/src/main.rs::cmd_publish -->
- [x] Versioning/dependency-resolution strategy documented
      <!-- verify: docs/packaging.md -->

## Phase 8 — TPT Keystone DB Integration (spec.txt §4)

> `tpt-augur-keystone` is a workspace member and uses the real `tpt-keystone-sdk` from the
> sibling checkout `../tpt-keystone-db`. CI checks that sibling out next to this repo, so the crate
> builds there; a local build needs the sibling present (see "Sibling checkouts" in README.md).
> The live test was run against a local Keystone node.

- [x] Native query bindings from Augur models into Keystone DB — typed `tpt_sdk::QueryBuilder`
      queries against `augur_feedback`/`augur_memories` tables, abstracted behind
      `KeystoneQuerier` so the bridge is testable without a live server
      <!-- verify: integration/tpt-augur-keystone/src/lib.rs::KeystoneQuerier -->
- [x] Prior-distribution updates from real-time relational data (Keystone core engine)
      <!-- verify: integration/tpt-augur-keystone/src/lib.rs::prior_from_relational -->
- [x] Prior-distribution updates from vector data (Keystone Prism/vector engine)
      <!-- verify: integration/tpt-augur-keystone/src/lib.rs::prior_from_vector_similarity -->
- [x] Example model demonstrating live prior updates from a Keystone query
      <!-- verify: integration/tpt-augur-keystone/src/lib.rs::model_from_prior -->
- [x] Integration tests against a running Keystone instance — `#[ignore]`d end-to-end test,
      runs against a live Keystone node with `cargo test -p tpt-augur-keystone --test
      live_integration -- --ignored` <!-- verify: integration/tpt-augur-keystone/tests/live_integration.rs -->

## Phase 9 — TPT Locus Integration (spec.txt §4)

- [x] Define the "probability of success" scoring API surface Locus will call into
      <!-- verify: integration/tpt-augur-locus/src/lib.rs::ProbabilityOfSuccess -->
- [x] Expose a stable Augur model-evaluation entry point (strategy → probability output)
      <!-- verify: integration/tpt-augur-locus/src/lib.rs::evaluate_strategy -->
- [x] Coordinate schema/interface with Locus's spec.txt §4 expectations once Locus has code —
      `Strategy`/`LocusAugurBridge` map directly onto Locus's `locus-core::agent` types
      <!-- verify: integration/tpt-augur-locus/src/lib.rs::LocusAugurBridge -->
- [x] End-to-end integration test once both projects have working builds — exercises a real
      `locus_core::agent::AgentRegistry` <!-- verify: integration/tpt-augur-locus/src/lib.rs::integration_with_locus_agent_registry -->

## Phase 10 — Documentation, Benchmarks & Release Readiness

- [x] README.md (project overview, quickstart, examples) <!-- verify: README.md -->
- [x] CHANGELOG.md <!-- verify: CHANGELOG.md -->
- [x] BENCHMARKS.md (sampling throughput, comparison vs. Pyro/Stan, matching tpt-gpu's
      benchmark documentation convention) <!-- verify: BENCHMARKS.md -->
- [x] Worked examples (Bayesian regression, time-series filtering, etc.)
      <!-- verify: examples/bayesian_regression.augur -->
- [x] API reference docs (stdlib distributions, inference engine options)
      <!-- verify: docs/API.md -->
- [x] v1.0.0 release checklist (mirrors `tpt-gpu/RELEASE_CHECKLIST.md`)
      <!-- verify: RELEASE_CHECKLIST.md -->

## Probabilistic Reasoning & Intelligence Backends

> Items left unchecked are still open for these reasons. Axiom's types are used for conversions, but
> the public results stay Augur's own `Posterior` and `DecisionOutput`, so Axiom is not yet the
> canonical result type. There is no TPT intelligence/decision primitive to integrate with, and the
> Jev protocol is not in the repo. Local, remote and external model backends need a real model or
> service, and none is bundled (their wire adapter is checked above). Benchmarks of decisions on the
> GPU and on remote hardware, and memory measurements, were not run. Probabilistic-frontend and
> typed-IR completeness, stable APIs and zero-copy paths have no agreed definition of done yet.

### Core Architecture
- [x] Define a backend-independent probabilistic inference architecture. <!-- verify: intelligence/tpt-augur-intel/src/lib.rs, intelligence/tpt-augur-intel/src/backend.rs::InferenceBackend -->
- [x] Define `InferenceBackend` abstraction. <!-- verify: intelligence/tpt-augur-intel/src/backend.rs::InferenceBackend -->
- [x] Define `DecisionBackend` abstraction. <!-- verify: intelligence/tpt-augur-intel/src/backend.rs::DecisionBackend -->
- [x] Define backend capability discovery. <!-- verify: intelligence/tpt-augur-intel/src/types.rs::Capabilities, intelligence/tpt-augur-intel/src/backend.rs::choose -->
- [x] Define backend-independent request types. <!-- verify: intelligence/tpt-augur-intel/src/types.rs::DecisionRequest, intelligence/tpt-augur-intel/src/types.rs::InferenceRequest -->
- [x] Define backend-independent response types. <!-- verify: intelligence/tpt-augur-intel/src/types.rs::DecisionOutput, intelligence/tpt-augur-intel/src/types.rs::Posterior -->
- [ ] Integrate Axiom as the canonical representation of probabilistic results.
- [x] Ensure Augur never depends on a specific model provider or AI vendor. <!-- verify: intelligence/tpt-augur-intel/Cargo.toml -->

### Probabilistic Inference
- [ ] Complete probabilistic programming frontend.
- [ ] Complete typed probabilistic IR.
- [x] Implement model construction and transformation. <!-- verify: intelligence/tpt-augur-intel/src/model.rs::ModelBuilder -->
- [x] Implement HMC. <!-- verify: runtime/tpt-augur-runtime/src/hmc.rs::run_all -->
- [x] Implement MCMC. <!-- verify: runtime/tpt-augur-runtime/src/mh.rs::run_all -->
- [x] Implement variational inference. <!-- verify: runtime/tpt-augur-runtime/src/vi.rs::run_all -->
- [x] Implement particle-based inference. <!-- verify: runtime/tpt-augur-runtime/src/pf.rs::run_all -->
- [x] Implement sampling infrastructure. <!-- verify: runtime/tpt-augur-runtime/src/trace.rs::summarize -->
- [x] Implement Bayesian inference primitives. <!-- verify: intelligence/tpt-augur-intel/src/primitives.rs::normal_normal_update, intelligence/tpt-augur-intel/src/primitives.rs::beta_binomial_update -->
- [x] Implement posterior prediction. <!-- verify: intelligence/tpt-augur-intel/src/primitives.rs::posterior_predictive_normal -->
- [x] Implement uncertainty propagation. <!-- verify: intelligence/tpt-augur-intel/src/primitives.rs::multiply_independent -->
- [x] Implement model diagnostics and convergence information. <!-- verify: runtime/tpt-augur-runtime/src/session.rs::residual_of -->

### Structured AI Decisions
- [x] Implement binary probabilistic decisions. <!-- verify: intelligence/tpt-augur-intel/src/native.rs::NativeBackend, intelligence/tpt-augur-intel/src/types.rs::DecisionKind -->
- [x] Implement categorical choices. <!-- verify: intelligence/tpt-augur-intel/src/native.rs::NativeBackend, intelligence/tpt-augur-intel/src/policy.rs::Policy -->
- [x] Implement ranking and selection. <!-- verify: intelligence/tpt-augur-intel/src/native.rs::NativeBackend, intelligence/tpt-augur-intel/src/policy.rs::Policy -->
- [x] Implement numerical scoring. <!-- verify: intelligence/tpt-augur-intel/src/types.rs::DecisionOutput -->
- [x] Implement multi-label decisions. <!-- verify: intelligence/tpt-augur-intel/src/types.rs::DecisionKind -->
- [x] Implement confidence-aware decisions. <!-- verify: intelligence/tpt-augur-intel/src/types.rs::DecisionOutput, intelligence/tpt-augur-intel/src/policy.rs::Policy -->
- [x] Implement abstention and escalation. <!-- verify: intelligence/tpt-augur-intel/src/policy.rs::LowConfidence -->
- [x] Implement decision composition. <!-- verify: intelligence/tpt-augur-intel/src/primitives.rs::probability_all, intelligence/tpt-augur-intel/src/primitives.rs::probability_any -->
- [x] Implement hierarchical decision graphs. <!-- verify: intelligence/tpt-augur-intel/src/graph.rs::DecisionGraph -->
- [x] Implement deterministic policies over probabilistic outputs. <!-- verify: intelligence/tpt-augur-intel/src/policy.rs::Policy -->
- [x] Support decomposition of complex decisions into smaller typed probabilistic questions. <!-- verify: intelligence/tpt-augur-intel/src/graph.rs::conjunction -->

### Backend Architecture
- [x] Implement reference/mock backend. <!-- verify: intelligence/tpt-augur-intel/src/reference.rs::ReferenceBackend -->
- [x] Implement native Augur statistical backend. <!-- verify: intelligence/tpt-augur-intel/src/native.rs::NativeBackend -->
- [ ] Implement local neural/model inference backend.
- [ ] Implement remote model backend.
- [ ] Implement external probabilistic-service backend.
- [ ] Implement experimental System-One/Jev-compatible backend.
- [x] Design adapter architecture for future TPT intelligence engines. <!-- verify: intelligence/tpt-augur-intel/src/wire.rs::WireBackend, intelligence/tpt-augur-intel/src/wire.rs::Transport -->
- [x] Ensure backends can be selected at runtime. <!-- verify: intelligence/tpt-augur-intel/src/backend.rs::Registry -->
- [x] Allow applications to select backends based on capability, latency, cost, accuracy and availability. <!-- verify: intelligence/tpt-augur-intel/src/backend.rs::Requirements -->
- [x] Define fallback and cascading backend strategies. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::cascade, intelligence/tpt-augur-intel/src/orchestrate.rs::fallback -->

### Backend Conformance
- [x] Create backend conformance test suite. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite, intelligence/tpt-augur-intel/src/conformance.rs::inference_suite -->
- [x] Verify output type correctness. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite -->
- [x] Verify probability normalisation. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite -->
- [x] Verify confidence semantics. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite -->
- [x] Verify deterministic edge cases. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite -->
- [x] Verify abstention behaviour. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::abstention_failures -->
- [x] Verify malformed-output handling. <!-- verify: intelligence/tpt-augur-intel/src/wire.rs::WireBackend -->
- [x] Verify reproducibility where supported. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite -->
- [x] Verify backend capability declarations. <!-- verify: intelligence/tpt-augur-intel/src/conformance.rs::decision_suite -->
- [x] Benchmark equivalent decisions across all backends. <!-- verify: intelligence/tpt-augur-intel/src/metrics.rs::agreement -->

### Intelligence Orchestration
- [x] Support combining multiple probabilistic sources. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::ensemble -->
- [x] Support model ensembles. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::ensemble -->
- [x] Support Bayesian combination of independent evidence. <!-- verify: intelligence/tpt-augur-intel/src/primitives.rs::bayes_combine -->
- [x] Support confidence-aware backend selection. <!-- verify: intelligence/tpt-augur-intel/src/backend.rs::Requirements, intelligence/tpt-augur-intel/src/backend.rs::choose -->
- [x] Support cheap-model → expensive-model escalation. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::cascade -->
- [x] Support deterministic verification after probabilistic inference. <!-- verify: intelligence/tpt-augur-intel/src/policy.rs::Verifier -->
- [x] Support human-in-the-loop escalation. <!-- verify: intelligence/tpt-augur-intel/src/policy.rs::HumanReview, intelligence/tpt-augur-intel/src/orchestrate.rs::ReviewQueue -->
- [x] Support caching of reusable probabilistic results. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::CachedBackend -->
- [x] Support batch inference and parallel independent decisions. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::decide_batch, intelligence/tpt-augur-intel/src/orchestrate.rs::decide_parallel -->
- [x] Support streaming decisions where appropriate. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::stream -->

### Performance
- [ ] Design zero-copy data paths where practical.
- [x] Support batch decision evaluation. <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::decide_batch -->
- [x] Support parallel independent inference. (decision requests only; inference backends are not yet run in parallel) <!-- verify: intelligence/tpt-augur-intel/src/orchestrate.rs::decide_parallel -->
- [x] Minimise allocation in inference hot paths. (MH and HMC each make one allocation per iteration, the kept-sample clone; baseline was 8 and 506 respectively; measured in release) <!-- verify: runtime/tpt-augur-runtime/examples/alloc_profile.rs, runtime/tpt-augur-runtime/src/hmc.rs::gradient -->
- [ ] Benchmark CPU, GPU and remote execution.
- [ ] Benchmark latency, throughput and memory usage.
- [x] Measure calibration as well as raw accuracy. <!-- verify: intelligence/tpt-augur-intel/src/metrics.rs::expected_calibration_error, intelligence/tpt-augur-intel/src/metrics.rs::brier_score -->
- [x] Establish reproducible performance benchmarks. (fixed workloads; timings depend on the machine) <!-- verify: intelligence/tpt-augur-intel/src/metrics.rs::benchmark -->

### Interoperability
- [x] Integrate with Axiom types (conversions to Axiom distributions and decisions; rankings are not converted) <!-- verify: intelligence/tpt-augur-intel/src/axiom.rs::posterior, intelligence/tpt-augur-intel/src/axiom.rs::binary_decision -->
- [ ] Integrate with TPT inference runtimes.
- [x] Evidence sessions for Thought: observe adds validated evidence, infer re-runs deterministically <!-- verify: runtime/tpt-augur-runtime/src/session.rs::Session -->
- [x] Residual uncertainty per posterior (sd, 95% width, relative, convergence) <!-- verify: runtime/tpt-augur-runtime/src/session.rs::residual_of -->
- [ ] Integrate with the future TPT intelligence/decision primitive.
- [ ] Provide stable Rust APIs.
- [x] Provide serialisation/deserialisation for models, requests and results. (models are stored as Augur source text) <!-- verify: intelligence/tpt-augur-intel/src/types.rs::DecisionRequest -->
- [x] Document how applications can add custom backends. <!-- verify: docs/backends.md -->

## Review Backlog (2026-12-25)

Found in a whole-repo review. Unchecked items are open. An item is checked only once code exists
for it and it carries a `verify` marker, like the rest of this file.

### Bugs and correctness
- [ ] Fix stale environment reuse in `log_joint` (`compiler/tpt-augur-ir/src/lower.rs`). A `let`
      inside an `if` branch that is not taken keeps its value from the previous call, so results
      depend on earlier samples. Either scope branch-local lets, or restore `env.clear()` and keep
      the allocation saving another way.
- [ ] Fix variational inference output. On `examples/beta_binomial.augur` (exact posterior
      Beta(8, 4): mean 0.667, sd 0.131), `augur run -e vi` reports mean 0.696 with sd 0.000 and
      r_hat NaN. VI should report a spread, or the output should say it is a point estimate.
- [ ] Make the type checker reject reads of names defined only inside an `if` branch. Today
      `if mu > 0 { let x = 5 }` followed by `let y = mu + x` passes `augur check`.
- [ ] Clear the warnings from `cargo check --workspace`: unused `tpt-locus-core` dependency in
      `tpt-augur-locus`, unused workspace dependencies (`locus-core`, `rand_distr`, `statrs`,
      `tpt-sdk`), and unused `workspace.package` fields.
- [ ] Make `scripts/check_todo.py` match definitions (`fn`, `struct`, `enum`, `trait`, `mod`), not
      any occurrence of the symbol name, so a name in a comment cannot pass.
- [ ] Remove the empty `augur-frontend/` directory, and decide whether `history/` and
      `.kilo/kilo.jsonc` should be tracked.

### Missing features
- [ ] `augur new <name>` scaffolds a project: model file, test, README, and CI workflow.
- [ ] `augur engines` lists the engines; `augur check --explain` says why an engine was chosen.
- [ ] `--format json` output for `augur check` and `augur run`, for CI and editor use.
- [ ] Simulation-based calibration command, to test whether inference recovers known parameters.
- [ ] Prior-predictive check, run before sampling.
- [ ] `augur watch`: re-check and re-run on save, with a terminal trace summary.
- [ ] Plain-English posterior summary (`augur explain`), comparing prior and posterior.
- [ ] Export models to Stan and PyMC source, for migration and cross-checking.
- [ ] WASM build of the parser and checker, for a browser playground.

### CI and automation
- [ ] CI job that runs `augur check examples/*.augur` and the README quickstart, so docs cannot
      drift from the CLI.
- [ ] Add a Makefile or justfile for build, test, examples, and the TODO guard.
- [ ] Run `scripts/check_todo.py` as a pre-commit hook.

### Adoption
- [ ] Add `docs/cookbook.md`: short recipes (A/B conversion, arrival rates, reliability,
      hierarchical groups, forecasting), each with its expected output.
- [ ] Add examples for Poisson, Gamma, Exponential, Uniform, and Bernoulli. Only the Keystone
      example uses them today.
- [ ] Add a migration page mapping common PyMC and Stan models to Augur syntax.
- [ ] Add a template gallery to the README, organised by problem rather than by distribution.

### Usability and innovation
- [ ] Show the posterior density on hover in the VS Code extension, using the existing LSP.
