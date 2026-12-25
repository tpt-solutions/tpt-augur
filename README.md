# TPT Augur

**A hardware-accelerated probabilistic programming language.**

Augur lets you write variables as *probability distributions* instead of
static values and runs massive parallel posterior sampling at native speed.
It compiles a small, distribution-native language down to a typed model and
executes it with several built-in Bayesian inference engines.

```augur
let mu ~ Normal(0, 1)
observe Normal(mu, 1) = 0.5
```

The posterior of `mu` is `Normal(0.25, 0.71)`: mean 0.25 and standard
deviation 0.71 (variance 0.5). Augur recovers it automatically.

## Status

This repository is the compiler, runtime, standard library, package manifest,
and CLI for Augur. The language core builds with a plain Rust toolchain, and no
`tpt-gpu` checkout is needed to use the language or run inference on CPU. Three
crates also depend on sibling repositories; see [Sibling checkouts](#sibling-checkouts).
Hardware offload and TPT-ecosystem integrations are tracked in
[TODO.md](TODO.md) and the [design spec](spec.txt). Throughput figures,
including the NVIDIA Metropolis–Hastings benchmark, are in
[BENCHMARKS.md](BENCHMARKS.md).

## Features

- **Distribution-native syntax**: `let x ~ Normal(0, 1)`. Uncertainty
  propagates automatically through `+`, `-`, `*`, `/` and nested calls.
- **Built-in inference engines**, selected automatically from model topology
  or forced with an explicit override:
  - Hamiltonian Monte Carlo (`hmc`)
  - Mean-field variational inference (`vi`); its output currently has no spread, see [TODO.md](TODO.md)
  - Bootstrap particle filter / SMC (`pf`)
  - Random-walk Metropolis–Hastings (`mh`)
- **Error-tolerant parser**: partially-broken programs still yield a usable
  parse tree with diagnostics, which powers the formatter and future editor
  tooling.
- **Type-checker and static analysis**: undeclared variables, arity
  mismatches, and degenerate distribution parameters are caught up front.
- **Mixed deterministic / probabilistic control flow**: standard `if/else`
  gates observations and priors safely alongside stochastic logic.
- **Evidence sessions**: a `Session` accepts `observe` evidence incrementally,
  re-runs inference deterministically, and reports posterior spread and
  convergence through `Residual`.
- **Editor support**: a Language Server (`tpt-augur-lsp`) with diagnostics,
  hover documentation and an inference-graph request, plus a VS Code extension
  in [`editors/vscode`](editors/vscode) and Neovim setup in
  [`docs/neovim.md`](docs/neovim.md).

## Quickstart

Run these from the repository root.

```sh
# Build the workspace (needs the sibling checkouts, see below)
cargo build --workspace

# Type-check a model
cargo run -p tpt-augur-cli -- check examples/beta_binomial.augur

# Run inference (engine auto-selected)
cargo run -p tpt-augur-cli -- run examples/beta_binomial.augur

# Pretty-print / canonicalise a model
cargo run -p tpt-augur-cli -- fmt examples/beta_binomial.augur

# Read a model from stdin and infer
cargo run -p tpt-augur-cli -- repl < examples/normal_mean.augur
```

To build only the language core, which needs no sibling checkouts:

```sh
cargo build -p tpt-augur-cli
```

## Language

| Construct | Meaning |
| --- | --- |
| `let name ~ Dist(a, b)` | A latent random variable with a prior. |
| `let name = expr` | A deterministic binding (carries the uncertainty of its inputs). |
| `observe Dist(...) = value` | A likelihood / conditioning statement. |
| `if cond { ... } else { ... }` | Deterministic control flow gating enclosed items. |

Supported distributions: `Normal`, `HalfNormal`, `Beta`, `Gamma`, `Uniform`,
`Exponential`, `Binomial`, `Poisson`, `Bernoulli`. `Normal(mu, sigma)` takes
the standard deviation, not the variance.

## CLI

| Command | Description |
| --- | --- |
| `augur run <file>` | Parse, type-check, and run inference. Flags: `-e/--engine`, `-n/--samples`, `-c/--chains`, `--warmup`, `--seed`. |
| `augur check <file>` | Type-check and report diagnostics, and the suggested engine, without sampling. |
| `augur fmt <file>` | Emit canonical formatting. |
| `augur build <file>` | Lower a model to TPTIR text for `tpt-gpu`. |
| `augur graph <file>` | Emit the inference graph as Graphviz DOT. |
| `augur repl` | Read a model from stdin and infer with the auto-selected engine. |
| `augur publish` / `augur install` | Publish a package to, or install one from, the local registry. |

## Workspace layout

| Crate | Role |
| --- | --- |
| `compiler/tpt-augur-frontend` | Lexer, AST, error-tolerant parser, formatter. |
| `compiler/tpt-augur-ir` | Typed IR: lowering, type-checking, uncertainty propagation. |
| `compiler/tpt-augur-mlir` | Probabilistic MLIR-style dialect, passes, and TPTIR codegen. |
| `compiler/tpt-augur-lsp` | Language server (diagnostics, hover, inference-graph request). |
| `runtime/tpt-augur-runtime` | Inference engines (HMC, VI, PF, MH), evidence sessions, and posterior summaries. |
| `stdlib/tpt-augur-std` | Concrete distributions with log-densities and samplers. |
| `pkg/tpt-augur-pkg` | Augur package manifest format (`Augur.toml`). |
| `tools/tpt-augur-cli` | The `augur` command-line interface. |
| `intelligence/tpt-augur-intel` | Backend-independent inference and decision API. Needs a sibling checkout. |
| `integration/tpt-augur-tpt` | Hand-off to `tpt-gpu` (TPTIR validation), the NVIDIA kernel, and throughput benchmarks. |
| `integration/tpt-augur-keystone` | Keystone DB bridge. Needs a sibling checkout. |
| `integration/tpt-augur-locus` | Locus bridge. Needs a sibling checkout. |
| `stubs/locus-core`, `stubs/tpt-sdk` | Stand-in crates named after the sibling repositories' `locus-core` and `tpt-sdk`. |
| `editors/vscode` | VS Code extension (syntax, diagnostics, inference graph). Not a Cargo crate. |

## Sibling checkouts

Three crates depend on sibling repositories, expected next to this one:

| Crate | Sibling repository | Expected path |
| --- | --- | --- |
| `intelligence/tpt-augur-intel` | [tpt-axiom](https://github.com/tpt-solutions/tpt-axiom) | `../tpt-axiom` |
| `integration/tpt-augur-keystone` | [tpt-keystone-db](https://github.com/tpt-solutions/tpt-keystone-db) | `../tpt-keystone-db` |
| `integration/tpt-augur-locus` | [tpt-locus](https://github.com/tpt-solutions/tpt-locus) | `../tpt-locus` |

Clone them beside this repository:

```sh
git clone https://github.com/tpt-solutions/tpt-axiom ../tpt-axiom
git clone https://github.com/tpt-solutions/tpt-keystone-db ../tpt-keystone-db
git clone https://github.com/tpt-solutions/tpt-locus ../tpt-locus
```

Without them, `cargo build --workspace` and `cargo test --workspace` fail
(those crates are workspace members). The CLI, the runtime, and the other
core crates do not depend on them. CI checks out all three.

## Examples

See [`examples/`](examples):

- `beta_binomial.augur`: Beta–Binomial conjugacy (exact posterior Beta(8, 4), mean ≈ 0.667).
- `normal_mean.augur`: Normal–Normal conjugacy.
- `bayesian_regression.augur`: Bayesian linear regression.
- `ar1_timeseries.augur`: AR(1) time-series filtering.
- `keystone_live_prior.augur`: a prior taken from a Keystone DB query. See the Keystone integration crate for the live setup.

Run any of them with `cargo run -p tpt-augur-cli -- run examples/<file>`.

## Testing

```sh
cargo test --workspace
```

The runtime test suite validates each engine against known closed-form
posteriors (Normal–Normal, Beta–Binomial). The live Keystone test is
`#[ignore]`d and needs a running node.

## License

Dual-licensed under MIT or Apache License 2.0, at your option. See
[LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
