# tpt-augur-cli

Command-line interface for the [Augur](https://github.com/tpt-solutions/tpt-augur)
probabilistic programming language, installed as the `augur` binary.

```sh
cargo install tpt-augur-cli
augur check model.augur
augur run model.augur -n 2000 -c 4
```

| Command | Description |
| --- | --- |
| `augur run <file>` | Parse, type-check, and run inference. Flags: `-e/--engine`, `-n/--samples`, `-c/--chains`, `--warmup`, `--seed`. |
| `augur check <file>` | Type-check and report diagnostics and the suggested engine, without sampling. |
| `augur fmt <file>` | Emit canonical formatting. |
| `augur build <file>` | Lower a model to TPTIR text for `tpt-gpu`. |
| `augur graph <file>` | Emit the inference graph as Graphviz DOT. |
| `augur repl` | Read a model from stdin and infer with the auto-selected engine. |
| `augur publish` / `augur install` | Publish a package to, or install one from, the local registry. |

See the [main repository](https://github.com/tpt-solutions/tpt-augur) for the
language overview, worked examples, and docs.

## License

MIT OR Apache-2.0
