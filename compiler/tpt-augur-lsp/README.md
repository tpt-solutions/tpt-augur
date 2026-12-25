# tpt-augur-lsp

Language server for the [Augur](https://github.com/tpt-solutions/tpt-augur)
probabilistic programming language, speaking the Language Server Protocol over
stdio.

It provides:

- **Diagnostics** on open, change, and save: undeclared variables, arity
  mismatches, and degenerate distribution parameters.
- **Hover documentation** for distribution constructors.
- **`augur/inferenceGraph`**, a custom request that returns the inference
  graph as Graphviz DOT.

Build and run it from the workspace root:

```sh
cargo build -p tpt-augur-lsp
```

Editor integrations live in the [main repository](https://github.com/tpt-solutions/tpt-augur):
VS Code under `editors/vscode`, and Neovim setup in `docs/neovim.md`.

## License

MIT OR Apache-2.0
