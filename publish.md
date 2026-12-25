# Crate publishing tracker

Tracks which workspace crates are published to crates.io, in what order, and
what blocks the rest. Update it after every dry run or real publish.

Workspace version: `0.1.0` (`Cargo.toml`, `workspace.package.version`).

## Blocking issue: version already taken

Nine of the ten publishable crates already have a `0.1.0` on crates.io
(checked with `cargo search`, 2026-12-25). A real `cargo publish` of `0.1.0`
will be rejected for each of them. Before publishing, either:

- confirm the existing `0.1.0` crates on crates.io are ours and intentionally
  replaced (they cannot be overwritten; only yanked), or
- bump the workspace version (for example to `0.2.0`) and update the
  CHANGELOG entry from `[0.1.0] - Unreleased`.

Note that `cargo publish --dry-run` does not contact the registry, so it does
not catch this. The dry-run results below check packaging and build only.

## Not published

| Crate | Reason |
| --- | --- |
| `tpt-augur-keystone` | `publish = false`; depends on sibling `tpt-keystone-db` |
| `tpt-augur-locus` | `publish = false`; depends on sibling `tpt-locus` |
| `locus-core` (stub) | `publish = false` |
| `tpt-sdk` (stub) | `publish = false` |

## Publish order

Dependencies come first. Each crate depends on the ones above it.

| # | Crate | Depends on (workspace) | Dry run | Status |
| --- | --- | --- | --- | --- |
| 1 | `tpt-augur-frontend` | none | pass | not published |
| 2 | `tpt-augur-std` | none | pass | not published |
| 3 | `tpt-augur-ir` | frontend, std | pass | not published |
| 4 | `tpt-augur-mlir` | ir | pass | not published |
| 5 | `tpt-augur-runtime` | frontend, ir, std | pass | not published |
| 6 | `tpt-augur-pkg` | none | pass | not published |
| 7 | `tpt-augur-lsp` | frontend, ir, mlir | pass | not published |
| 8 | `tpt-augur-tpt` | frontend, ir, mlir, runtime | pass | not published |
| 9 | `tpt-augur-cli` | frontend, ir, runtime, mlir, pkg | pass | not published |
| — | `tpt-augur-intel` | runtime, **`tpt-axiom-core` (path only)** | **fail** | blocked |

Dependency lists are taken from each crate's `Cargo.toml` and may not be
exhaustive; check them if the order changes.

## Blocked: tpt-augur-intel

`tpt-augur-intel` depends on `tpt-axiom-core` by path only
(`../../../tpt-axiom/crates/tpt-axiom-core`). Cargo rejects that on publish:

> all dependencies must have a version requirement specified when publishing.

`tpt-axiom-core` is not on crates.io, so it cannot be given a version
requirement yet. Unblock by publishing `tpt-axiom-core` first (in the
tpt-axiom repository), then adding `version = "..."` next to its path in
`intelligence/tpt-augur-intel/Cargo.toml`.

## Dry-run log

Command used for each crate, in the order above:

```sh
cargo publish --dry-run --allow-dirty -p <crate>
```

Run on 2026-12-25, branch `master`, commit `94cd324`. All nine passing
crates packaged, compiled from the packaged tarball, and stopped at
"aborting upload due to dry run". `--allow-dirty` was used only because the
tree was clean at the time, so it is not needed for a real run.

## Before a real publish

- [ ] Resolve the version conflict above.
- [ ] `tpt-axiom-core` published, and `tpt-augur-intel` dependency given a version.
- [ ] `cargo test --workspace` green.
- [ ] RELEASE_CHECKLIST.md items completed.
- [ ] Publish in the order in the table, waiting for each crate to appear in the index before the next.
- [ ] Record the publish date and version in this file.
