# tpt-augur-keystone

Bridge between [Augur](https://github.com/tpt-solutions/tpt-augur) and
TPT Keystone DB. Historical outcomes stored in Keystone seed Augur priors, so a
model starts from real data instead of a hand-picked prior.

- **Relational priors**: `prior_from_relational` turns tallied outcomes from the
  `augur_feedback` table into a Beta prior over a success rate.
- **Vector priors**: `prior_from_vector_similarity` maps vector-memory similarity
  (`augur_memories`) to a prior over how promising a strategy is.
- **Live example**: `build_success_model` and `model_from_prior` build an Augur
  model from the prior. See `examples/keystone_live_prior.augur` in the
  [main repository](https://github.com/tpt-solutions/tpt-augur).

The query surface is behind the `KeystoneQuerier` trait. Unit tests use
`MockKeystone`, and production code uses `RealKeystone`, which wraps the
`tpt-keystone-sdk` client.

## Setup

This crate depends on the sibling [tpt-keystone-db](https://github.com/tpt-solutions/tpt-keystone-db)
repository, which must be checked out at `../tpt-keystone-db` next to this one.

```sh
cargo test -p tpt-augur-keystone
```

The live integration test in `tests/live_integration.rs` is `#[ignore]`d. It
needs a running Keystone node:

```sh
cargo test -p tpt-augur-keystone -- --ignored
```

## License

MIT OR Apache-2.0
