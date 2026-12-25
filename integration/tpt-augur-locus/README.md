# tpt-augur-locus

Bridge between [Augur](https://github.com/tpt-solutions/tpt-augur) and
TPT Locus. Locus hands Augur a candidate agent strategy and gets back a
probability of success, with an uncertainty interval, before it runs the
strategy.

- **`Strategy`**: a candidate Locus agent strategy, described by a feature vector
  (for example capability match, historical reliability, or cost budget).
- **`ProbabilityOfSuccess`**: Augur's posterior-predictive P(success) with a
  credible interval.
- **`evaluate_strategy` / `LocusAugurBridge`**: the stable entry points that map
  a strategy to a probability. `rank` orders several strategies.

The model is a Beta prior over the success rate `p` with a `Bernoulli(p)`
predictive. Strategy features set the Beta pseudo-counts, so the score comes
with a posterior uncertainty.

## Setup

This crate depends on the sibling [tpt-locus](https://github.com/tpt-solutions/tpt-locus)
repository, which must be checked out at `../tpt-locus` next to this one.

```sh
cargo test -p tpt-augur-locus
```

## License

MIT OR Apache-2.0
