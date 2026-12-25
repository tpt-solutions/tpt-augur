# tpt-augur-intel

Backend-independent probabilistic inference and structured decisions for Augur.

- **Abstractions:** `InferenceBackend` (posteriors for model parameters) and `DecisionBackend`
  (validated answers to structured questions), each declaring its `Capabilities`.
- **Decisions:** binary, categorical, ranking, score, and multi-label requests. Outputs are
  validated, carry a confidence, and resolve to a verdict (answer, abstain, or escalate) through a
  deterministic `Policy`.
- **Composition:** `DecisionGraph` decomposes a decision into binary questions.
- **Orchestration:** runtime selection by capability, cascades from cheap to expensive backends,
  fallbacks, linear and log pools, Bayesian evidence combination, caches, batch and parallel
  evaluation, streams, and human review.
- **Conformance:** suites that check any backend's output types, probability validity, confidence
  semantics, abstention, reproducibility, and edge cases.

See [`docs/backends.md`](../../docs/backends.md) for how to add a backend.

The crate names no model provider or AI vendor. Its only dependencies are Augur's runtime and
general-purpose serialisation and error crates.
