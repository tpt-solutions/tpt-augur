# Adding a backend

Augur separates *what* a probabilistic question is from *who* answers it. A backend is anything that
implements one of two traits in `tpt-augur-intel`:

- `InferenceBackend::infer` returns a `Posterior` for one parameter of an Augur model.
- `DecisionBackend::decide` answers a `DecisionRequest` with a `DecisionOutput`.

A backend may implement either or both. Each declares its `Capabilities`, which the selection code
reads at runtime.

## 1. Pick a route

| You have | Use |
| --- | --- |
| An engine you can call in-process, or through a pipe or HTTP client you write | `WireBackend` with a `Transport` |
| Canned answers for tests | `ReferenceBackend` |
| Something that is not an engine (a rule, a lookup, a hand-written model) | implement the trait directly |

`WireBackend` is the adapter for any engine. You supply a `Transport`, a function that takes the
request as JSON text and returns the reply as JSON text. The adapter validates every reply, so a
malformed or out-of-range answer becomes `BackendError::Malformed` and never reaches the caller.
Augur ships no transport. The application owns the network and the vendor choice.

```rust
use tpt_augur_intel::{Capabilities, FnTransport, WireBackend, BackendError};

let caps = Capabilities {
    name: "my-engine".into(),
    inference: false,
    decisions: true,
    deterministic: true,
    typical_latency_ms: 200.0, // declared, used for selection
    cost_per_call: 0.002,      // declared, used for selection
    accuracy: 0.9,             // declared, used for selection
    available: true,
};
let backend = WireBackend::new(caps, FnTransport(|json: &str| {
    // Send `json` to your engine and return its reply.
    Err(BackendError::Unavailable("not connected".into()))
}));
```

## 2. Declare honest capabilities

Capabilities drive selection, so they should match what the backend really does:

- `decisions` / `inference`: a backend that declares `false` must answer `Unsupported`. The
  conformance suite checks this.
- `deterministic`: set it only if the same request always gives the same answer. The suite checks
  it by calling the backend twice.
- `typical_latency_ms`, `cost_per_call`, `accuracy`: declarations, not measurements. Measure with
  `metrics::benchmark` and `metrics::expected_calibration_error`, then update the declarations.

## 3. Run the conformance suite

Before a backend is trusted, run it through the suites with probes that include degenerate cases
(zero spread, a threshold equal to the mean):

```rust
use tpt_augur_intel::conformance::{all_passed, decision_suite};

let checks = decision_suite(&backend, &probes);
assert!(all_passed(&checks), "{checks:#?}");
```

The decision suite checks output shape, probability validity, confidence range, abstention, the
declared capabilities, reproducibility, and panics. `inference_suite` checks posteriors the same
way.

## 4. Compose backends

Once a backend exists, use it through the orchestration helpers rather than calling it directly:

- `backend::Registry` selects a backend at runtime from `Requirements` (latency, cost, accuracy,
  determinism, availability).
- `orchestrate::cascade` tries backends from cheapest to most capable, moving on when a backend
  abstains or fails. A `ReviewQueue` takes the final escalations.
- `orchestrate::fallback` returns the first valid answer.
- `orchestrate::ensemble` pools binary or categorical answers with weights.
- `orchestrate::CachedBackend` memoises answers keyed by the serialised request.
- `orchestrate::decide_parallel` and `orchestrate::stream` evaluate many independent requests.

## Rules for backends

- Never return a probability outside `[0, 1]` or a categorical distribution that does not sum to 1.
  Callers validate, but a backend that relies on that is not conformant.
- Return `Err` rather than panicking. A panic is reported as a conformance failure.
- Do not add a dependency on a particular provider to `tpt-augur-intel`. Keep vendor code in your
  own crate that implements the trait.
