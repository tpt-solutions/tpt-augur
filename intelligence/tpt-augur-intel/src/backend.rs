//! Backend abstractions, capability discovery and runtime selection.

use crate::types::{
    BackendError, Capabilities, DecisionOutput, DecisionRequest, InferenceRequest, Posterior,
};

/// Anything that can produce posteriors for Augur models.
///
/// Backends are `Send + Sync` so the orchestration helpers can call them from several threads.
pub trait InferenceBackend: Send + Sync {
    /// What this backend declares it can do.
    fn capabilities(&self) -> &Capabilities;

    /// Posterior of `request.parameter` under the model and observations in `request`.
    fn infer(&self, request: &InferenceRequest) -> Result<Posterior, BackendError>;
}

/// Anything that can answer structured decisions.
pub trait DecisionBackend: Send + Sync {
    /// What this backend declares it can do.
    fn capabilities(&self) -> &Capabilities;

    /// Answer `request`. Callers should check the output with
    /// [`DecisionOutput::validate`] before trusting it; the helpers in [`crate::orchestrate`] do.
    fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, BackendError>;
}

/// What a caller needs from a backend. Unset limits do not constrain selection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Requirements {
    pub max_latency_ms: Option<f64>,
    pub max_cost: Option<f64>,
    pub min_accuracy: Option<f64>,
    /// Only deterministic backends qualify.
    pub deterministic: bool,
}

impl Requirements {
    /// Whether a backend with these capabilities meets the requirements.
    pub fn admits(&self, caps: &Capabilities) -> bool {
        caps.available
            && self
                .max_latency_ms
                .is_none_or(|m| caps.typical_latency_ms <= m)
            && self.max_cost.is_none_or(|m| caps.cost_per_call <= m)
            && self.min_accuracy.is_none_or(|m| caps.accuracy >= m)
            && (!self.deterministic || caps.deterministic)
    }
}

/// Pick the best admissible backend: highest declared accuracy, then lowest cost, then lowest
/// latency. Returns the index into `candidates`, or `None` when nothing qualifies.
pub fn choose(candidates: &[&Capabilities], requirements: &Requirements) -> Option<usize> {
    candidates
        .iter()
        .enumerate()
        .filter(|(_, caps)| requirements.admits(caps))
        .max_by(|(_, a), (_, b)| {
            a.accuracy
                .total_cmp(&b.accuracy)
                .then(b.cost_per_call.total_cmp(&a.cost_per_call))
                .then(b.typical_latency_ms.total_cmp(&a.typical_latency_ms))
        })
        .map(|(index, _)| index)
}

/// A set of backends that can be chosen between at runtime.
#[derive(Default)]
pub struct Registry {
    decision: Vec<Box<dyn DecisionBackend>>,
    inference: Vec<Box<dyn InferenceBackend>>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_decision(&mut self, backend: impl DecisionBackend + 'static) {
        self.decision.push(Box::new(backend));
    }

    pub fn add_inference(&mut self, backend: impl InferenceBackend + 'static) {
        self.inference.push(Box::new(backend));
    }

    /// The best decision backend for `requirements`, if any qualifies.
    pub fn select_decision(&self, requirements: &Requirements) -> Option<&dyn DecisionBackend> {
        let caps: Vec<&Capabilities> = self.decision.iter().map(|b| b.capabilities()).collect();
        choose(&caps, requirements).map(|i| self.decision[i].as_ref())
    }

    /// The best inference backend for `requirements`, if any qualifies.
    pub fn select_inference(&self, requirements: &Requirements) -> Option<&dyn InferenceBackend> {
        let caps: Vec<&Capabilities> = self.inference.iter().map(|b| b.capabilities()).collect();
        choose(&caps, requirements).map(|i| self.inference[i].as_ref())
    }
}
