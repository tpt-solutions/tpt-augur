//! Reference backend: answers from a fixed table. Used as a known-answer oracle in tests and as the
//! stand-in backend when wiring up an application before a real engine is available.

use std::collections::HashMap;

use crate::backend::{DecisionBackend, InferenceBackend};
use crate::types::{
    BackendError, Capabilities, DecisionOutput, DecisionRequest, InferenceRequest, Posterior,
};

/// Answers each question from a table set up with [`ReferenceBackend::with_decision`] and
/// [`ReferenceBackend::with_posterior`]. Anything not in the table is an error.
#[derive(Debug, Clone)]
pub struct ReferenceBackend {
    capabilities: Capabilities,
    decisions: HashMap<String, DecisionOutput>,
    posteriors: HashMap<String, Posterior>,
}

impl Default for ReferenceBackend {
    fn default() -> Self {
        Self {
            capabilities: Capabilities {
                name: "reference".to_owned(),
                inference: true,
                decisions: true,
                deterministic: true,
                typical_latency_ms: 0.0,
                cost_per_call: 0.0,
                accuracy: 1.0,
                available: true,
            },
            decisions: HashMap::new(),
            posteriors: HashMap::new(),
        }
    }
}

impl ReferenceBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Answer decisions for `question` with `output`.
    pub fn with_decision(mut self, question: &str, output: DecisionOutput) -> Self {
        self.decisions.insert(question.to_owned(), output);
        self
    }

    /// Answer inference for `posterior.parameter` with `posterior`.
    pub fn with_posterior(mut self, posterior: Posterior) -> Self {
        self.posteriors
            .insert(posterior.parameter.clone(), posterior);
        self
    }
}

impl InferenceBackend for ReferenceBackend {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn infer(&self, request: &InferenceRequest) -> Result<Posterior, BackendError> {
        self.posteriors
            .get(&request.parameter)
            .cloned()
            .ok_or_else(|| {
                BackendError::Failed(format!("no canned posterior for `{}`", request.parameter))
            })
    }
}

impl DecisionBackend for ReferenceBackend {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, BackendError> {
        self.decisions
            .get(&request.question)
            .cloned()
            .ok_or_else(|| {
                BackendError::Failed(format!("no canned answer for `{}`", request.question))
            })
    }
}
