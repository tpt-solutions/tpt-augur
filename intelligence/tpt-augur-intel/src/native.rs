//! Native statistical backend, built on the Augur inference runtime.
//!
//! Inference runs the model with `tpt_augur_runtime::Session`. Decisions are computed from
//! Gaussian evidence in closed form, so they need no sampling:
//!
//! * binary and multi-label: `P(X > threshold)` for `X ~ N(mean, sd)`,
//! * categorical: a softmax over the score means (the score spreads are ignored),
//! * ranking: sorted by score mean,
//! * score: the first evidence's mean and sd, reported as they are.

use tpt_augur_runtime::{residual_of, InferOptions, Session};

use crate::backend::{DecisionBackend, InferenceBackend};
use crate::primitives::tail_above;
use crate::types::{
    BackendError, Capabilities, DecisionKind, DecisionOutput, DecisionRequest, Evidence,
    InferenceRequest, Posterior,
};

/// Native backend. Declares itself deterministic, because the runtime uses fixed seeds.
#[derive(Debug, Clone)]
pub struct NativeBackend {
    capabilities: Capabilities,
    options: InferOptions,
}

impl NativeBackend {
    /// A native backend that runs inference with `options`.
    pub fn new(options: InferOptions) -> Self {
        Self {
            capabilities: Capabilities {
                name: "native-statistical".to_owned(),
                inference: true,
                decisions: true,
                deterministic: true,
                typical_latency_ms: 50.0,
                cost_per_call: 0.0,
                accuracy: 0.9,
                available: true,
            },
            options,
        }
    }
}

fn check_evidence(evidence: &[Evidence]) -> Result<(), BackendError> {
    if evidence.is_empty() {
        return Err(BackendError::Failed("decision has no evidence".to_owned()));
    }
    for item in evidence {
        let s = item.score;
        if !(s.mean.is_finite() && s.sd.is_finite() && s.sd >= 0.0) {
            return Err(BackendError::Failed(format!(
                "evidence `{}` is not a valid Gaussian",
                item.label
            )));
        }
    }
    Ok(())
}

impl InferenceBackend for NativeBackend {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn infer(&self, request: &InferenceRequest) -> Result<Posterior, BackendError> {
        let mut session = Session::new(&request.model, self.options.clone())
            .map_err(|e| BackendError::Failed(e.to_string()))?;
        for observation in &request.observations {
            session
                .observe(observation)
                .map_err(|e| BackendError::Failed(e.to_string()))?;
        }
        let result = session.infer();
        let summary = result
            .summaries
            .iter()
            .find(|s| s.name == request.parameter)
            .ok_or_else(|| {
                BackendError::Failed(format!("model has no parameter `{}`", request.parameter))
            })?;
        Ok(Posterior {
            parameter: summary.name.clone(),
            mean: summary.mean,
            sd: summary.sd,
            interval95: (summary.q2_5, summary.q97_5),
            converged: residual_of(summary).converged,
        })
    }
}

impl DecisionBackend for NativeBackend {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, BackendError> {
        check_evidence(&request.evidence)?;
        let evidence = &request.evidence;
        let output = match &request.kind {
            DecisionKind::Binary { threshold } => DecisionOutput::Binary {
                p: tail_above(evidence[0].score, *threshold),
            },
            DecisionKind::Categorical => {
                let top = evidence
                    .iter()
                    .map(|e| e.score.mean)
                    .fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = evidence
                    .iter()
                    .map(|e| (e.score.mean - top).exp())
                    .collect();
                let total: f64 = weights.iter().sum();
                DecisionOutput::Categorical {
                    probs: evidence
                        .iter()
                        .zip(&weights)
                        .map(|(e, w)| (e.label.clone(), w / total))
                        .collect(),
                }
            }
            DecisionKind::Ranking => {
                let mut ranked: Vec<&Evidence> = evidence.iter().collect();
                ranked.sort_by(|a, b| b.score.mean.total_cmp(&a.score.mean));
                DecisionOutput::Ranking {
                    order: ranked.iter().map(|e| e.label.clone()).collect(),
                }
            }
            DecisionKind::Score => DecisionOutput::Score {
                mean: evidence[0].score.mean,
                sd: evidence[0].score.sd,
            },
            DecisionKind::MultiLabel { threshold } => DecisionOutput::MultiLabel {
                probs: evidence
                    .iter()
                    .map(|e| (e.label.clone(), tail_above(e.score, *threshold)))
                    .collect(),
            },
        };
        output
            .validate()
            .map_err(|e| BackendError::Failed(e.to_string()))?;
        Ok(output)
    }
}
