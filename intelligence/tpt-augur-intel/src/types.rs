//! Backend-independent request, response and capability types.
//!
//! Everything here is plain data with serde support, so requests and results can cross a process
//! or network boundary unchanged. No type names a model provider or vendor.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A Gaussian summary of one real-valued quantity: a posterior, or a score with its uncertainty.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gaussian {
    pub mean: f64,
    /// Standard deviation; must be finite and non-negative.
    pub sd: f64,
}

/// Canonical posterior for one model parameter.
///
/// This is the shape that results are normalised into. The Axiom representation is not in this
/// workspace yet, so this type stands in for it until it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Posterior {
    pub parameter: String,
    pub mean: f64,
    pub sd: f64,
    /// Central 95% interval as `(lower, upper)`.
    pub interval95: (f64, f64),
    /// Whether the chains agree and the effective sample size is adequate.
    pub converged: bool,
}

impl Posterior {
    /// The posterior as a [`Gaussian`].
    pub fn gaussian(&self) -> Gaussian {
        Gaussian {
            mean: self.mean,
            sd: self.sd,
        }
    }
}

/// Ask a backend for the posterior of one parameter of an Augur model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceRequest {
    /// Augur model source, without observations.
    pub model: String,
    /// `observe ...` statements appended to the model before inference.
    pub observations: Vec<String>,
    /// The parameter whose posterior is wanted.
    pub parameter: String,
}

/// One scored option, used as input to a decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub label: String,
    pub score: Gaussian,
}

/// The kind of structured decision being requested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DecisionKind {
    /// Is the first evidence's quantity above `threshold`? Answers `true` or `false`.
    Binary { threshold: f64 },
    /// Which evidence label is most likely best?
    Categorical,
    /// Order the evidence labels from best to worst.
    Ranking,
    /// Report the first evidence's score.
    Score,
    /// For each evidence label independently: is its score above `threshold`?
    MultiLabel { threshold: f64 },
}

/// A structured question posed to a decision backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    pub question: String,
    pub kind: DecisionKind,
    pub evidence: Vec<Evidence>,
}

/// A backend's answer to a [`DecisionRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionOutput {
    /// Probability that the binary question holds.
    Binary { p: f64 },
    /// Probability of each label. Must sum to one.
    Categorical { probs: Vec<(String, f64)> },
    /// Labels from best to worst.
    Ranking { order: Vec<String> },
    /// Estimated value with its standard deviation.
    Score { mean: f64, sd: f64 },
    /// Independent probability for each label.
    MultiLabel { probs: Vec<(String, f64)> },
}

/// Why a backend output is not a valid probabilistic answer.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum OutputError {
    #[error("{0} is not finite")]
    NonFinite(&'static str),
    #[error("probability {0} is outside [0, 1]")]
    OutOfRange(f64),
    #[error("categorical probabilities sum to {0}, expected 1")]
    NotNormalised(f64),
    #[error("output has no labels")]
    Empty,
    #[error("duplicate label `{0}`")]
    DuplicateLabel(String),
    #[error("standard deviation {0} is negative")]
    NegativeSd(f64),
}

fn check_probability(p: f64) -> Result<(), OutputError> {
    if !p.is_finite() {
        Err(OutputError::NonFinite("probability"))
    } else if !(0.0..=1.0).contains(&p) {
        Err(OutputError::OutOfRange(p))
    } else {
        Ok(())
    }
}

fn check_labelled(probs: &[(String, f64)]) -> Result<(), OutputError> {
    if probs.is_empty() {
        return Err(OutputError::Empty);
    }
    let mut seen = BTreeSet::new();
    for (label, p) in probs {
        check_probability(*p)?;
        if !seen.insert(label.as_str()) {
            return Err(OutputError::DuplicateLabel(label.clone()));
        }
    }
    Ok(())
}

impl DecisionOutput {
    /// Check that the output is a well-formed probabilistic answer.
    ///
    /// Probabilities must be finite and in `[0, 1]`, categorical probabilities must sum to one,
    /// labels must be unique and non-empty, and standard deviations must be non-negative.
    pub fn validate(&self) -> Result<(), OutputError> {
        match self {
            Self::Binary { p } => check_probability(*p),
            Self::Score { mean, sd } => {
                if !mean.is_finite() {
                    Err(OutputError::NonFinite("mean"))
                } else if !sd.is_finite() {
                    Err(OutputError::NonFinite("sd"))
                } else if *sd < 0.0 {
                    Err(OutputError::NegativeSd(*sd))
                } else {
                    Ok(())
                }
            }
            Self::Ranking { order } => {
                if order.is_empty() {
                    return Err(OutputError::Empty);
                }
                let mut seen = BTreeSet::new();
                for label in order {
                    if !seen.insert(label.as_str()) {
                        return Err(OutputError::DuplicateLabel(label.clone()));
                    }
                }
                Ok(())
            }
            Self::Categorical { probs } => {
                check_labelled(probs)?;
                let sum: f64 = probs.iter().map(|(_, p)| *p).sum();
                if (sum - 1.0).abs() > 1e-6 {
                    Err(OutputError::NotNormalised(sum))
                } else {
                    Ok(())
                }
            }
            Self::MultiLabel { probs } => check_labelled(probs),
        }
    }

    /// How sure the backend is, in `[0, 1]`, or `None` when the output carries no confidence.
    ///
    /// * Binary: `|2p - 1|`, so `0.5` gives 0 and `0` or `1` give 1.
    /// * Categorical: the largest label probability.
    /// * Multi-label: the weakest `|2p - 1|` over its labels.
    /// * Score: `1 / (1 + sd)`, so a tighter estimate is more confident.
    /// * Ranking: `None`, because an order carries no probability.
    pub fn confidence(&self) -> Option<f64> {
        match self {
            Self::Binary { p } => Some((2.0 * p - 1.0).abs()),
            Self::Categorical { probs } => probs.iter().map(|(_, p)| *p).reduce(f64::max),
            Self::Ranking { .. } => None,
            Self::Score { sd, .. } => Some(1.0 / (1.0 + sd)),
            Self::MultiLabel { probs } => probs
                .iter()
                .map(|(_, p)| (2.0 * p - 1.0).abs())
                .reduce(f64::min),
        }
    }

    /// Whether this output is the right shape for a request of `kind`.
    pub fn answers(&self, kind: &DecisionKind) -> bool {
        matches!(
            (self, kind),
            (Self::Binary { .. }, DecisionKind::Binary { .. })
                | (Self::Categorical { .. }, DecisionKind::Categorical)
                | (Self::Ranking { .. }, DecisionKind::Ranking)
                | (Self::Score { .. }, DecisionKind::Score)
                | (Self::MultiLabel { .. }, DecisionKind::MultiLabel { .. })
        )
    }
}

/// What a backend declares about itself. Selection reads these values; they are declarations, not
/// measurements. Measured figures come from the benchmark helpers in [`crate::metrics`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    pub name: String,
    /// Can answer [`InferenceRequest`]s.
    pub inference: bool,
    /// Can answer [`DecisionRequest`]s.
    pub decisions: bool,
    /// Same request always gives the same answer.
    pub deterministic: bool,
    /// Declared typical latency per call, in milliseconds.
    pub typical_latency_ms: f64,
    /// Declared cost per call, in the caller's unit.
    pub cost_per_call: f64,
    /// Declared accuracy in `[0, 1]`.
    pub accuracy: f64,
    /// Whether the backend is currently reachable.
    pub available: bool,
}

/// Why a backend could not answer.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BackendError {
    #[error("backend unavailable: {0}")]
    Unavailable(String),
    #[error("request not supported: {0}")]
    Unsupported(String),
    #[error("malformed output: {0}")]
    Malformed(String),
    #[error("backend failed: {0}")]
    Failed(String),
}
