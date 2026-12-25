//! Deterministic policies over probabilistic outputs: when to answer, abstain, or escalate.

use crate::types::{DecisionOutput, DecisionRequest};

/// What the system does with a decision.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Commit to these labels. One label for binary, categorical and ranking answers; the selected
    /// set for multi-label answers.
    Choose(Vec<String>),
    /// Commit to a numerical value (a score).
    Value(f64),
    /// Decline to answer.
    Abstain,
    /// Hand the decision to a person or a stronger backend.
    Escalate,
}

/// What to do when confidence is too low, or cannot be established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowConfidence {
    Abstain,
    Escalate,
}

/// A deterministic rule over probabilistic outputs. The same output always gives the same verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    /// Minimum [`DecisionOutput::confidence`] needed to commit to an answer.
    pub min_confidence: f64,
    pub on_low_confidence: LowConfidence,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            min_confidence: 0.8,
            on_low_confidence: LowConfidence::Abstain,
        }
    }
}

impl Policy {
    /// The verdict for a low-confidence or unverified decision.
    pub fn low_path(&self) -> Verdict {
        match self.on_low_confidence {
            LowConfidence::Abstain => Verdict::Abstain,
            LowConfidence::Escalate => Verdict::Escalate,
        }
    }

    /// Turn a validated output into a verdict.
    ///
    /// Outputs without a confidence (rankings), and outputs below `min_confidence`, take the low
    /// path. A binary answer is `true` when `p > 0.5`. A categorical answer is the most likely
    /// label, with ties going to the earlier label.
    pub fn resolve(&self, output: &DecisionOutput) -> Verdict {
        let confident = output
            .confidence()
            .is_some_and(|c| c >= self.min_confidence);
        if !confident {
            return self.low_path();
        }
        match output {
            DecisionOutput::Binary { p } => {
                let label = if *p > 0.5 { "true" } else { "false" };
                Verdict::Choose(vec![label.to_owned()])
            }
            DecisionOutput::Categorical { probs } => {
                let best = probs
                    .iter()
                    .reduce(|best, cur| if cur.1 > best.1 { cur } else { best });
                match best {
                    Some((label, _)) => Verdict::Choose(vec![label.clone()]),
                    None => self.low_path(),
                }
            }
            DecisionOutput::Score { mean, .. } => Verdict::Value(*mean),
            DecisionOutput::MultiLabel { probs } => Verdict::Choose(
                probs
                    .iter()
                    .filter(|(_, p)| *p >= 0.5)
                    .map(|(label, _)| label.clone())
                    .collect(),
            ),
            // Rankings carry no confidence, so they never reach this arm.
            DecisionOutput::Ranking { .. } => self.low_path(),
        }
    }
}

/// A deterministic check run on a backend's output before its verdict is trusted, for example a
/// physical bound or a database constraint.
pub trait Verifier: Send + Sync {
    fn verify(&self, request: &DecisionRequest, output: &DecisionOutput) -> bool;
}

impl<F> Verifier for F
where
    F: Fn(&DecisionRequest, &DecisionOutput) -> bool + Send + Sync,
{
    fn verify(&self, request: &DecisionRequest, output: &DecisionOutput) -> bool {
        self(request, output)
    }
}

/// A person (or a process standing in for one) who decides escalated questions.
pub trait HumanReview: Send + Sync {
    fn review(&self, request: &DecisionRequest) -> Verdict;
}

/// Turn one validated output into a verdict: verification first, then the policy.
///
/// An output that fails verification takes the policy's low path, so an unverified answer is never
/// committed to.
pub fn decide_verdict(
    request: &DecisionRequest,
    output: &DecisionOutput,
    policy: &Policy,
    verifier: Option<&dyn Verifier>,
) -> Verdict {
    if let Some(verifier) = verifier {
        if !verifier.verify(request, output) {
            return policy.low_path();
        }
    }
    policy.resolve(output)
}
