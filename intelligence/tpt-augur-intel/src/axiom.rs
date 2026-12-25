//! Conversions to Axiom types (`tpt-axiom-core`).
//!
//! Posteriors become Axiom distributions, and decision outputs become Axiom decisions. The
//! decisions use Axiom's own [`Decision::from_score`], with the same confidence and threshold rules
//! as [`crate::policy::Policy`]. A binary answer is `true` when `p > 0.5`, and its confidence is
//! `|2p - 1|`. A categorical answer is its most likely label. A score is committed on the
//! `1 / (1 + sd)` confidence. Rankings are not converted: Axiom's `Ranking` needs a confidence per
//! candidate, and a [`crate::types::DecisionOutput::Ranking`] has none.

use thiserror::Error;
use tpt_axiom_core::{
    Categorical, Confidence, Decision, Distribution, InvalidVariance, MultiLabelDecision, Score,
};

use crate::types::{Gaussian, Posterior};

/// Why a value could not be converted to an Axiom type.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum AxiomError {
    #[error("probability {0} is outside [0, 1]")]
    Probability(f64),
    #[error("confidence {0} is outside [0, 1]")]
    Confidence(f64),
    #[error("no outcome has a positive, finite weight")]
    Empty,
    #[error("variance must be non-negative and finite")]
    Variance,
}

impl From<InvalidVariance> for AxiomError {
    fn from(_: InvalidVariance) -> Self {
        Self::Variance
    }
}

fn confidence(value: f64) -> Result<Confidence, AxiomError> {
    Confidence::new(value).map_err(|_| AxiomError::Confidence(value))
}

fn probability(value: f64) -> Result<f64, AxiomError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(AxiomError::Probability(value))
    }
}

/// A Gaussian as an Axiom distribution. A zero spread becomes a constant.
pub fn gaussian(g: Gaussian) -> Result<Distribution<f64>, AxiomError> {
    Ok(Distribution::try_gaussian(g.mean, g.sd * g.sd)?)
}

/// A posterior as an Axiom distribution.
pub fn posterior(p: &Posterior) -> Result<Distribution<f64>, AxiomError> {
    gaussian(p.gaussian())
}

/// A binary probability as an Axiom decision, committed only when its confidence meets
/// `min_confidence`.
pub fn binary_decision(p: f64, min_confidence: f64) -> Result<Decision<bool>, AxiomError> {
    let p = probability(p)?;
    let score = Score::new(p > 0.5, confidence((2.0 * p - 1.0).abs())?);
    Ok(Decision::from_score(score, confidence(min_confidence)?))
}

/// The most likely label of a categorical distribution, as an Axiom decision.
pub fn categorical_decision(
    probs: &[(String, f64)],
    min_confidence: f64,
) -> Result<Decision<String>, AxiomError> {
    let distribution = Categorical::new(probs.iter().cloned()).map_err(|_| AxiomError::Empty)?;
    let (label, p) = distribution.most_likely();
    let score = Score::new(label.clone(), confidence(p.value())?);
    Ok(Decision::from_score(score, confidence(min_confidence)?))
}

/// Independent per-label decisions, as an Axiom multi-label decision.
pub fn multi_label_decision(
    probs: &[(String, f64)],
    min_confidence: f64,
) -> Result<MultiLabelDecision, AxiomError> {
    let threshold = confidence(min_confidence)?;
    let mut decision = MultiLabelDecision::new();
    for (label, p) in probs {
        let p = probability(*p)?;
        let score = Score::new(p >= 0.5, confidence((2.0 * p - 1.0).abs())?);
        decision = decision.with(label.clone(), Decision::from_score(score, threshold));
    }
    Ok(decision)
}

/// A score's mean as an Axiom decision, committed when its `1 / (1 + sd)` confidence meets
/// `min_confidence`.
pub fn score_decision(
    mean: f64,
    sd: f64,
    min_confidence: f64,
) -> Result<Decision<f64>, AxiomError> {
    let score = Score::new(mean, confidence(1.0 / (1.0 + sd))?);
    Ok(Decision::from_score(score, confidence(min_confidence)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{Policy, Verdict};
    use crate::types::DecisionOutput;

    #[test]
    fn posterior_becomes_a_gaussian_distribution() {
        let p = Posterior {
            parameter: "mu".into(),
            mean: 0.25,
            sd: 0.5,
            interval95: (-0.73, 1.23),
            converged: true,
        };
        let d = posterior(&p).unwrap();
        assert_eq!(d, Distribution::gaussian(0.25, 0.25));
        // A zero spread is a constant, not a degenerate Gaussian.
        let point = gaussian(Gaussian { mean: 2.0, sd: 0.0 }).unwrap();
        assert_eq!(point, Distribution::Constant(2.0));
        assert_eq!(
            gaussian(Gaussian {
                mean: 0.0,
                sd: f64::NAN
            }),
            Err(AxiomError::Variance)
        );
    }

    #[test]
    fn binary_decision_agrees_with_the_policy() {
        let policy = Policy {
            min_confidence: 0.6,
            ..Policy::default()
        };
        for p in [0.05, 0.3, 0.5, 0.55, 0.7, 0.95] {
            let axiom = binary_decision(p, policy.min_confidence).unwrap();
            let verdict = policy.resolve(&DecisionOutput::Binary { p });
            match (axiom.committed(), verdict) {
                (Some(value), Verdict::Choose(labels)) => {
                    assert_eq!(
                        labels,
                        vec![if *value { "true" } else { "false" }.to_owned()],
                        "p={p}"
                    );
                }
                (None, Verdict::Abstain) => {}
                (axiom, verdict) => panic!("p={p}: axiom {axiom:?} vs policy {verdict:?}"),
            }
        }
    }

    #[test]
    fn categorical_decision_agrees_with_the_policy() {
        let probs = vec![("a".to_owned(), 0.2), ("b".to_owned(), 0.8)];
        let decision = categorical_decision(&probs, 0.6).unwrap();
        assert_eq!(decision.committed(), Some(&"b".to_owned()));
        let low = categorical_decision(&[("a".into(), 0.5), ("b".into(), 0.5)], 0.6).unwrap();
        assert_eq!(low.committed(), None);
    }

    #[test]
    fn multi_label_and_score_decisions_commit_only_when_confident() {
        let ml = multi_label_decision(&[("x".into(), 0.95), ("y".into(), 0.5)], 0.6).unwrap();
        assert_eq!(ml.value_of("x"), Some(true));
        assert_eq!(ml.value_of("y"), None);
        let score = score_decision(2.5, 0.0, 0.6).unwrap();
        assert_eq!(score.committed(), Some(&2.5));
        assert_eq!(score_decision(2.5, 9.0, 0.6).unwrap().committed(), None);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        assert_eq!(binary_decision(1.5, 0.5), Err(AxiomError::Probability(1.5)));
        assert_eq!(binary_decision(0.5, 2.0), Err(AxiomError::Confidence(2.0)));
        assert_eq!(categorical_decision(&[], 0.5), Err(AxiomError::Empty));
    }
}
