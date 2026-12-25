//! Bayesian primitives: conjugate updates, posterior prediction, evidence combination,
//! pooling, decision composition and uncertainty propagation.
//!
//! Every function takes slices or scalars and returns scalars, so none of them allocate.

use std::f64::consts::SQRT_2;

use crate::types::Gaussian;

/// Probabilities are clamped to `[EPS, 1 - EPS]` before taking logits, so the logit is finite.
const EPS: f64 = 1e-12;

/// Standard normal cumulative distribution function. Uses the Abramowitz & Stegun 7.1.26 erf
/// approximation, with absolute error below 1.5e-7.
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / SQRT_2))
}

fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// Log-odds of a probability.
pub fn logit(p: f64) -> f64 {
    let p = p.clamp(EPS, 1.0 - EPS);
    (p / (1.0 - p)).ln()
}

/// Inverse of [`logit`].
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `P(X > threshold)` for `X ~ Gaussian`. A zero standard deviation gives a step: 1, 0, or 0.5 at
/// the threshold itself.
pub fn tail_above(score: Gaussian, threshold: f64) -> f64 {
    if score.sd > 0.0 {
        normal_cdf((score.mean - threshold) / score.sd)
    } else if score.mean > threshold {
        1.0
    } else if score.mean < threshold {
        0.0
    } else {
        0.5
    }
}

/// Combine posteriors from independent sources that each started from the same `prior`.
///
/// Each source adds its evidence on the log-odds scale and the prior is counted once, which is
/// the standard combination for conditionally independent evidence. With no sources the result is
/// the prior.
pub fn bayes_combine(prior: f64, posteriors: &[f64]) -> f64 {
    let base = logit(prior);
    let shift: f64 = posteriors.iter().map(|&p| logit(p) - base).sum();
    sigmoid(base + shift)
}

/// Weighted arithmetic mean of probabilities. `None` for empty input, mismatched lengths, or
/// non-positive total weight.
pub fn linear_pool(probs: &[f64], weights: &[f64]) -> Option<f64> {
    let total = pool_weight(probs, weights)?;
    Some(probs.iter().zip(weights).map(|(p, w)| p * w).sum::<f64>() / total)
}

/// Weighted geometric pool of probabilities, normalised on the log-odds scale. Same `None` cases as
/// [`linear_pool`].
pub fn log_pool(probs: &[f64], weights: &[f64]) -> Option<f64> {
    let total = pool_weight(probs, weights)?;
    let mean_logit: f64 = probs
        .iter()
        .zip(weights)
        .map(|(p, w)| w * logit(*p))
        .sum::<f64>()
        / total;
    Some(sigmoid(mean_logit))
}

fn pool_weight(probs: &[f64], weights: &[f64]) -> Option<f64> {
    if probs.is_empty() || probs.len() != weights.len() {
        return None;
    }
    let total: f64 = weights.iter().sum();
    (total > 0.0 && total.is_finite()).then_some(total)
}

/// Probability that every one of several independent conditions holds.
pub fn probability_all(probs: &[f64]) -> f64 {
    probs.iter().copied().product()
}

/// Probability that at least one of several independent conditions holds. Empty input gives 0.
pub fn probability_any(probs: &[f64]) -> f64 {
    1.0 - probs.iter().map(|p| 1.0 - p).product::<f64>()
}

impl Gaussian {
    /// The distribution of `a * X + b`.
    pub fn affine(self, a: f64, b: f64) -> Gaussian {
        Gaussian {
            mean: a * self.mean + b,
            sd: (a * self.sd).abs(),
        }
    }

    /// The distribution of `X + Y` for independent `X` and `Y`.
    pub fn add_independent(self, other: Gaussian) -> Gaussian {
        Gaussian {
            mean: self.mean + other.mean,
            sd: self.sd.hypot(other.sd),
        }
    }

    /// The product `X * Y` for independent `X` and `Y`.
    ///
    /// The mean and variance are exact. The result is returned as a Gaussian, which is an
    /// approximation: the true product is not Gaussian.
    pub fn multiply_independent(self, other: Gaussian) -> Gaussian {
        let (m1, v1) = (self.mean, self.sd * self.sd);
        let (m2, v2) = (other.mean, other.sd * other.sd);
        Gaussian {
            mean: m1 * m2,
            sd: (m1 * m1 * v2 + m2 * m2 * v1 + v1 * v2).sqrt(),
        }
    }
}

/// Conjugate update of a Normal prior on the mean, with known observation noise. Returns the prior
/// unchanged when either standard deviation is not positive.
pub fn normal_normal_update(prior: Gaussian, observation: f64, observation_sd: f64) -> Gaussian {
    let usable = |sd: f64| sd.is_finite() && sd > 0.0;
    if !usable(observation_sd) || !usable(prior.sd) {
        return prior;
    }
    let prior_precision = 1.0 / (prior.sd * prior.sd);
    let data_precision = 1.0 / (observation_sd * observation_sd);
    let precision = prior_precision + data_precision;
    Gaussian {
        mean: (prior_precision * prior.mean + data_precision * observation) / precision,
        sd: (1.0 / precision).sqrt(),
    }
}

/// Conjugate update of a Beta prior on a success probability. Returns `None` when the prior
/// parameters are not positive or there are more successes than trials.
pub fn beta_binomial_update(
    alpha: f64,
    beta: f64,
    successes: u64,
    trials: u64,
) -> Option<(f64, f64)> {
    if alpha <= 0.0 || beta <= 0.0 || successes > trials {
        return None;
    }
    Some((alpha + successes as f64, beta + (trials - successes) as f64))
}

/// Predictive probability of success under a Beta(alpha, beta) posterior.
pub fn beta_predictive_success(alpha: f64, beta: f64) -> f64 {
    alpha / (alpha + beta)
}

/// Posterior predictive for a new Normal observation with known noise `observation_sd`: the mean is
/// unchanged and the spread includes both parameter uncertainty and observation noise.
pub fn posterior_predictive_normal(posterior: Gaussian, observation_sd: f64) -> Gaussian {
    Gaussian {
        mean: posterior.mean,
        sd: posterior.sd.hypot(observation_sd),
    }
}
