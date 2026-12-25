//! Calibration, agreement and timing measurements.

use std::time::{Duration, Instant};

use crate::backend::DecisionBackend;
use crate::policy::{Policy, Verdict};
use crate::types::DecisionRequest;

/// Mean squared error between predicted `P(true)` and the observed outcome. Lower is better, 0 is
/// perfect. `None` for empty input or mismatched lengths.
pub fn brier_score(probs: &[f64], outcomes: &[bool]) -> Option<f64> {
    if probs.is_empty() || probs.len() != outcomes.len() {
        return None;
    }
    let total: f64 = probs
        .iter()
        .zip(outcomes)
        .map(|(p, &o)| {
            let y = if o { 1.0 } else { 0.0 };
            (p - y) * (p - y)
        })
        .sum();
    Some(total / probs.len() as f64)
}

/// Expected calibration error of predicted `P(true)`, over `bins` equal-width bins. It is the
/// bin-weighted gap between mean prediction and observed frequency. `None` for empty input,
/// mismatched lengths, or zero bins.
pub fn expected_calibration_error(probs: &[f64], outcomes: &[bool], bins: usize) -> Option<f64> {
    if bins == 0 || probs.is_empty() || probs.len() != outcomes.len() {
        return None;
    }
    let mut count = vec![0usize; bins];
    let mut sum_pred = vec![0.0f64; bins];
    let mut sum_true = vec![0.0f64; bins];
    for (&p, &o) in probs.iter().zip(outcomes) {
        let p = p.clamp(0.0, 1.0);
        let bin = ((p * bins as f64) as usize).min(bins - 1);
        count[bin] += 1;
        sum_pred[bin] += p;
        if o {
            sum_true[bin] += 1.0;
        }
    }
    let n = probs.len() as f64;
    let ece = (0..bins)
        .filter(|&b| count[b] > 0)
        .map(|b| {
            let c = count[b] as f64;
            ((sum_pred[b] / c) - (sum_true[b] / c)).abs() * c / n
        })
        .sum();
    Some(ece)
}

/// Fraction of probes on which two backends reach the same verdict under `policy`. A probe that
/// either backend fails on counts as a disagreement. `None` when there are no probes.
pub fn agreement(
    a: &dyn DecisionBackend,
    b: &dyn DecisionBackend,
    probes: &[DecisionRequest],
    policy: &Policy,
) -> Option<f64> {
    if probes.is_empty() {
        return None;
    }
    let verdict = |backend: &dyn DecisionBackend, probe: &DecisionRequest| -> Option<Verdict> {
        backend.decide(probe).ok().map(|out| policy.resolve(&out))
    };
    let same = probes
        .iter()
        .filter(|probe| {
            let va = verdict(a, probe);
            va.is_some() && va == verdict(b, probe)
        })
        .count();
    Some(same as f64 / probes.len() as f64)
}

/// Timing of a backend over a fixed workload.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchReport {
    /// Total decisions attempted, counting repeats.
    pub decisions: usize,
    /// Decisions that returned an error.
    pub failures: usize,
    pub elapsed: Duration,
    pub mean_latency_us: f64,
    /// Decisions per second. Zero when the run took no measurable time.
    pub throughput_per_s: f64,
}

/// Run every probe `repeats` times (at least once) and time it. The workload is fixed by its inputs,
/// so two runs of the same backend do the same work; the timings themselves depend on the machine.
pub fn benchmark(
    backend: &dyn DecisionBackend,
    probes: &[DecisionRequest],
    repeats: usize,
) -> BenchReport {
    let repeats = repeats.max(1);
    let mut failures = 0;
    let start = Instant::now();
    for _ in 0..repeats {
        for probe in probes {
            if backend.decide(probe).is_err() {
                failures += 1;
            }
        }
    }
    let elapsed = start.elapsed();
    let decisions = probes.len() * repeats;
    let secs = elapsed.as_secs_f64();
    BenchReport {
        decisions,
        failures,
        elapsed,
        mean_latency_us: if decisions > 0 {
            secs * 1e6 / decisions as f64
        } else {
            0.0
        },
        throughput_per_s: if secs > 0.0 {
            decisions as f64 / secs
        } else {
            0.0
        },
    }
}
