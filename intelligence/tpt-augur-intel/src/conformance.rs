//! Conformance suites. Any backend, including a third-party one, can be run through these checks
//! before it is trusted.
//!
//! The decision suite checks output types and probability validity, confidence semantics, policy
//! abstention, reproducibility, edge cases (no panics), and that the declared capabilities match
//! the behaviour. Malformed replies from an engine are rejected by [`crate::wire::WireBackend`],
//! and its tests check that directly.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::backend::{DecisionBackend, InferenceBackend};
use crate::policy::{LowConfidence, Policy, Verdict};
use crate::types::{BackendError, DecisionOutput, DecisionRequest, InferenceRequest, Posterior};

/// One named check and its outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

impl Check {
    fn new(name: &'static str, failures: &[String]) -> Self {
        Self {
            name,
            passed: failures.is_empty(),
            detail: if failures.is_empty() {
                "ok".to_owned()
            } else {
                failures.join("; ")
            },
        }
    }
}

/// Whether every check in a suite passed.
pub fn all_passed(checks: &[Check]) -> bool {
    checks.iter().all(|c| c.passed)
}

fn answer(
    backend: &dyn DecisionBackend,
    probe: &DecisionRequest,
) -> Result<DecisionOutput, BackendError> {
    // A panicking backend is a conformance failure, not a crash of the suite.
    catch_unwind(AssertUnwindSafe(|| backend.decide(probe)))
        .unwrap_or_else(|_| Err(BackendError::Failed("backend panicked".to_owned())))
}

/// Run the decision checks over `probes`. Include degenerate probes (zero spread, a single label,
/// a threshold equal to the mean) so the edge-case check has something to exercise.
pub fn decision_suite(backend: &dyn DecisionBackend, probes: &[DecisionRequest]) -> Vec<Check> {
    let caps = backend.capabilities();
    let results: Vec<_> = probes.iter().map(|p| answer(backend, p)).collect();

    if !caps.decisions {
        // A backend that declares no decision support must refuse every probe as unsupported.
        let failures: Vec<String> = probes
            .iter()
            .zip(&results)
            .filter(|(_, r)| !matches!(r, Err(BackendError::Unsupported(_))))
            .map(|(p, _)| format!("`{}` was not refused as unsupported", p.question))
            .collect();
        return vec![Check::new("declared_capabilities", &failures)];
    }

    let mut checks = Vec::new();

    let failures: Vec<String> = probes
        .iter()
        .zip(&results)
        .filter_map(|(p, r)| match r {
            Ok(o) if !o.answers(&p.kind) => {
                Some(format!("`{}` answered with the wrong shape", p.question))
            }
            _ => None,
        })
        .collect();
    checks.push(Check::new("output_type", &failures));

    let failures: Vec<String> = probes
        .iter()
        .zip(&results)
        .filter_map(|(p, r)| match r {
            Ok(o) => o.validate().err().map(|e| format!("`{}`: {e}", p.question)),
            Err(_) => None,
        })
        .collect();
    checks.push(Check::new("probability_normalisation", &failures));

    let failures: Vec<String> = probes
        .iter()
        .zip(&results)
        .filter_map(|(p, r)| match r {
            Ok(o) => o
                .confidence()
                .filter(|c| !(0.0..=1.0).contains(c) || !c.is_finite())
                .map(|c| format!("`{}` has confidence {c}", p.question)),
            Err(_) => None,
        })
        .collect();
    checks.push(Check::new("confidence_semantics", &failures));

    let failures = abstention_failures(&results);
    checks.push(Check::new("abstention_behaviour", &failures));

    let mut failures = Vec::new();
    if caps.deterministic {
        for (probe, first) in probes.iter().zip(&results) {
            if let Ok(first) = first {
                match answer(backend, probe) {
                    Ok(second) if &second == first => {}
                    _ => failures.push(format!(
                        "`{}` changed between identical calls",
                        probe.question
                    )),
                }
            }
        }
    }
    checks.push(Check::new("reproducibility", &failures));

    let failures: Vec<String> = probes
        .iter()
        .zip(&results)
        .filter_map(|(p, r)| match r {
            Err(BackendError::Failed(msg)) if msg == "backend panicked" => {
                Some(format!("`{}` panicked", p.question))
            }
            _ => None,
        })
        .collect();
    checks.push(Check::new("edge_cases_do_not_panic", &failures));

    checks
}

/// A policy that demands more confidence than any output can have must abstain on every answer, and
/// a policy that demands none must commit to every answer that carries a confidence.
fn abstention_failures(results: &[Result<DecisionOutput, BackendError>]) -> Vec<String> {
    let strict = Policy {
        min_confidence: 1.5,
        on_low_confidence: LowConfidence::Abstain,
    };
    let lenient = Policy {
        min_confidence: 0.0,
        on_low_confidence: LowConfidence::Abstain,
    };
    let mut failures = Vec::new();
    for output in results.iter().flatten() {
        if strict.resolve(output) != Verdict::Abstain {
            failures.push("strict policy committed to an answer".to_owned());
        }
        if output.confidence().is_some() && lenient.resolve(output) == Verdict::Abstain {
            failures.push("lenient policy abstained on a confident answer".to_owned());
        }
    }
    failures.truncate(5);
    failures
}

/// Run the inference checks over `requests`.
pub fn inference_suite(
    backend: &dyn InferenceBackend,
    requests: &[InferenceRequest],
) -> Vec<Check> {
    let caps = backend.capabilities();
    let results: Vec<Result<Posterior, BackendError>> = requests
        .iter()
        .map(|r| {
            catch_unwind(AssertUnwindSafe(|| backend.infer(r)))
                .unwrap_or_else(|_| Err(BackendError::Failed("backend panicked".to_owned())))
        })
        .collect();

    if !caps.inference {
        let failures: Vec<String> = requests
            .iter()
            .zip(&results)
            .filter(|(_, r)| !matches!(r, Err(BackendError::Unsupported(_))))
            .map(|(r, _)| format!("`{}` was not refused as unsupported", r.parameter))
            .collect();
        return vec![Check::new("declared_capabilities", &failures)];
    }

    let mut checks = Vec::new();

    let failures: Vec<String> = requests
        .iter()
        .zip(&results)
        .filter_map(|(req, r)| match r {
            Ok(p) if p.parameter != req.parameter => Some(format!(
                "asked for `{}`, got `{}`",
                req.parameter, p.parameter
            )),
            _ => None,
        })
        .collect();
    checks.push(Check::new("output_type", &failures));

    let failures: Vec<String> = results
        .iter()
        .filter_map(|r| match r {
            Ok(p) if !(p.mean.is_finite() && p.sd.is_finite() && p.sd >= 0.0) => {
                Some(format!("`{}` has invalid mean or sd", p.parameter))
            }
            Ok(p) if p.interval95.0 > p.interval95.1 => {
                Some(format!("`{}` has an inverted interval", p.parameter))
            }
            _ => None,
        })
        .collect();
    checks.push(Check::new("posterior_validity", &failures));

    let mut failures = Vec::new();
    if caps.deterministic {
        for (req, first) in requests.iter().zip(&results) {
            if let Ok(first) = first {
                match backend.infer(req) {
                    Ok(second) if &second == first => {}
                    _ => failures.push(format!(
                        "`{}` changed between identical calls",
                        req.parameter
                    )),
                }
            }
        }
    }
    checks.push(Check::new("reproducibility", &failures));

    checks
}
