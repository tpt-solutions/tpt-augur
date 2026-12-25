//! Orchestration: combining several backends, cascading from cheap to expensive, falling back on
//! failure, caching, batch and parallel evaluation, and streaming.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::backend::DecisionBackend;
use crate::policy::{decide_verdict, HumanReview, Policy, Verdict, Verifier};
use crate::primitives::linear_pool;
use crate::types::{BackendError, Capabilities, DecisionKind, DecisionOutput, DecisionRequest};

/// Check a backend's answer: a malformed output becomes [`BackendError::Malformed`].
fn checked(result: Result<DecisionOutput, BackendError>) -> Result<DecisionOutput, BackendError> {
    let output = result?;
    output
        .validate()
        .map_err(|e| BackendError::Malformed(e.to_string()))?;
    Ok(output)
}

/// Where a cascade stopped and what it decided.
#[derive(Debug, Clone, PartialEq)]
pub struct Staged {
    pub verdict: Verdict,
    /// Index of the stage that produced the verdict. Equals the number of stages when a human
    /// reviewer decided.
    pub stage: usize,
    /// Whether a human reviewer produced the verdict.
    pub reviewed: bool,
}

/// Try backends from cheapest to most capable. A stage that commits (its verdict is `Choose` or
/// `Value`) ends the cascade. A stage that abstains or escalates passes the question to the next
/// stage, and a stage that errors is skipped. If the last stage escalates and a reviewer is given,
/// the reviewer decides.
///
/// Returns an error only when every stage errors and none produced a verdict.
pub fn cascade(
    stages: &[&dyn DecisionBackend],
    request: &DecisionRequest,
    policy: &Policy,
    verifier: Option<&dyn Verifier>,
    reviewer: Option<&dyn HumanReview>,
) -> Result<Staged, BackendError> {
    if stages.is_empty() {
        return Err(BackendError::Unavailable(
            "cascade has no stages".to_owned(),
        ));
    }
    let mut last_error = None;
    let mut last_verdict = None;
    for (stage, backend) in stages.iter().enumerate() {
        match checked(backend.decide(request)) {
            Err(error) => last_error = Some(error),
            Ok(output) => {
                let verdict = decide_verdict(request, &output, policy, verifier);
                if matches!(verdict, Verdict::Choose(_) | Verdict::Value(_)) {
                    return Ok(Staged {
                        verdict,
                        stage,
                        reviewed: false,
                    });
                }
                last_verdict = Some((verdict, stage));
            }
        }
    }
    match last_verdict {
        None => {
            Err(last_error
                .unwrap_or_else(|| BackendError::Unavailable("no stage answered".to_owned())))
        }
        Some((verdict, stage)) => {
            if let (Verdict::Escalate, Some(reviewer)) = (&verdict, reviewer) {
                return Ok(Staged {
                    verdict: reviewer.review(request),
                    stage: stages.len(),
                    reviewed: true,
                });
            }
            Ok(Staged {
                verdict,
                stage,
                reviewed: false,
            })
        }
    }
}

/// Return the first backend's valid answer. Backends that error are skipped. If every backend
/// fails, the last error is returned.
pub fn fallback(
    backends: &[&dyn DecisionBackend],
    request: &DecisionRequest,
) -> Result<DecisionOutput, BackendError> {
    let mut last = BackendError::Unavailable("no backends configured".to_owned());
    for backend in backends {
        match checked(backend.decide(request)) {
            Ok(output) => return Ok(output),
            Err(error) => last = error,
        }
    }
    Err(last)
}

/// Pool several backends' probabilities with weights (a linear opinion pool).
///
/// Supports binary and categorical requests. Categorical members must report the same labels in
/// the same order.
pub fn ensemble(
    members: &[(&dyn DecisionBackend, f64)],
    request: &DecisionRequest,
) -> Result<DecisionOutput, BackendError> {
    let mut outputs = Vec::with_capacity(members.len());
    for (backend, weight) in members {
        outputs.push((checked(backend.decide(request))?, *weight));
    }
    let weights: Vec<f64> = outputs.iter().map(|(_, w)| *w).collect();
    let weight_error =
        || BackendError::Failed("ensemble weights must sum to a positive value".to_owned());
    match &request.kind {
        DecisionKind::Binary { .. } => {
            let mut probs = Vec::with_capacity(outputs.len());
            for (output, _) in &outputs {
                match output {
                    DecisionOutput::Binary { p } => probs.push(*p),
                    other => {
                        return Err(BackendError::Malformed(format!(
                            "expected a binary answer, got {other:?}"
                        )))
                    }
                }
            }
            let p = linear_pool(&probs, &weights).ok_or_else(weight_error)?;
            Ok(DecisionOutput::Binary { p })
        }
        DecisionKind::Categorical => {
            let mut tables = Vec::with_capacity(outputs.len());
            for (output, _) in &outputs {
                match output {
                    DecisionOutput::Categorical { probs } => tables.push(probs),
                    other => {
                        return Err(BackendError::Malformed(format!(
                            "expected a categorical answer, got {other:?}"
                        )))
                    }
                }
            }
            let first = tables
                .first()
                .ok_or_else(|| BackendError::Failed("ensemble has no members".to_owned()))?;
            let same_labels = tables.iter().all(|t| {
                t.len() == first.len() && t.iter().zip(first.iter()).all(|(a, b)| a.0 == b.0)
            });
            if !same_labels {
                return Err(BackendError::Malformed(
                    "ensemble members disagree on labels".to_owned(),
                ));
            }
            let mut pooled = Vec::with_capacity(first.len());
            for (i, (label, _)) in first.iter().enumerate() {
                let column: Vec<f64> = tables.iter().map(|t| t[i].1).collect();
                let p = linear_pool(&column, &weights).ok_or_else(weight_error)?;
                pooled.push((label.clone(), p));
            }
            Ok(DecisionOutput::Categorical { probs: pooled })
        }
        _ => Err(BackendError::Unsupported(
            "ensembles pool binary and categorical decisions".to_owned(),
        )),
    }
}

/// Wraps a backend with an in-memory cache keyed by the serialised request. Only successful answers
/// are cached.
pub struct CachedBackend<B: DecisionBackend> {
    inner: B,
    capabilities: Capabilities,
    cache: Mutex<HashMap<String, DecisionOutput>>,
    hits: AtomicU64,
}

impl<B: DecisionBackend> CachedBackend<B> {
    pub fn new(inner: B) -> Self {
        let mut capabilities = inner.capabilities().clone();
        capabilities.name = format!("cached({})", capabilities.name);
        Self {
            inner,
            capabilities,
            cache: Mutex::new(HashMap::new()),
            hits: AtomicU64::new(0),
        }
    }

    /// How many requests were answered from the cache.
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }
}

impl<B: DecisionBackend> DecisionBackend for CachedBackend<B> {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, BackendError> {
        let key =
            serde_json::to_string(request).map_err(|e| BackendError::Failed(e.to_string()))?;
        let cached = self
            .cache
            .lock()
            .expect("cache lock poisoned")
            .get(&key)
            .cloned();
        if let Some(output) = cached {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(output);
        }
        let output = self.inner.decide(request)?;
        self.cache
            .lock()
            .expect("cache lock poisoned")
            .insert(key, output.clone());
        Ok(output)
    }
}

/// Answer requests one after another, keeping their order.
pub fn decide_batch(
    backend: &dyn DecisionBackend,
    requests: &[DecisionRequest],
) -> Vec<Result<DecisionOutput, BackendError>> {
    requests.iter().map(|r| backend.decide(r)).collect()
}

/// Answer requests on up to `threads` worker threads, keeping their order. Requests are independent,
/// so the results match [`decide_batch`].
pub fn decide_parallel(
    backend: &dyn DecisionBackend,
    requests: &[DecisionRequest],
    threads: usize,
) -> Vec<Result<DecisionOutput, BackendError>> {
    if requests.is_empty() {
        return Vec::new();
    }
    let threads = threads.clamp(1, requests.len());
    let chunk = requests.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let workers: Vec<_> = requests
            .chunks(chunk)
            .map(|part| scope.spawn(move || decide_batch(backend, part)))
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("decision worker panicked"))
            .collect()
    })
}

/// A lazy stream of decisions: each request is answered only when the iterator is advanced.
pub struct DecisionStream<'a, I> {
    backend: &'a dyn DecisionBackend,
    requests: I,
}

/// Stream answers for requests as they arrive from `requests`.
pub fn stream<'a, I>(
    backend: &'a dyn DecisionBackend,
    requests: I,
) -> DecisionStream<'a, I::IntoIter>
where
    I: IntoIterator<Item = DecisionRequest>,
{
    DecisionStream {
        backend,
        requests: requests.into_iter(),
    }
}

impl<I: Iterator<Item = DecisionRequest>> Iterator for DecisionStream<'_, I> {
    type Item = Result<DecisionOutput, BackendError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.requests
            .next()
            .map(|request| checked(self.backend.decide(&request)))
    }
}

/// A human review queue. Escalated questions are recorded here and return
/// [`Verdict::Escalate`] until a person answers them outside this crate.
#[derive(Debug, Default)]
pub struct ReviewQueue {
    pending: Mutex<Vec<String>>,
}

impl ReviewQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Questions waiting for a person, in the order they were escalated.
    pub fn pending(&self) -> Vec<String> {
        self.pending.lock().expect("queue lock poisoned").clone()
    }
}

impl HumanReview for ReviewQueue {
    fn review(&self, request: &DecisionRequest) -> Verdict {
        self.pending
            .lock()
            .expect("queue lock poisoned")
            .push(request.question.clone());
        Verdict::Escalate
    }
}
