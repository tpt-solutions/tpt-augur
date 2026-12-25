use tpt_augur_intel::backend::{choose, Registry, Requirements};
use tpt_augur_intel::conformance::{all_passed, decision_suite, inference_suite};
use tpt_augur_intel::graph::{DecisionGraph, GraphError};
use tpt_augur_intel::metrics::{agreement, benchmark, brier_score, expected_calibration_error};
use tpt_augur_intel::orchestrate::{
    cascade, decide_batch, decide_parallel, ensemble, fallback, stream, CachedBackend, ReviewQueue,
};
use tpt_augur_intel::primitives::*;
use tpt_augur_intel::{
    BackendError, Capabilities, DecisionBackend, DecisionKind, DecisionOutput, DecisionRequest,
    Evidence, FnTransport, Gaussian, HumanReview, InferenceBackend, InferenceRequest,
    LowConfidence, ModelBuilder, NativeBackend, OutputError, Policy, Posterior, ReferenceBackend,
    Verdict, Verifier, WireBackend,
};
use tpt_augur_runtime::InferOptions;

fn caps(name: &str, accuracy: f64, cost: f64, latency: f64) -> Capabilities {
    Capabilities {
        name: name.to_owned(),
        inference: false,
        decisions: true,
        deterministic: true,
        typical_latency_ms: latency,
        cost_per_call: cost,
        accuracy,
        available: true,
    }
}

fn binary(question: &str, mean: f64, sd: f64) -> DecisionRequest {
    DecisionRequest {
        question: question.to_owned(),
        kind: DecisionKind::Binary { threshold: 0.0 },
        evidence: vec![Evidence {
            label: "x".to_owned(),
            score: Gaussian { mean, sd },
        }],
    }
}

fn scores(question: &str, kind: DecisionKind, items: &[(&str, f64)]) -> DecisionRequest {
    DecisionRequest {
        question: question.to_owned(),
        kind,
        evidence: items
            .iter()
            .map(|(label, mean)| Evidence {
                label: (*label).to_owned(),
                score: Gaussian {
                    mean: *mean,
                    sd: 1.0,
                },
            })
            .collect(),
    }
}

fn native_options() -> InferOptions {
    InferOptions {
        num_chains: 2,
        num_warmup: 500,
        num_samples: 1500,
        seed: 11,
        ..InferOptions::default()
    }
}

fn binary_reference(question: &str, p: f64) -> ReferenceBackend {
    ReferenceBackend::new().with_decision(question, DecisionOutput::Binary { p })
}

// --- primitives -------------------------------------------------------------------------------

#[test]
fn normal_cdf_matches_known_values() {
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-7);
    assert!((normal_cdf(1.0) - 0.841_344_7).abs() < 1e-6);
    assert!((normal_cdf(-1.96) - 0.025).abs() < 1e-4);
}

#[test]
fn bayes_combine_counts_the_prior_once() {
    // Two independent sources each say 0.8 against a 0.5 prior: odds 4 each, combined 16 => 16/17.
    let combined = bayes_combine(0.5, &[0.8, 0.8]);
    assert!((combined - 16.0 / 17.0).abs() < 1e-9, "{combined}");
    assert!((bayes_combine(0.3, &[]) - 0.3).abs() < 1e-12);
}

#[test]
fn pools_respect_weights_and_reject_bad_input() {
    assert!((linear_pool(&[0.2, 0.8], &[1.0, 3.0]).unwrap() - 0.65).abs() < 1e-12);
    let geometric = log_pool(&[0.5, 0.5], &[1.0, 1.0]).unwrap();
    assert!((geometric - 0.5).abs() < 1e-12);
    assert_eq!(linear_pool(&[], &[]), None);
    assert_eq!(linear_pool(&[0.5], &[0.0]), None);
}

#[test]
fn composition_of_independent_conditions() {
    assert!((probability_all(&[0.9, 0.5]) - 0.45).abs() < 1e-12);
    assert!((probability_any(&[0.5, 0.5]) - 0.75).abs() < 1e-12);
    assert_eq!(probability_any(&[]), 0.0);
}

#[test]
fn gaussian_propagation_has_the_right_moments() {
    let sum = Gaussian { mean: 1.0, sd: 3.0 }.add_independent(Gaussian { mean: 2.0, sd: 4.0 });
    assert_eq!((sum.mean, sum.sd), (3.0, 5.0));
    let affine = Gaussian { mean: 1.0, sd: 2.0 }.affine(-3.0, 1.0);
    assert_eq!((affine.mean, affine.sd), (-2.0, 6.0));
    // Var(XY) = m1^2 v2 + m2^2 v1 + v1 v2 = 4*1 + 9*1 + 1 = 14
    let product =
        Gaussian { mean: 2.0, sd: 1.0 }.multiply_independent(Gaussian { mean: 3.0, sd: 1.0 });
    assert_eq!(product.mean, 6.0);
    assert!((product.sd * product.sd - 14.0).abs() < 1e-12);
}

#[test]
fn normal_update_and_predictive_follow_conjugacy() {
    let posterior = normal_normal_update(Gaussian { mean: 0.0, sd: 1.0 }, 0.5, 1.0);
    assert!((posterior.mean - 0.25).abs() < 1e-12);
    assert!((posterior.sd - 0.5f64.sqrt()).abs() < 1e-12);
    let predictive = posterior_predictive_normal(posterior, 1.0);
    assert!((predictive.sd - (0.5f64 + 1.0).sqrt()).abs() < 1e-12);
}

#[test]
fn beta_update_counts_successes_and_rejects_impossible_data() {
    let (a, b) = beta_binomial_update(1.0, 1.0, 3, 4).unwrap();
    assert_eq!((a, b), (4.0, 2.0));
    assert!((beta_predictive_success(a, b) - 4.0 / 6.0).abs() < 1e-12);
    assert_eq!(beta_binomial_update(1.0, 1.0, 5, 4), None);
}

// --- types and validation ----------------------------------------------------------------------

#[test]
fn outputs_are_validated() {
    assert!(DecisionOutput::Binary { p: 1.5 }.validate().is_err());
    assert_eq!(
        DecisionOutput::Binary { p: f64::NAN }.validate(),
        Err(OutputError::NonFinite("probability"))
    );
    let skewed = DecisionOutput::Categorical {
        probs: vec![("a".into(), 0.7), ("b".into(), 0.7)],
    };
    assert!(matches!(
        skewed.validate(),
        Err(OutputError::NotNormalised(_))
    ));
    let dup = DecisionOutput::Ranking {
        order: vec!["a".into(), "a".into()],
    };
    assert!(matches!(
        dup.validate(),
        Err(OutputError::DuplicateLabel(_))
    ));
    assert!(DecisionOutput::Score { mean: 1.0, sd: 0.0 }
        .validate()
        .is_ok());
    assert!(DecisionOutput::Score {
        mean: 1.0,
        sd: -1.0
    }
    .validate()
    .is_err());
}

#[test]
fn confidence_follows_the_documented_definitions() {
    assert_eq!(DecisionOutput::Binary { p: 0.5 }.confidence(), Some(0.0));
    assert_eq!(
        DecisionOutput::Binary { p: 0.9 }
            .confidence()
            .map(|c| (c * 10.0).round()),
        Some(8.0)
    );
    assert_eq!(
        DecisionOutput::Categorical {
            probs: vec![("a".into(), 0.2), ("b".into(), 0.8)]
        }
        .confidence(),
        Some(0.8)
    );
    assert_eq!(
        DecisionOutput::Ranking {
            order: vec!["a".into()]
        }
        .confidence(),
        None
    );
}

#[test]
fn requests_and_outputs_round_trip_through_json() {
    let request = scores("q", DecisionKind::Categorical, &[("a", 1.0), ("b", 0.0)]);
    let text = serde_json::to_string(&request).unwrap();
    assert_eq!(
        serde_json::from_str::<DecisionRequest>(&text).unwrap(),
        request
    );

    let output = DecisionOutput::Categorical {
        probs: vec![("a".into(), 0.6), ("b".into(), 0.4)],
    };
    let text = serde_json::to_string(&output).unwrap();
    assert_eq!(
        serde_json::from_str::<DecisionOutput>(&text).unwrap(),
        output
    );

    let posterior = Posterior {
        parameter: "mu".into(),
        mean: 0.1,
        sd: 0.2,
        interval95: (-0.3, 0.5),
        converged: true,
    };
    let text = serde_json::to_string(&posterior).unwrap();
    assert_eq!(serde_json::from_str::<Posterior>(&text).unwrap(), posterior);
}

// --- policy ------------------------------------------------------------------------------------

#[test]
fn policy_answers_abstains_or_escalates_by_confidence() {
    let confident = Policy {
        min_confidence: 0.6,
        on_low_confidence: LowConfidence::Abstain,
    };
    assert_eq!(
        confident.resolve(&DecisionOutput::Binary { p: 0.9 }),
        Verdict::Choose(vec!["true".into()])
    );
    assert_eq!(
        confident.resolve(&DecisionOutput::Binary { p: 0.55 }),
        Verdict::Abstain
    );
    assert_eq!(
        confident.resolve(&DecisionOutput::Ranking {
            order: vec!["a".into()]
        }),
        Verdict::Abstain
    );
    let escalating = Policy {
        on_low_confidence: LowConfidence::Escalate,
        ..confident
    };
    assert_eq!(
        escalating.resolve(&DecisionOutput::Binary { p: 0.55 }),
        Verdict::Escalate
    );
    assert_eq!(
        confident.resolve(&DecisionOutput::Score { mean: 2.5, sd: 0.0 }),
        Verdict::Value(2.5)
    );
}

// --- native backend ----------------------------------------------------------------------------

#[test]
fn native_inference_recovers_the_conjugate_posterior() {
    let backend = NativeBackend::new(native_options());
    let request = InferenceRequest {
        model: "let mu ~ Normal(0, 1)".into(),
        observations: vec!["observe Normal(mu, 1) = 0.5".into()],
        parameter: "mu".into(),
    };
    let posterior = backend.infer(&request).unwrap();
    assert!(
        (posterior.mean - 0.25).abs() < 0.05,
        "mean={}",
        posterior.mean
    );
    assert!(
        (posterior.sd - 0.5f64.sqrt()).abs() < 0.05,
        "sd={}",
        posterior.sd
    );
    assert!(posterior.interval95.0 < posterior.mean && posterior.mean < posterior.interval95.1);
}

#[test]
fn native_inference_reports_unknown_parameters_and_bad_models() {
    let backend = NativeBackend::new(native_options());
    let missing = InferenceRequest {
        model: "let mu ~ Normal(0, 1)".into(),
        observations: vec![],
        parameter: "nu".into(),
    };
    assert!(matches!(
        backend.infer(&missing),
        Err(BackendError::Failed(_))
    ));
    let broken = InferenceRequest {
        model: "let mu ~ ".into(),
        observations: vec![],
        parameter: "mu".into(),
    };
    assert!(matches!(
        backend.infer(&broken),
        Err(BackendError::Failed(_))
    ));
}

#[test]
fn native_decisions_use_closed_forms() {
    let backend = NativeBackend::new(native_options());
    // P(X > 0) for X ~ N(1, 1) is Phi(1).
    let DecisionOutput::Binary { p } = backend.decide(&binary("q", 1.0, 1.0)).unwrap() else {
        panic!("expected binary");
    };
    assert!((p - 0.841_344_7).abs() < 1e-6);
    // A zero spread is a step, not a NaN.
    let DecisionOutput::Binary { p } = backend.decide(&binary("q", 1.0, 0.0)).unwrap() else {
        panic!("expected binary");
    };
    assert_eq!(p, 1.0);

    let ranking = backend
        .decide(&scores(
            "r",
            DecisionKind::Ranking,
            &[("low", 0.1), ("high", 2.0), ("mid", 1.0)],
        ))
        .unwrap();
    assert_eq!(
        ranking,
        DecisionOutput::Ranking {
            order: vec!["high".into(), "mid".into(), "low".into()]
        }
    );

    let DecisionOutput::Categorical { probs } = backend
        .decide(&scores(
            "c",
            DecisionKind::Categorical,
            &[("a", 0.0), ("b", 0.0)],
        ))
        .unwrap()
    else {
        panic!("expected categorical");
    };
    assert!((probs[0].1 - 0.5).abs() < 1e-12 && (probs[1].1 - 0.5).abs() < 1e-12);
}

#[test]
fn native_decisions_reject_invalid_evidence() {
    let backend = NativeBackend::new(native_options());
    let nan = binary("q", f64::NAN, 1.0);
    assert!(matches!(backend.decide(&nan), Err(BackendError::Failed(_))));
    let empty = DecisionRequest {
        question: "q".into(),
        kind: DecisionKind::Ranking,
        evidence: vec![],
    };
    assert!(matches!(
        backend.decide(&empty),
        Err(BackendError::Failed(_))
    ));
}

// --- reference and wire backends ---------------------------------------------------------------

#[test]
fn reference_backend_answers_only_what_it_was_given() {
    let backend = binary_reference("known", 0.7);
    assert_eq!(
        backend.decide(&binary("known", 0.0, 1.0)).unwrap(),
        DecisionOutput::Binary { p: 0.7 }
    );
    assert!(backend.decide(&binary("unknown", 0.0, 1.0)).is_err());
}

#[test]
fn wire_backend_validates_engine_replies() {
    let good = WireBackend::new(
        caps("engine", 0.8, 1.0, 5.0),
        FnTransport(|_: &str| Ok(r#"{"type":"binary","p":0.9}"#.to_owned())),
    );
    assert_eq!(
        good.decide(&binary("q", 0.0, 1.0)).unwrap(),
        DecisionOutput::Binary { p: 0.9 }
    );

    let not_json = WireBackend::new(
        caps("engine", 0.8, 1.0, 5.0),
        FnTransport(|_: &str| Ok("definitely not json".to_owned())),
    );
    assert!(matches!(
        not_json.decide(&binary("q", 0.0, 1.0)),
        Err(BackendError::Malformed(_))
    ));

    let out_of_range = WireBackend::new(
        caps("engine", 0.8, 1.0, 5.0),
        FnTransport(|_: &str| Ok(r#"{"type":"binary","p":7.0}"#.to_owned())),
    );
    assert!(matches!(
        out_of_range.decide(&binary("q", 0.0, 1.0)),
        Err(BackendError::Malformed(_))
    ));

    let transport_down = WireBackend::new(
        caps("engine", 0.8, 1.0, 5.0),
        FnTransport(|_: &str| Err(BackendError::Unavailable("offline".into()))),
    );
    assert!(matches!(
        transport_down.decide(&binary("q", 0.0, 1.0)),
        Err(BackendError::Unavailable(_))
    ));
}

#[test]
fn wire_backend_sends_the_serialised_request() {
    let seen = std::sync::Mutex::new(String::new());
    let backend = WireBackend::new(
        caps("engine", 0.8, 1.0, 5.0),
        FnTransport(|payload: &str| {
            *seen.lock().unwrap() = payload.to_owned();
            Ok(r#"{"type":"binary","p":0.5}"#.to_owned())
        }),
    );
    let request = binary("sent", 0.0, 1.0);
    backend.decide(&request).unwrap();
    let sent: DecisionRequest = serde_json::from_str(&seen.lock().unwrap()).unwrap();
    assert_eq!(sent, request);
}

// --- backend selection -------------------------------------------------------------------------

#[test]
fn selection_prefers_accuracy_then_cost_and_respects_limits() {
    let cheap = caps("cheap", 0.6, 1.0, 5.0);
    let accurate = caps("accurate", 0.95, 10.0, 200.0);
    let accurate_cheaper = caps("accurate-cheaper", 0.95, 2.0, 300.0);
    let mut offline = caps("offline", 0.99, 0.0, 1.0);
    offline.available = false;
    let all = [&cheap, &accurate, &accurate_cheaper, &offline];

    // Highest accuracy wins, ties go to the lower cost, and the unavailable backend never qualifies.
    assert_eq!(choose(&all, &Requirements::default()), Some(2));
    // A latency ceiling rules out the slow accurate backends.
    let fast = Requirements {
        max_latency_ms: Some(50.0),
        ..Requirements::default()
    };
    assert_eq!(choose(&all, &fast), Some(0));
    let impossible = Requirements {
        min_accuracy: Some(0.999),
        ..Requirements::default()
    };
    assert_eq!(choose(&all, &impossible), None);
}

#[test]
fn registry_selects_at_runtime_from_declared_capabilities() {
    let mut registry = Registry::new();
    registry.add_decision(WireBackend::new(
        caps("slow-accurate", 0.95, 5.0, 500.0),
        FnTransport(|_: &str| Ok(r#"{"type":"binary","p":0.5}"#.to_owned())),
    ));
    registry.add_decision(WireBackend::new(
        caps("fast-rough", 0.6, 0.1, 5.0),
        FnTransport(|_: &str| Ok(r#"{"type":"binary","p":0.5}"#.to_owned())),
    ));
    let chosen = registry
        .select_decision(&Requirements {
            max_latency_ms: Some(100.0),
            ..Requirements::default()
        })
        .expect("a backend qualifies");
    assert_eq!(chosen.capabilities().name, "fast-rough");
    assert!(registry
        .select_inference(&Requirements::default())
        .is_none());
}

// --- orchestration -----------------------------------------------------------------------------

#[test]
fn cascade_moves_from_cheap_to_expensive_on_low_confidence() {
    let cheap = binary_reference("q", 0.55); // low confidence: abstains
    let expensive = binary_reference("q", 0.97);
    let policy = Policy {
        min_confidence: 0.6,
        on_low_confidence: LowConfidence::Abstain,
    };
    let stages: [&dyn DecisionBackend; 2] = [&cheap, &expensive];
    let staged = cascade(&stages, &binary("q", 0.0, 1.0), &policy, None, None).unwrap();
    assert_eq!(staged.stage, 1);
    assert_eq!(staged.verdict, Verdict::Choose(vec!["true".into()]));
    assert!(!staged.reviewed);
}

#[test]
fn cascade_skips_failing_stages_and_errors_only_when_all_fail() {
    let missing = ReferenceBackend::new();
    let answering = binary_reference("q", 0.99);
    let policy = Policy::default();
    let stages: [&dyn DecisionBackend; 2] = [&missing, &answering];
    let staged = cascade(&stages, &binary("q", 0.0, 1.0), &policy, None, None).unwrap();
    assert_eq!(staged.stage, 1);

    let all_missing: [&dyn DecisionBackend; 1] = [&missing];
    assert!(cascade(&all_missing, &binary("q", 0.0, 1.0), &policy, None, None).is_err());
}

#[test]
fn escalation_reaches_a_human_reviewer() {
    let unsure = binary_reference("q", 0.5);
    let policy = Policy {
        min_confidence: 0.8,
        on_low_confidence: LowConfidence::Escalate,
    };
    let queue = ReviewQueue::new();
    let stages: [&dyn DecisionBackend; 1] = [&unsure];
    let staged = cascade(
        &stages,
        &binary("q", 0.0, 1.0),
        &policy,
        None,
        Some(&queue as &dyn HumanReview),
    )
    .unwrap();
    assert!(staged.reviewed);
    assert_eq!(staged.verdict, Verdict::Escalate);
    assert_eq!(queue.pending(), vec!["q".to_owned()]);
}

#[test]
fn failed_verification_never_commits_an_answer() {
    let confident = binary_reference("q", 0.99);
    let stages: [&dyn DecisionBackend; 1] = [&confident];
    let reject_everything = |_: &DecisionRequest, _: &DecisionOutput| false;
    let staged = cascade(
        &stages,
        &binary("q", 0.0, 1.0),
        &Policy::default(),
        Some(&reject_everything as &dyn Verifier),
        None,
    )
    .unwrap();
    assert_eq!(staged.verdict, Verdict::Abstain);
}

#[test]
fn fallback_returns_the_first_valid_answer() {
    let broken = WireBackend::new(
        caps("broken", 0.5, 0.0, 1.0),
        FnTransport(|_: &str| Ok("nonsense".to_owned())),
    );
    let good = binary_reference("q", 0.3);
    let stages: [&dyn DecisionBackend; 2] = [&broken, &good];
    assert_eq!(
        fallback(&stages, &binary("q", 0.0, 1.0)).unwrap(),
        DecisionOutput::Binary { p: 0.3 }
    );
}

#[test]
fn ensemble_pools_binary_and_categorical_members() {
    let a = binary_reference("q", 0.2);
    let b = binary_reference("q", 0.8);
    let members: [(&dyn DecisionBackend, f64); 2] = [(&a, 1.0), (&b, 3.0)];
    let DecisionOutput::Binary { p } = ensemble(&members, &binary("q", 0.0, 1.0)).unwrap() else {
        panic!("expected binary");
    };
    assert!((p - 0.65).abs() < 1e-12, "{p}");

    let request = DecisionRequest {
        question: "c".into(),
        kind: DecisionKind::Categorical,
        evidence: vec![],
    };
    let ca = ReferenceBackend::new().with_decision(
        "c",
        DecisionOutput::Categorical {
            probs: vec![("x".into(), 0.4), ("y".into(), 0.6)],
        },
    );
    let cb = ReferenceBackend::new().with_decision(
        "c",
        DecisionOutput::Categorical {
            probs: vec![("x".into(), 0.8), ("y".into(), 0.2)],
        },
    );
    let members: [(&dyn DecisionBackend, f64); 2] = [(&ca, 1.0), (&cb, 1.0)];
    let DecisionOutput::Categorical { probs } = ensemble(&members, &request).unwrap() else {
        panic!("expected categorical");
    };
    assert!((probs[0].1 - 0.6).abs() < 1e-12 && (probs[1].1 - 0.4).abs() < 1e-12);

    let rank = scores("r", DecisionKind::Ranking, &[("a", 1.0)]);
    let ranker = ReferenceBackend::new().with_decision(
        "r",
        DecisionOutput::Ranking {
            order: vec!["a".into()],
        },
    );
    let members: [(&dyn DecisionBackend, f64); 1] = [(&ranker, 1.0)];
    assert!(matches!(
        ensemble(&members, &rank),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
fn decision_graph_evaluates_a_conjunction_and_short_circuits() {
    let all_true = ReferenceBackend::new()
        .with_decision("first", DecisionOutput::Binary { p: 0.95 })
        .with_decision("second", DecisionOutput::Binary { p: 0.95 });
    let graph = DecisionGraph::conjunction(vec![
        DecisionRequest {
            question: "first".into(),
            ..binary("first", 1.0, 1.0)
        },
        DecisionRequest {
            question: "second".into(),
            ..binary("second", 1.0, 1.0)
        },
    ]);
    let path = graph.evaluate(&all_true, &Policy::default(), None).unwrap();
    assert_eq!(path.verdict, Verdict::Choose(vec!["true".into()]));
    assert_eq!(path.visited.len(), 3);

    let one_false = ReferenceBackend::new()
        .with_decision("first", DecisionOutput::Binary { p: 0.05 })
        .with_decision("second", DecisionOutput::Binary { p: 0.95 });
    let path = graph
        .evaluate(&one_false, &Policy::default(), None)
        .unwrap();
    assert_eq!(path.verdict, Verdict::Choose(vec!["false".into()]));
    // The second question is never asked once the first is false.
    assert!(!path.visited.iter().any(|n| n == "test_1"));
}

#[test]
fn decision_graph_detects_cycles_and_missing_nodes() {
    use std::collections::BTreeMap;
    use tpt_augur_intel::graph::Node;

    let mut nodes = BTreeMap::new();
    nodes.insert(
        "a".to_owned(),
        Node::Test {
            request: binary("q", 1.0, 1.0),
            if_true: "a".into(),
            if_false: "a".into(),
        },
    );
    let looping = DecisionGraph {
        root: "a".into(),
        nodes,
    };
    let backend = binary_reference("q", 0.95);
    assert!(matches!(
        looping.evaluate(&backend, &Policy::default(), None),
        Err(GraphError::Cycle)
    ));

    let dangling = DecisionGraph {
        root: "nowhere".into(),
        nodes: BTreeMap::new(),
    };
    assert!(matches!(
        dangling.evaluate(&backend, &Policy::default(), None),
        Err(GraphError::MissingNode(_))
    ));
}

#[test]
fn cache_answers_repeats_without_calling_the_backend_again() {
    let cached = CachedBackend::new(binary_reference("q", 0.9));
    let request = binary("q", 0.0, 1.0);
    let first = cached.decide(&request).unwrap();
    let second = cached.decide(&request).unwrap();
    assert_eq!(first, second);
    assert_eq!(cached.hits(), 1);
    assert_eq!(cached.capabilities().name, "cached(reference)");
}

#[test]
fn batch_parallel_and_stream_agree_and_keep_order() {
    let backend = NativeBackend::new(native_options());
    let requests: Vec<DecisionRequest> = (0..25)
        .map(|i| binary(&format!("q{i}"), f64::from(i) / 10.0 - 1.0, 0.5))
        .collect();
    let batch = decide_batch(&backend, &requests);
    let parallel = decide_parallel(&backend, &requests, 4);
    assert_eq!(batch.len(), requests.len());
    assert_eq!(
        batch.iter().map(|r| r.clone().unwrap()).collect::<Vec<_>>(),
        parallel
            .iter()
            .map(|r| r.clone().unwrap())
            .collect::<Vec<_>>()
    );
    let streamed: Vec<_> = stream(&backend, requests.clone()).collect();
    assert_eq!(streamed.len(), requests.len());
    assert_eq!(streamed[7].as_ref().unwrap(), batch[7].as_ref().unwrap());
    assert!(decide_parallel(&backend, &[], 4).is_empty());
}

// --- model builder -----------------------------------------------------------------------------

#[test]
fn model_builder_builds_checked_source() {
    let source = ModelBuilder::new()
        .prior("mu", "Normal(0, 1)")
        .observe("Normal(mu, 1)", 0.5)
        .build()
        .unwrap();
    assert!(source.contains("let mu ~ Normal(0, 1)"));
    assert!(source.contains("observe Normal(mu, 1) = 0.5"));

    let extended = ModelBuilder::from_source(&source)
        .observe("Normal(mu, 1)", -0.5)
        .build()
        .unwrap();
    assert!(extended.contains("observe Normal(mu, 1) = -0.5"));

    assert!(ModelBuilder::new()
        .prior("mu", "Normal(0, ")
        .build()
        .is_err());
}

// --- metrics -----------------------------------------------------------------------------------

#[test]
fn calibration_metrics_are_zero_for_perfect_predictions() {
    let probs = [1.0, 0.0, 1.0, 0.0];
    let outcomes = [true, false, true, false];
    assert_eq!(brier_score(&probs, &outcomes), Some(0.0));
    assert_eq!(expected_calibration_error(&probs, &outcomes, 10), Some(0.0));
    assert_eq!(brier_score(&[0.5], &[true, false]), None);
    // Always saying 0.5 on a balanced sample is calibrated, but its Brier score is 0.25.
    let half = [0.5, 0.5, 0.5, 0.5];
    assert!((brier_score(&half, &outcomes).unwrap() - 0.25).abs() < 1e-12);
}

#[test]
fn benchmark_counts_every_decision_and_failure() {
    let backend = binary_reference("known", 0.5);
    let probes = vec![binary("known", 0.0, 1.0), binary("unknown", 0.0, 1.0)];
    let report = benchmark(&backend, &probes, 3);
    assert_eq!(report.decisions, 6);
    assert_eq!(report.failures, 3);
    assert!(report.mean_latency_us >= 0.0);
}

#[test]
fn agreement_is_total_for_a_backend_with_itself() {
    let a = binary_reference("known", 0.9);
    let b = binary_reference("known", 0.1);
    let probes = vec![binary("known", 0.0, 1.0)];
    let policy = Policy::default();
    assert_eq!(agreement(&a, &a, &probes, &policy), Some(1.0));
    assert_eq!(agreement(&a, &b, &probes, &policy), Some(0.0));
    assert_eq!(agreement(&a, &b, &[], &policy), None);
}

// --- conformance -------------------------------------------------------------------------------

fn decision_probes() -> Vec<DecisionRequest> {
    vec![
        binary("known", 1.0, 1.0),
        binary("known", 1.0, 0.0),
        binary("known", 0.0, 0.0),
        scores("c", DecisionKind::Categorical, &[("a", 0.0), ("b", 1.0)]),
        scores("r", DecisionKind::Ranking, &[("a", 0.0), ("b", 1.0)]),
        scores("s", DecisionKind::Score, &[("a", 3.0)]),
        scores(
            "m",
            DecisionKind::MultiLabel { threshold: 0.0 },
            &[("a", 1.0), ("b", -1.0)],
        ),
    ]
}

#[test]
fn native_backend_passes_the_decision_suite() {
    let backend = NativeBackend::new(native_options());
    let checks = decision_suite(&backend, &decision_probes());
    assert!(all_passed(&checks), "{checks:#?}");
}

#[test]
fn native_backend_passes_the_inference_suite() {
    let backend = NativeBackend::new(native_options());
    let requests = vec![InferenceRequest {
        model: "let mu ~ Normal(0, 1)".into(),
        observations: vec!["observe Normal(mu, 1) = 0.5".into()],
        parameter: "mu".into(),
    }];
    let checks = inference_suite(&backend, &requests);
    assert!(all_passed(&checks), "{checks:#?}");
}

#[test]
fn wire_backend_with_a_faithful_engine_passes_the_decision_suite() {
    // An in-process engine that answers every request with a fixed, valid binary probability.
    let engine = WireBackend::new(
        caps("engine", 0.8, 0.0, 1.0),
        FnTransport(|_: &str| Ok(r#"{"type":"binary","p":0.73}"#.to_owned())),
    );
    let probes = vec![binary("known", 1.0, 1.0)];
    let checks = decision_suite(&engine, &probes);
    assert!(all_passed(&checks), "{checks:#?}");
}

#[test]
fn wire_backend_enforces_its_declared_capabilities() {
    // Declares no decision support, so the adapter must refuse before calling the transport.
    let mut declining = caps("no-decisions", 0.8, 0.0, 1.0);
    declining.decisions = false;
    let engine = WireBackend::new(
        declining,
        FnTransport(|_: &str| panic!("transport must not be called")),
    );
    let checks = decision_suite(&engine, &[binary("q", 0.0, 1.0)]);
    assert!(all_passed(&checks), "{checks:#?}");
}

#[test]
fn conformance_catches_an_invalid_output() {
    struct Bad(Capabilities);
    impl DecisionBackend for Bad {
        fn capabilities(&self) -> &Capabilities {
            &self.0
        }
        fn decide(&self, _: &DecisionRequest) -> Result<DecisionOutput, BackendError> {
            Ok(DecisionOutput::Binary { p: 2.0 })
        }
    }
    let checks = decision_suite(&Bad(caps("bad", 0.5, 0.0, 1.0)), &[binary("q", 0.0, 1.0)]);
    let normalisation = checks
        .iter()
        .find(|c| c.name == "probability_normalisation")
        .unwrap();
    assert!(!normalisation.passed);
}

#[test]
fn conformance_catches_a_panicking_backend() {
    struct Panics(Capabilities);
    impl DecisionBackend for Panics {
        fn capabilities(&self) -> &Capabilities {
            &self.0
        }
        fn decide(&self, _: &DecisionRequest) -> Result<DecisionOutput, BackendError> {
            panic!("boom")
        }
    }
    let checks = decision_suite(
        &Panics(caps("panics", 0.5, 0.0, 1.0)),
        &[binary("q", 0.0, 1.0)],
    );
    let edge = checks
        .iter()
        .find(|c| c.name == "edge_cases_do_not_panic")
        .unwrap();
    assert!(!edge.passed);
}
