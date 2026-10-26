//! Evidence sessions and residual uncertainty.
//!
//! A [`Session`] holds a model and its options. [`Session::observe`] adds evidence by appending an
//! `observe` statement to the model source, after checking that the extended model still parses
//! and lowers. [`Session::infer`] then runs the whole model from source. Seeds are fixed, so the
//! same evidence always yields the same posterior.
//!
//! [`residual_of`] turns a posterior summary into a [`Residual`]: the spread of the estimate and
//! whether the chains agree on it.

use crate::engine::InferOptions;
use crate::run;
use crate::trace::{InferenceResult, ParamSummary};
use tpt_augur_frontend::{parse, Severity as FrontendSeverity};
use tpt_augur_ir::lower::{lower, Severity as LowerSeverity};

/// Split-chain R-hat at or below this value counts as converged.
pub const RHAT_LIMIT: f64 = 1.1;

/// Effective sample size at or above this value counts as enough to trust the summary.
pub const MIN_ESS: f64 = 100.0;

/// Why a session could not accept a model or an observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    /// The source did not parse. Carries the error messages.
    Parse(Vec<String>),
    /// The source parsed but did not lower. Carries the error messages.
    Lower(Vec<String>),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse(errors) => write!(f, "model does not parse: {}", errors.join("; ")),
            Self::Lower(errors) => write!(f, "model does not lower: {}", errors.join("; ")),
        }
    }
}

impl std::error::Error for SessionError {}

/// A model plus the evidence observed so far, run with fixed options.
#[derive(Debug, Clone)]
pub struct Session {
    source: String,
    options: InferOptions,
    observations: usize,
}

impl Session {
    /// A session for `model_source`. The source must parse and lower.
    pub fn new(model_source: &str, options: InferOptions) -> Result<Self, SessionError> {
        check(model_source)?;
        Ok(Self {
            source: model_source.to_owned(),
            options,
            observations: 0,
        })
    }

    /// Add one `observe` statement, for example `observe Normal(mu, 1) = 0.5`.
    ///
    /// The session is unchanged if the extended model fails to parse or lower.
    pub fn observe(&mut self, statement: &str) -> Result<(), SessionError> {
        let extended = format!("{}\n{}\n", self.source.trim_end(), statement.trim());
        check(&extended)?;
        self.source = extended;
        self.observations += 1;
        Ok(())
    }

    /// Run inference over the model with all evidence observed so far.
    pub fn infer(&self) -> InferenceResult {
        // Every source reaching this point was checked when it was accepted.
        let lowered = lower(&parse(&self.source).program);
        run(&lowered.model, &self.options)
    }

    /// The model source with all accepted evidence appended.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Number of accepted `observe` statements.
    pub fn observations(&self) -> usize {
        self.observations
    }
}

fn check(source: &str) -> Result<(), SessionError> {
    let parsed = parse(source);
    let parse_errors: Vec<String> = parsed
        .diagnostics
        .iter()
        .filter(|d| d.severity == FrontendSeverity::Error)
        .map(|d| d.message.clone())
        .collect();
    if !parse_errors.is_empty() {
        return Err(SessionError::Parse(parse_errors));
    }
    let lowered = lower(&parsed.program);
    let lower_errors: Vec<String> = lowered
        .diagnostics
        .iter()
        .filter(|d| d.severity == LowerSeverity::Error)
        .map(|d| d.message.clone())
        .collect();
    if !lower_errors.is_empty() {
        return Err(SessionError::Lower(lower_errors));
    }
    Ok(())
}

/// The spread of one parameter's posterior, as Thought consumes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Residual {
    /// Posterior standard deviation.
    pub sd: f64,
    /// Width of the central 95% interval.
    pub interval95_width: f64,
    /// `sd / |mean|`, or `None` when the mean is zero and the ratio is undefined.
    pub relative: Option<f64>,
    /// Whether the chains agree (R-hat within [`RHAT_LIMIT`]) and there are enough effective
    /// samples (at least [`MIN_ESS`]).
    pub converged: bool,
}

/// Residual uncertainty of one posterior summary.
pub fn residual_of(summary: &ParamSummary) -> Residual {
    let relative = (summary.mean != 0.0).then(|| summary.sd / summary.mean.abs());
    Residual {
        sd: summary.sd,
        interval95_width: summary.q97_5 - summary.q2_5,
        relative,
        converged: summary.rhat <= RHAT_LIMIT && summary.ess >= MIN_ESS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> InferOptions {
        InferOptions {
            num_chains: 2,
            num_warmup: 500,
            num_samples: 1_500,
            seed: 11,
            ..InferOptions::default()
        }
    }

    const PRIOR: &str = "let mu ~ Normal(0, 1)";

    fn mu_residual(session: &Session) -> (f64, Residual) {
        let result = session.infer();
        let summary = result
            .summaries
            .iter()
            .find(|s| s.name == "mu")
            .expect("a summary for mu");
        (summary.mean, residual_of(summary))
    }

    #[test]
    fn observing_evidence_shrinks_the_residual() {
        // Prior N(0, 1). Each observation of N(mu, 1) adds one unit of precision, so after one
        // observation the posterior sd is 1/sqrt(2) and after three it is 1/2.
        let mut session = Session::new(PRIOR, options()).unwrap();
        session.observe("observe Normal(mu, 1) = 0.5").unwrap();
        let (_, after_one) = mu_residual(&session);
        assert!(
            (after_one.sd - 0.5f64.sqrt()).abs() < 0.05,
            "sd={}",
            after_one.sd
        );

        session.observe("observe Normal(mu, 1) = 0.5").unwrap();
        session.observe("observe Normal(mu, 1) = 0.5").unwrap();
        let (mean, after_three) = mu_residual(&session);
        assert!((after_three.sd - 0.5).abs() < 0.05, "sd={}", after_three.sd);
        assert!(after_three.sd < after_one.sd);
        assert!(after_three.interval95_width < after_one.interval95_width);
        assert!(mean > 0.25 - 0.05, "mean moved toward the data: {mean}");
        assert_eq!(session.observations(), 3);
    }

    #[test]
    fn inference_is_deterministic_for_the_same_evidence() {
        let mut a = Session::new(PRIOR, options()).unwrap();
        let mut b = Session::new(PRIOR, options()).unwrap();
        a.observe("observe Normal(mu, 1) = 0.5").unwrap();
        b.observe("observe Normal(mu, 1) = 0.5").unwrap();
        assert_eq!(mu_residual(&a).0, mu_residual(&b).0);
    }

    #[test]
    fn rejected_observation_leaves_the_session_unchanged() {
        let mut session = Session::new(PRIOR, options()).unwrap();
        let before = session.source().to_owned();
        assert!(session.observe("observe Normal(mu, 1) = ").is_err());
        assert_eq!(session.source(), before);
        assert_eq!(session.observations(), 0);
    }

    #[test]
    fn invalid_model_is_rejected_at_construction() {
        assert!(Session::new("let mu ~ ", options()).is_err());
    }

    #[test]
    fn residual_flags_unconverged_or_undersampled_summaries() {
        let base = ParamSummary {
            name: "mu".into(),
            mean: 0.25,
            sd: 0.5,
            q2_5: -0.73,
            q50: 0.25,
            q97_5: 1.23,
            rhat: 1.01,
            ess: 900.0,
        };
        let good = residual_of(&base);
        assert!(good.converged);
        assert!((good.interval95_width - 1.96).abs() < 1e-9);
        assert!((good.relative.unwrap() - 2.0).abs() < 1e-9);

        let split = ParamSummary {
            rhat: 1.4,
            ..base.clone()
        };
        assert!(!residual_of(&split).converged);
        let thin = ParamSummary {
            ess: 10.0,
            ..base.clone()
        };
        assert!(!residual_of(&thin).converged);
        let zero = ParamSummary { mean: 0.0, ..base };
        assert_eq!(residual_of(&zero).relative, None);
    }
}
