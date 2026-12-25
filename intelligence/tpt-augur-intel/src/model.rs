//! Programmatic model construction. Builds Augur source text and checks it with the same parser and
//! lowering pass the runtime uses, so a model that builds here also runs.

use tpt_augur_runtime::{InferOptions, Session, SessionError};

/// Builds an Augur model one statement at a time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelBuilder {
    source: String,
}

impl ModelBuilder {
    /// An empty model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Start from existing model source. Transformations such as adding an observation then work on
    /// the text, so the source can be stored and reloaded as it is.
    pub fn from_source(source: &str) -> Self {
        Self {
            source: source.to_owned(),
        }
    }

    /// Add a prior, for example `prior("mu", "Normal(0, 1)")`.
    pub fn prior(mut self, name: &str, distribution: &str) -> Self {
        self.push(&format!("let {name} ~ {distribution}"));
        self
    }

    /// Add an observation, for example `observe("Normal(mu, 1)", 0.5)`.
    pub fn observe(mut self, distribution: &str, value: f64) -> Self {
        self.push(&format!("observe {distribution} = {value}"));
        self
    }

    /// Check the model and return its source. Fails with the parser or lowering error otherwise.
    pub fn build(self) -> Result<String, SessionError> {
        Session::new(&self.source, InferOptions::default())?;
        Ok(self.source)
    }

    fn push(&mut self, statement: &str) {
        if !self.source.is_empty() && !self.source.ends_with('\n') {
            self.source.push('\n');
        }
        self.source.push_str(statement);
        self.source.push('\n');
    }
}
