//! Wire adapter: the seam through which a local model, a remote model, or an external probabilistic
//! service plugs in.
//!
//! The adapter serialises a request to JSON, hands the text to a [`Transport`], and parses the reply.
//! Replies are validated before they are returned, so a malformed or out-of-range answer becomes
//! [`BackendError::Malformed`] rather than a bad probability reaching the caller.
//!
//! This crate ships no transport. A transport is whatever carries the JSON to the engine: an
//! in-process call ([`FnTransport`]), a subprocess pipe, or an HTTP client supplied by the
//! application. Keeping the transport out of this crate keeps Augur free of any vendor or network
//! dependency.

use serde::de::DeserializeOwned;

use crate::backend::{DecisionBackend, InferenceBackend};
use crate::types::{
    BackendError, Capabilities, DecisionOutput, DecisionRequest, InferenceRequest, Posterior,
};

/// Carries one JSON request to an engine and returns its JSON reply.
pub trait Transport: Send + Sync {
    fn exchange(&self, request_json: &str) -> Result<String, BackendError>;
}

/// A transport given as a closure. Useful for in-process engines and for tests.
pub struct FnTransport<F>(pub F);

impl<F> Transport for FnTransport<F>
where
    F: Fn(&str) -> Result<String, BackendError> + Send + Sync,
{
    fn exchange(&self, request_json: &str) -> Result<String, BackendError> {
        (self.0)(request_json)
    }
}

/// A backend that talks to an engine through a [`Transport`].
pub struct WireBackend<T: Transport> {
    capabilities: Capabilities,
    transport: T,
}

impl<T: Transport> WireBackend<T> {
    pub fn new(capabilities: Capabilities, transport: T) -> Self {
        Self {
            capabilities,
            transport,
        }
    }

    fn call<Req, Resp>(&self, request: &Req) -> Result<Resp, BackendError>
    where
        Req: serde::Serialize,
        Resp: DeserializeOwned,
    {
        let payload =
            serde_json::to_string(request).map_err(|e| BackendError::Failed(e.to_string()))?;
        let reply = self.transport.exchange(&payload)?;
        serde_json::from_str(&reply).map_err(|e| BackendError::Malformed(e.to_string()))
    }
}

impl<T: Transport> InferenceBackend for WireBackend<T> {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn infer(&self, request: &InferenceRequest) -> Result<Posterior, BackendError> {
        if !self.capabilities.inference {
            return Err(BackendError::Unsupported("inference".to_owned()));
        }
        let posterior: Posterior = self.call(request)?;
        if !(posterior.mean.is_finite() && posterior.sd.is_finite() && posterior.sd >= 0.0) {
            return Err(BackendError::Malformed(
                "posterior mean or sd is not a valid value".to_owned(),
            ));
        }
        Ok(posterior)
    }
}

impl<T: Transport> DecisionBackend for WireBackend<T> {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, BackendError> {
        if !self.capabilities.decisions {
            return Err(BackendError::Unsupported("decisions".to_owned()));
        }
        let output: DecisionOutput = self.call(request)?;
        output
            .validate()
            .map_err(|e| BackendError::Malformed(e.to_string()))?;
        Ok(output)
    }
}
