//! Backend-independent probabilistic inference and structured decisions for Augur.
//!
//! The architecture has three layers:
//!
//! 1. **Abstractions.** [`InferenceBackend`] produces a [`Posterior`] for a model parameter.
//!    [`DecisionBackend`] answers a [`DecisionRequest`] with a validated [`DecisionOutput`]. Both
//!    declare what they can do through [`Capabilities`].
//! 2. **Policy.** A [`Policy`] turns an output into a [`Verdict`]: answer, abstain, or escalate.
//!    Decision graphs ([`DecisionGraph`]) decompose a complex decision into binary questions.
//! 3. **Orchestration.** [`orchestrate`] combines backends: cascades, fallbacks, ensembles, caches,
//!    batch and parallel evaluation, and streams. [`backend::Registry`] selects a backend at runtime
//!    from its declared capabilities.
//!
//! Concrete backends are [`NativeBackend`] (the Augur runtime), [`ReferenceBackend`] (canned
//! answers), and [`WireBackend`] (any engine reached through a [`Transport`]). The
//! [`conformance`] suites check any of them.
//!
//! [`axiom`] converts results to Axiom types (`tpt-axiom-core`).
//!
//! This crate depends only on Augur's own crates, Axiom's core crate, and general-purpose libraries.
//! It names no model provider or AI vendor.

pub mod axiom;
pub mod backend;
pub mod conformance;
pub mod graph;
pub mod metrics;
pub mod model;
pub mod native;
pub mod orchestrate;
pub mod policy;
pub mod primitives;
pub mod reference;
pub mod types;
pub mod wire;

pub use backend::{choose, DecisionBackend, InferenceBackend, Registry, Requirements};
pub use graph::{DecisionGraph, GraphError, Node, Path};
pub use model::ModelBuilder;
pub use native::NativeBackend;
pub use policy::{decide_verdict, HumanReview, LowConfidence, Policy, Verdict, Verifier};
pub use reference::ReferenceBackend;
pub use types::{
    BackendError, Capabilities, DecisionKind, DecisionOutput, DecisionRequest, Evidence, Gaussian,
    InferenceRequest, OutputError, Posterior,
};
pub use wire::{FnTransport, Transport, WireBackend};
