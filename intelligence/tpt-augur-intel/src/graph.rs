//! Hierarchical decision graphs: a complex decision decomposed into binary questions.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::backend::DecisionBackend;
use crate::policy::{decide_verdict, Policy, Verdict, Verifier};
use crate::types::{BackendError, DecisionKind, DecisionRequest};

/// One node of a [`DecisionGraph`].
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// A binary question. The answer picks the next node.
    Test {
        request: DecisionRequest,
        if_true: String,
        if_false: String,
    },
    /// A final verdict.
    Leaf { verdict: Verdict },
}

/// The result of walking a graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// Node names visited, in order, ending with the node that produced the verdict.
    pub visited: Vec<String>,
    pub verdict: Verdict,
}

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("node `{0}` does not exist")]
    MissingNode(String),
    #[error("node `{0}` asks a question that is not binary")]
    NotBinary(String),
    #[error("graph loops back to an earlier node")]
    Cycle,
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// A decision graph. Each test node asks one binary question, and the answer chooses the next
/// node. A test whose verdict abstains or escalates stops the walk there.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionGraph {
    pub root: String,
    pub nodes: BTreeMap<String, Node>,
}

impl DecisionGraph {
    /// Decompose a conjunction into a chain of binary questions. The result is `true` only if
    /// every part is answered `true`, and the first `false` short-circuits the rest.
    pub fn conjunction(parts: Vec<DecisionRequest>) -> Self {
        let names: Vec<String> = (0..parts.len()).map(|i| format!("test_{i}")).collect();
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "true".to_owned(),
            Node::Leaf {
                verdict: Verdict::Choose(vec!["true".to_owned()]),
            },
        );
        nodes.insert(
            "false".to_owned(),
            Node::Leaf {
                verdict: Verdict::Choose(vec!["false".to_owned()]),
            },
        );
        for (i, request) in parts.into_iter().enumerate() {
            let if_true = names
                .get(i + 1)
                .cloned()
                .unwrap_or_else(|| "true".to_owned());
            nodes.insert(
                names[i].clone(),
                Node::Test {
                    request,
                    if_true,
                    if_false: "false".to_owned(),
                },
            );
        }
        let root = names.first().cloned().unwrap_or_else(|| "true".to_owned());
        Self { root, nodes }
    }

    /// Walk the graph from the root, asking the backend each binary question on the way.
    pub fn evaluate(
        &self,
        backend: &dyn DecisionBackend,
        policy: &Policy,
        verifier: Option<&dyn Verifier>,
    ) -> Result<Path, GraphError> {
        let mut visited = Vec::new();
        let mut current = self.root.clone();
        // A walk that never reaches a leaf must revisit a node, so this bound is never hit on a
        // graph that terminates.
        for _ in 0..=self.nodes.len() {
            visited.push(current.clone());
            let node = self
                .nodes
                .get(&current)
                .ok_or_else(|| GraphError::MissingNode(current.clone()))?;
            match node {
                Node::Leaf { verdict } => {
                    return Ok(Path {
                        visited,
                        verdict: verdict.clone(),
                    });
                }
                Node::Test {
                    request,
                    if_true,
                    if_false,
                } => {
                    if !matches!(request.kind, DecisionKind::Binary { .. }) {
                        return Err(GraphError::NotBinary(current));
                    }
                    let output = backend.decide(request)?;
                    output
                        .validate()
                        .map_err(|e| BackendError::Malformed(e.to_string()))?;
                    let verdict = decide_verdict(request, &output, policy, verifier);
                    current = match truth(&verdict) {
                        Some(true) => if_true.clone(),
                        Some(false) => if_false.clone(),
                        None => return Ok(Path { visited, verdict }),
                    };
                }
            }
        }
        Err(GraphError::Cycle)
    }
}

fn truth(verdict: &Verdict) -> Option<bool> {
    match verdict {
        Verdict::Choose(labels) if labels.len() == 1 && labels[0] == "true" => Some(true),
        Verdict::Choose(labels) if labels.len() == 1 && labels[0] == "false" => Some(false),
        _ => None,
    }
}
