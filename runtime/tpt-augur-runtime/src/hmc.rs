//! Hamiltonian Monte Carlo with leapfrog integration and finite-difference
//! gradients, operating in an *unconstrained* parameter space via support
//! transforms. Suitable for both continuous and bounded latent variables
//! (e.g. Beta ∈ (0,1), positive-only families).

use rand::Rng;
use std::thread;

use tpt_augur_ir::{log_joint, Env, Model, ModelItem};
use tpt_augur_std::seeded_rng;

use crate::common::initial_point;
use crate::engine::InferOptions;
use crate::trace::Trace;
use crate::transforms::{transform_for, Transform};

/// Unconstrained log-density `logp(theta(w)) + log|dtheta/dw|`. Writes the constrained point into
/// `theta` and reuses `env`, so the caller controls all allocation.
fn unconstrained_lp(
    model: &Model,
    transforms: &[Transform],
    w: &[f64],
    theta: &mut [f64],
    env: &mut Env,
) -> f64 {
    for (k, t) in transforms.iter().enumerate() {
        theta[k] = t.forward(w[k]).0;
    }
    let lp = log_joint(model, theta, env);
    let log_jac_sum: f64 = transforms
        .iter()
        .zip(w)
        .map(|(t, wk)| t.forward(*wk).1)
        .sum();
    lp + log_jac_sum
}

/// Central finite-difference gradient of the unconstrained log-density, written into `g`.
///
/// The position is perturbed in place in `wbuf` and restored, so no buffer is allocated per call.
fn gradient(
    model: &Model,
    transforms: &[Transform],
    w: &[f64],
    g: &mut [f64],
    scratch: &mut Scratch,
) {
    let h = 1e-4;
    scratch.wbuf.copy_from_slice(w);
    for k in 0..w.len() {
        let orig = w[k];
        scratch.wbuf[k] = orig + h;
        let lp = unconstrained_lp(
            model,
            transforms,
            &scratch.wbuf,
            &mut scratch.theta,
            &mut scratch.env,
        );
        scratch.wbuf[k] = orig - h;
        let lm = unconstrained_lp(
            model,
            transforms,
            &scratch.wbuf,
            &mut scratch.theta,
            &mut scratch.env,
        );
        scratch.wbuf[k] = orig;
        g[k] = (lp - lm) / (2.0 * h);
    }
}

/// Buffers reused across every leapfrog step and iteration of one chain.
struct Scratch {
    theta: Vec<f64>,
    env: Env,
    wbuf: Vec<f64>,
}

pub fn run(model: &Model, opts: &InferOptions, chain_idx: usize, out: &mut Vec<Vec<f64>>) {
    let d = model.prior_order.len();
    let mut rng = seeded_rng(opts.seed ^ (chain_idx as u64).wrapping_mul(0xC2B2AE35));
    let eps = opts.step_size;
    let l = opts.hmc_steps.max(1);

    // Build per-dimension transforms and the initial unconstrained point.
    let mut prior_exprs = Vec::new();
    collect_priors(model, &mut prior_exprs);
    let transforms: Vec<Transform> = prior_exprs.iter().map(transform_for).collect();
    let init = initial_point(model, chain_idx, opts.seed);
    let mut w: Vec<f64> = transforms
        .iter()
        .zip(&init)
        .map(|(t, x)| t.inverse(*x))
        .collect();

    let mut scratch = Scratch {
        theta: vec![0.0; d],
        env: Env::new(),
        wbuf: vec![0.0; d],
    };
    // Proposal-side buffers, reused every iteration.
    let mut w_prop = w.clone();
    let mut p0 = vec![0.0; d];
    let mut p = vec![0.0; d];
    let mut g = vec![0.0; d];

    let mut lp_w = unconstrained_lp(model, &transforms, &w, &mut scratch.theta, &mut scratch.env);
    let total = opts.num_warmup + opts.num_samples;

    for it in 0..total {
        for pk in p0.iter_mut() {
            *pk = tpt_augur_std::std_normal(&mut rng);
        }
        w_prop.copy_from_slice(&w);
        p.copy_from_slice(&p0);
        // Symmetric position leapfrog (q-half, p-full, q-half).
        for _ in 0..l {
            for k in 0..d {
                w_prop[k] += 0.5 * eps * p[k];
            }
            gradient(model, &transforms, &w_prop, &mut g, &mut scratch);
            for k in 0..d {
                p[k] += eps * g[k];
            }
            for k in 0..d {
                w_prop[k] += 0.5 * eps * p[k];
            }
        }
        let lp_prop = unconstrained_lp(
            model,
            &transforms,
            &w_prop,
            &mut scratch.theta,
            &mut scratch.env,
        );
        let kinetic0: f64 = p0.iter().map(|x| 0.5 * x * x).sum();
        let kinetic1: f64 = p.iter().map(|x| 0.5 * x * x).sum();
        let accept = (lp_prop - lp_w) + (kinetic0 - kinetic1);
        if accept >= 0.0 || rng.gen::<f64>().ln() < accept {
            std::mem::swap(&mut w, &mut w_prop);
            lp_w = lp_prop;
        }
        if it >= opts.num_warmup {
            let theta: Vec<f64> = transforms
                .iter()
                .zip(&w)
                .map(|(t, wk)| t.forward(*wk).0)
                .collect();
            out.push(theta);
        }
    }
}

pub fn run_all(model: &Model, opts: &InferOptions) -> Trace {
    // Fearless concurrency: each chain is an independent, deterministic-function
    // of its seed, so we sample them in parallel and collect the results. The
    // engines only touch thread-local RNG state and immutable model/option
    // data, so there is no shared mutable state to race on.
    let n = opts.num_chains;
    let mut handles = Vec::with_capacity(n);
    for c in 0..n {
        let model = model.clone();
        let opts = opts.clone();
        handles.push(thread::spawn(move || {
            let mut samples = Vec::with_capacity(opts.num_samples);
            run(&model, &opts, c, &mut samples);
            samples
        }));
    }
    let chains = handles
        .into_iter()
        .map(|h| h.join().expect("inference thread panicked"))
        .collect();
    Trace { chains }
}

fn collect_priors(model: &Model, out: &mut Vec<tpt_augur_frontend::Expr>) {
    for item in &model.items {
        match item {
            ModelItem::Prior { dist, .. } => out.push(dist.clone()),
            ModelItem::If {
                then_items,
                else_items,
                ..
            } => {
                collect_priors(
                    &Model {
                        items: then_items.clone(),
                        prior_order: model.prior_order.clone(),
                    },
                    out,
                );
                collect_priors(
                    &Model {
                        items: else_items.clone(),
                        prior_order: model.prior_order.clone(),
                    },
                    out,
                );
            }
            _ => {}
        }
    }
}
