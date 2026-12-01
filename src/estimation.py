"""Parameter estimation for the Cholesky multivariate stochastic volatility model.

This module implements:
- IF2 (iterated filtering, second generation) with an augmented state-space
  particle filter, full particle swarm carry-over across iterations, and
  pomp-style continuous geometric cooling;
- repeated-simulation parameter recovery summaries (ME and RMSE), with optional
  multi-core execution via ProcessPoolExecutor;
- a particle marginal Metropolis-Hastings (PMMH) comparator using the
  bootstrap particle filter likelihood estimator.

Parameter constraints are enforced through unconstrained coordinates:
mu is unchanged, phi = sigmoid(eta_phi) in (0, 1) by default (or tanh(eta_phi)
when phi_bounds="stationary"), and sigma = exp(eta_sigma).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import matplotlib
import numpy as np
import pandas as pd
from particles import distributions as dists
from particles import mcmc
from particles import state_space_models as ssm
import particles

from src.base_model import (
    ChMSV2Asset,
    ChMSV4Asset,
    get_offdiag_pairs,
    get_parameter_names,
    params_dict_to_vectors,
    vectors_to_params_dict,
)

ArrayLike = Union[float, Sequence[float], np.ndarray]
PairIndexTriple = Tuple[int, int, int]


def _validate_phi_bounds(phi_bounds: str) -> None:
    if phi_bounds not in ("unit", "stationary"):
        raise ValueError("phi_bounds must be 'unit' or 'stationary'.")


def make_if2_initial_params(p: int) -> Dict[str, float]:
    """Return generic IF2 starting values independent of simulated or Table 2 truth."""
    params: Dict[str, float] = {}
    for i in range(1, p + 1):
        params[f"mu_{i}"] = 0.0
        params[f"phi_{i}"] = 0.75
        params[f"sigma_{i}"] = 0.25
    for i, j in get_offdiag_pairs(p):
        params[f"mu_{i}{j}"] = 0.0
        params[f"phi_{i}{j}"] = 0.75
        params[f"sigma_{i}{j}"] = 0.10
    return params


def params_to_unconstrained(
    params: Mapping[str, Any],
    p: int,
    phi_bounds: str = "unit",
) -> np.ndarray:
    """Map named ChMSV parameters to unconstrained coordinates eta."""
    _validate_phi_bounds(phi_bounds)
    mu, phi, sigma = params_dict_to_vectors(dict(params), p=p)
    if phi_bounds == "unit":
        if np.any(phi <= 0.0) or np.any(phi >= 1.0):
            raise ValueError("Every AR coefficient must satisfy 0 < phi < 1 when phi_bounds='unit'.")
        eta_phi = np.log(phi / (1.0 - phi))
    else:
        if np.any(np.abs(phi) >= 1.0):
            raise ValueError("Every AR coefficient must satisfy abs(phi) < 1.")
        eta_phi = np.arctanh(phi)
    if np.any(sigma <= 0.0):
        raise ValueError("Every innovation standard deviation must be positive.")
    return np.concatenate((mu, eta_phi, np.log(sigma)))


def unconstrained_to_vectors(
    eta: np.ndarray,
    p: int,
    phi_bounds: str = "unit",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map unconstrained coordinates eta back to ChMSV parameter vectors."""
    _validate_phi_bounds(phi_bounds)
    eta = np.asarray(eta, dtype=float)
    dx = p * (p + 1) // 2
    if eta.shape[-1] != 3 * dx:
        raise ValueError(f"Expected {3 * dx} transformed parameters, got {eta.shape}.")
    mu = eta[..., :dx]
    if phi_bounds == "unit":
        eta_phi = np.clip(eta[..., dx : 2 * dx], -12.0, 12.0)
        phi = 1.0 / (1.0 + np.exp(-eta_phi))
    else:
        eta_phi = np.clip(eta[..., dx : 2 * dx], -6.0, 6.0)
        phi = np.tanh(eta_phi)
    sigma = np.exp(np.clip(eta[..., 2 * dx :], -12.0, 5.0))
    return mu, phi, sigma


def unconstrained_to_params(
    eta: np.ndarray,
    p: int,
    phi_bounds: str = "unit",
) -> Dict[str, float]:
    """Map one unconstrained parameter vector to the named ChMSV dictionary."""
    mu, phi, sigma = unconstrained_to_vectors(np.asarray(eta), p=p, phi_bounds=phi_bounds)
    if mu.ndim != 1:
        raise ValueError("unconstrained_to_params expects one parameter vector.")
    return vectors_to_params_dict(mu, phi, sigma, p=p)


def _precompute_pairs_ij(p: int) -> Tuple[PairIndexTriple, ...]:
    pairs = get_offdiag_pairs(p)
    pair_map = {pair: k for k, pair in enumerate(pairs)}
    return tuple(
        (i - 1, j - 1, pair_map[(i, j)])
        for i in range(2, p + 1)
        for j in range(1, i)
    )


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling indices for normalized nonnegative weights."""
    weights = np.asarray(weights, dtype=float)
    n = weights.size
    positions = (rng.random() + np.arange(n, dtype=float)) / n
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side="right")


def _normalise_logweights(logw: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return normalized weights and log(sum(exp(logw))) using max-shift."""
    log_max = float(np.max(logw))
    if not np.isfinite(log_max):
        raise FloatingPointError("All particle weights are zero or non-finite.")
    w = np.exp(logw - log_max)
    weight_sum = float(np.sum(w))
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise FloatingPointError("Normalized weight sum is zero or non-finite.")
    return w / weight_sum, log_max + float(np.log(weight_sum))


def _log_observation_density(
    y: np.ndarray,
    x: np.ndarray,
    p: int,
    pairs_ij: Optional[Tuple[PairIndexTriple, ...]] = None,
    z_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized ChMSV Gaussian emission log density across N particles."""
    n = x.shape[0]
    if pairs_ij is None:
        pairs_ij = _precompute_pairs_ij(p)
    h = np.clip(x[:, :p], -50.0, 50.0)
    q = x[:, p:]
    if z_buf is None:
        z = np.broadcast_to(np.asarray(y, dtype=float), (n, p)).copy()
    else:
        z = z_buf
        z[:] = y
    for i, j, k in pairs_ij:
        z[:, i] -= q[:, k] * z[:, j]
    quad = np.sum(z * z * np.exp(-h), axis=1)
    logdet = np.sum(h, axis=1)
    return -0.5 * (p * np.log(2.0 * np.pi) + logdet + quad)


def _bootstrap_filter_augmented(
    y_obs: np.ndarray,
    eta_particles: np.ndarray,
    perturbation_sd: np.ndarray,
    rng: np.random.Generator,
    *,
    p: int,
    pairs_ij: Tuple[PairIndexTriple, ...],
    cooling_factor: float,
    cooling_period: float,
    iteration_idx: int,
    phi_bounds: str = "unit",
    store_path: bool = False,
) -> Dict[str, Any]:
    """One IF2 filtering pass carrying the augmented (X_t, eta_t) swarm."""
    y_obs = np.asarray(y_obs, dtype=float)
    if y_obs.ndim != 2:
        raise ValueError("y_obs must have shape (T, p).")
    T, y_dim = y_obs.shape
    if y_dim != p:
        raise ValueError("p must equal y_obs.shape[1].")
    dx = p * (p + 1) // 2
    npar = 3 * dx
    eta = np.array(eta_particles, dtype=float, copy=True)
    if eta.ndim != 2 or eta.shape[1] != npar:
        raise ValueError(f"eta_particles must have shape (N, {npar}).")
    n_particles = eta.shape[0]
    perturbation_sd = np.asarray(perturbation_sd, dtype=float)
    if perturbation_sd.shape != (npar,) or np.any(perturbation_sd < 0):
        raise ValueError(f"perturbation_sd must be nonnegative with shape ({npar},).")

    x = np.empty((n_particles, dx), dtype=float)
    z_buf = np.empty((n_particles, p), dtype=float)
    log_n = float(np.log(n_particles))
    loglik = 0.0
    ess = np.empty(T, dtype=float)
    parameter_means = np.empty((T, npar), dtype=float) if store_path else None
    state_means = np.empty((T, dx), dtype=float) if store_path else None

    for t in range(T):
        # Continuous pomp-style geometric cooling within each IF2 pass.
        alpha = cooling_factor ** ((iteration_idx + t / T) / cooling_period)
        eta += rng.standard_normal((n_particles, npar)) * (perturbation_sd * alpha)
        mu, phi, sigma = unconstrained_to_vectors(eta, p=p, phi_bounds=phi_bounds)

        if t == 0:
            # Szczepocki (2023): X_0 is initialized at the unconditional means.
            x = mu.copy()
        else:
            x = mu + phi * (x - mu) + sigma * rng.standard_normal((n_particles, dx))

        logg = _log_observation_density(y_obs[t], x, p=p, pairs_ij=pairs_ij, z_buf=z_buf)
        weights, log_norm = _normalise_logweights(logg)
        loglik += log_norm - log_n
        ess[t] = 1.0 / float(np.sum(weights * weights))

        if store_path:
            parameter_means[t] = np.sum(weights[:, None] * eta, axis=0)
            state_means[t] = np.sum(weights[:, None] * x, axis=0)

        # IF2 resamples the complete augmented particle (latent state and parameters).
        ancestors = _systematic_resample(weights, rng)
        eta = eta[ancestors]
        x = x[ancestors]

    eta_update = np.mean(eta, axis=0)
    return {
        "eta_particles": eta,
        "eta_update": eta_update,
        "log_likelihood": float(loglik),
        "ess": ess,
        "parameter_path": parameter_means,
        "state_path": state_means,
        "eta_final_particles": eta,
        "x_final_particles": x,
    }


def run_if2(
    y_obs: np.ndarray,
    initial_params: Mapping[str, Any],
    *,
    p: Optional[int] = None,
    n_particles: int = 1000,
    n_iterations: int = 200,
    rw_sd: ArrayLike = 0.005,
    cooling_factor: float = 0.5,
    cooling_period: float = 50.0,
    phi_bounds: str = "unit",
    seed: Optional[int] = None,
    store_parameter_paths: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Estimate ChMSV parameters using Iterated Filtering (IF2).

    Carries the full resampled parameter swarm across iterations and applies
    continuous geometric cooling `cooling_factor ** ((m + t/T) / cooling_period)`
    matching `pomp::mif2`.
    """
    _validate_phi_bounds(phi_bounds)
    y_obs = np.asarray(y_obs, dtype=float)
    if y_obs.ndim != 2:
        raise ValueError("y_obs must have shape (T, p).")
    inferred_p = int(y_obs.shape[1])
    p = inferred_p if p is None else int(p)
    if p != inferred_p:
        raise ValueError("p must equal y_obs.shape[1].")
    if n_particles < 2 or n_iterations < 1:
        raise ValueError("n_particles must be >= 2 and n_iterations >= 1.")
    if not (0.0 < cooling_factor <= 1.0):
        raise ValueError("cooling_factor must lie in (0, 1].")
    if cooling_period <= 0.0:
        raise ValueError("cooling_period must be positive.")

    eta_init = params_to_unconstrained(initial_params, p=p, phi_bounds=phi_bounds)
    npar = eta_init.size
    rw_sd_arr = np.asarray(rw_sd, dtype=float)
    if rw_sd_arr.ndim == 0:
        rw_sd_arr = np.full(npar, float(rw_sd_arr))
    if rw_sd_arr.shape != (npar,):
        raise ValueError(f"rw_sd must be scalar or a vector of length {npar}.")
    if np.any(rw_sd_arr < 0.0):
        raise ValueError("rw_sd entries must be nonnegative.")

    pairs_ij = _precompute_pairs_ij(p)
    rng = np.random.default_rng(seed)
    eta_particles = np.repeat(eta_init[None, :], n_particles, axis=0)

    history_eta = np.empty((n_iterations + 1, npar), dtype=float)
    history_eta[0] = eta_init
    history_loglik = np.empty(n_iterations, dtype=float)
    history_ess = np.empty((n_iterations, y_obs.shape[0]), dtype=float)
    history_rw_sd = np.empty((n_iterations, npar), dtype=float)
    final_pass: Dict[str, Any] = {}

    for m in range(n_iterations):
        result = _bootstrap_filter_augmented(
            y_obs,
            eta_particles,
            rw_sd_arr,
            rng,
            p=p,
            pairs_ij=pairs_ij,
            cooling_factor=cooling_factor,
            cooling_period=cooling_period,
            iteration_idx=m,
            phi_bounds=phi_bounds,
            store_path=store_parameter_paths and (m == n_iterations - 1),
        )
        eta_particles = result["eta_particles"]
        history_eta[m + 1] = result["eta_update"]
        history_loglik[m] = result["log_likelihood"]
        history_ess[m] = result["ess"]
        history_rw_sd[m] = rw_sd_arr * (cooling_factor ** (m / cooling_period))
        final_pass = result
        if verbose and (m == 0 or (m + 1) % max(1, n_iterations // 10) == 0 or m == n_iterations - 1):
            print(
                f"IF2 iteration {m + 1:4d}/{n_iterations}: "
                f"logLik={history_loglik[m]:.3f}, "
                f"mean ESS={np.mean(history_ess[m]):.1f}, "
                f"max |eta update|={np.max(np.abs(history_eta[m + 1] - history_eta[m])):.3g}"
            )

    eta_hat = history_eta[-1]
    params_hat = unconstrained_to_params(eta_hat, p=p, phi_bounds=phi_bounds)
    return {
        "params": params_hat,
        "eta": eta_hat,
        "parameter_names": get_parameter_names(p),
        "parameter_history_eta": history_eta,
        "parameter_history": [unconstrained_to_params(row, p=p, phi_bounds=phi_bounds) for row in history_eta],
        "log_likelihood_history": history_loglik,
        "ess_history": history_ess,
        "rw_sd_history": history_rw_sd,
        "final_parameter_path": final_pass["parameter_path"],
        "final_state_path": final_pass["state_path"],
        "final_ess": final_pass["ess"],
        "n_particles": n_particles,
        "n_iterations": n_iterations,
        "cooling_factor": cooling_factor,
        "cooling_period": cooling_period,
        "phi_bounds": phi_bounds,
        "p": p,
    }


def simulate_chmsv(
    params: Mapping[str, Any],
    T: int,
    p: int,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Simulate a ChMSV dataset using the repository's state and observation order."""
    if T < 1:
        raise ValueError("T must be positive.")
    mu, phi, sigma = params_dict_to_vectors(dict(params), p=p)
    dx = p * (p + 1) // 2
    rng = np.random.default_rng(seed)
    x = np.empty((T, dx), dtype=float)
    y = np.empty((T, p), dtype=float)
    x[0] = mu
    pairs = get_offdiag_pairs(p)
    for t in range(T):
        if t > 0:
            x[t] = mu + phi * (x[t - 1] - mu) + sigma * rng.standard_normal(dx)
        h = np.clip(x[t, :p], -50.0, 50.0)
        z = np.exp(0.5 * h) * rng.standard_normal(p)
        y[t] = z
        for k, (i, j) in enumerate(pairs):
            y[t, i - 1] += x[t, p + k] * z[j - 1]
    return {"y_obs": y, "x_true": x}


def _recovery_single_run(task_args: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    """Top-level picklable worker for parallel IF2 recovery replications."""
    (
        run_idx,
        true_params,
        initial_params,
        p,
        T,
        n_particles,
        n_iterations,
        rw_sd,
        cooling_factor,
        cooling_period,
        phi_bounds,
        seed,
        verbose,
    ) = task_args
    simulated = simulate_chmsv(true_params, T=T, p=p, seed=seed)
    fit = run_if2(
        simulated["y_obs"],
        initial_params,
        p=p,
        n_particles=n_particles,
        n_iterations=n_iterations,
        rw_sd=rw_sd,
        cooling_factor=cooling_factor,
        cooling_period=cooling_period,
        phi_bounds=phi_bounds,
        seed=seed + 100000,
        store_parameter_paths=False,
        verbose=verbose,
    )
    return run_idx, {"seed": seed, "fit": fit}


def run_if2_recovery_benchmark(
    *,
    true_params: Mapping[str, Any],
    initial_params: Mapping[str, Any],
    p: int = 4,
    T: int = 1258,
    n_datasets: int = 10,
    n_particles: int = 1000,
    n_iterations: int = 200,
    rw_sd: ArrayLike = 0.005,
    cooling_factor: float = 0.5,
    cooling_period: float = 50.0,
    phi_bounds: str = "unit",
    base_seed: int = 1000,
    n_jobs: int = 1,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Repeated independent simulation and IF2 estimation; report ME and RMSE."""
    _validate_phi_bounds(phi_bounds)
    names = get_parameter_names(p)
    truth = params_dict_to_vectors(dict(true_params), p=p)
    truth_dict = vectors_to_params_dict(*truth, p=p)
    truth_vec = np.array([truth_dict[name] for name in names], dtype=float)
    estimates = np.empty((n_datasets, len(names)), dtype=float)
    logliks = np.empty(n_datasets, dtype=float)
    run_records: Sequence[Optional[Dict[str, Any]]] = [None] * n_datasets

    tasks = [
        (
            r,
            dict(true_params),
            dict(initial_params),
            p,
            T,
            n_particles,
            n_iterations,
            rw_sd,
            cooling_factor,
            cooling_period,
            phi_bounds,
            base_seed + r,
            verbose and (n_jobs == 1),
        )
        for r in range(n_datasets)
    ]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for r, record in executor.map(_recovery_single_run, tasks):
                fit = record["fit"]
                estimates[r] = np.array([fit["params"][name] for name in names], dtype=float)
                logliks[r] = fit["log_likelihood_history"][-1]
                run_records[r] = record
                if verbose:
                    print(
                        f"Recovery dataset {r + 1}/{n_datasets} completed "
                        f"(final logLik={logliks[r]:.2f})."
                    )
    else:
        for task in tasks:
            r, record = _recovery_single_run(task)
            fit = record["fit"]
            estimates[r] = np.array([fit["params"][name] for name in names], dtype=float)
            logliks[r] = fit["log_likelihood_history"][-1]
            run_records[r] = record
            if verbose:
                print(
                    f"Recovery dataset {r + 1}/{n_datasets} completed "
                    f"(final logLik={logliks[r]:.2f})."
                )

    errors = estimates - truth_vec[None, :]
    me = np.mean(errors, axis=0)
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    summary = pd.DataFrame(
        {"Parameter": names, "True value": truth_vec, "ME": me, "RMSE": rmse}
    )
    return {
        "summary": summary,
        "estimates": estimates,
        "errors": errors,
        "log_likelihoods": logliks,
        "truth": truth_vec,
        "parameter_names": names,
        "runs": [rec for rec in run_records if rec is not None],
        "n_datasets": n_datasets,
        "p": p,
        "T": T,
    }


def _bootstrap_loglikelihood(
    y_obs: np.ndarray,
    eta: np.ndarray,
    n_particles: int,
    rng: np.random.Generator,
    *,
    p: int,
    pairs_ij: Tuple[PairIndexTriple, ...],
    phi_bounds: str = "unit",
) -> float:
    """Bootstrap PF log-likelihood estimate for fixed parameters (PMMH target)."""
    y_obs = np.asarray(y_obs, dtype=float)
    T, y_dim = y_obs.shape
    if y_dim != p:
        raise ValueError("p must equal y_obs.shape[1].")
    dx = p * (p + 1) // 2
    mu, phi, sigma = unconstrained_to_vectors(eta, p=p, phi_bounds=phi_bounds)
    x = np.repeat(mu[None, :], n_particles, axis=0)
    z_buf = np.empty((n_particles, p), dtype=float)
    log_n = float(np.log(n_particles))
    loglik = 0.0
    for t in range(T):
        if t > 0:
            x = mu + phi * (x - mu) + sigma * rng.standard_normal((n_particles, dx))
        logg = _log_observation_density(y_obs[t], x, p=p, pairs_ij=pairs_ij, z_buf=z_buf)
        weights, log_norm = _normalise_logweights(logg)
        loglik += log_norm - log_n
        ancestors = _systematic_resample(weights, rng)
        x = x[ancestors]
    return float(loglik)


def _normal_logprior_eta(eta: np.ndarray, prior_mean: np.ndarray, prior_sd: np.ndarray) -> float:
    z = (eta - prior_mean) / prior_sd
    return float(-0.5 * np.sum(z * z) - np.sum(np.log(prior_sd)) - 0.5 * eta.size * np.log(2.0 * np.pi))


def run_pmmh(
    y_obs: np.ndarray,
    initial_params: Mapping[str, Any],
    *,
    p: Optional[int] = None,
    n_particles: int = 1000,
    n_iterations: int = 20000,
    burnin: int = 5000,
    proposal_sd: ArrayLike = 0.02,
    prior_center_params: Optional[Mapping[str, Any]] = None,
    prior_sd: ArrayLike = 2.0,
    phi_bounds: str = "unit",
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Particle marginal Metropolis-Hastings (PMMH) for the full ChMSV vector.

    Uses a proper Gaussian prior on unconstrained eta coordinates. The bootstrap
    PF supplies an unbiased likelihood estimator for the pseudo-marginal update.
    """
    _validate_phi_bounds(phi_bounds)
    y_obs = np.asarray(y_obs, dtype=float)
    if y_obs.ndim != 2:
        raise ValueError("y_obs must have shape (T, p).")
    inferred_p = int(y_obs.shape[1])
    p = inferred_p if p is None else int(p)
    if p != inferred_p:
        raise ValueError("p must equal y_obs.shape[1].")
    if not (0 <= burnin < n_iterations):
        raise ValueError("burnin must satisfy 0 <= burnin < n_iterations.")

    eta = params_to_unconstrained(initial_params, p=p, phi_bounds=phi_bounds)
    npar = eta.size
    proposal_sd_arr = np.asarray(proposal_sd, dtype=float)
    if proposal_sd_arr.ndim == 0:
        proposal_sd_arr = np.full(npar, float(proposal_sd_arr))
    prior_sd_arr = np.asarray(prior_sd, dtype=float)
    if prior_sd_arr.ndim == 0:
        prior_sd_arr = np.full(npar, float(prior_sd_arr))
    if proposal_sd_arr.shape != (npar,) or prior_sd_arr.shape != (npar,):
        raise ValueError(f"proposal_sd and prior_sd must be scalar or length {npar}.")
    if np.any(proposal_sd_arr <= 0) or np.any(prior_sd_arr <= 0):
        raise ValueError("Proposal and prior standard deviations must be positive.")

    pairs_ij = _precompute_pairs_ij(p)
    prior_center = (
        eta if prior_center_params is None
        else params_to_unconstrained(prior_center_params, p=p, phi_bounds=phi_bounds)
    )
    rng = np.random.default_rng(seed)
    current_logprior = _normal_logprior_eta(eta, prior_center, prior_sd_arr)
    current_loglik = _bootstrap_loglikelihood(
        y_obs, eta, n_particles, rng, p=p, pairs_ij=pairs_ij, phi_bounds=phi_bounds
    )

    chain = np.empty((n_iterations, npar), dtype=float)
    loglik_chain = np.empty(n_iterations, dtype=float)
    accepted = np.zeros(n_iterations, dtype=bool)

    for m in range(n_iterations):
        proposal = eta + rng.standard_normal(npar) * proposal_sd_arr
        proposal_logprior = _normal_logprior_eta(proposal, prior_center, prior_sd_arr)
        try:
            proposal_loglik = _bootstrap_loglikelihood(
                y_obs, proposal, n_particles, rng, p=p, pairs_ij=pairs_ij, phi_bounds=phi_bounds
            )
        except FloatingPointError:
            proposal_loglik = -np.inf

        log_ratio = proposal_loglik + proposal_logprior - current_loglik - current_logprior
        if np.isfinite(log_ratio) and np.log(rng.random()) < min(0.0, log_ratio):
            eta = proposal
            current_loglik = proposal_loglik
            current_logprior = proposal_logprior
            accepted[m] = True
        chain[m] = eta
        loglik_chain[m] = current_loglik
        if verbose and (m == 0 or (m + 1) % max(1, n_iterations // 10) == 0):
            print(
                f"PMMH iteration {m + 1}/{n_iterations}: "
                f"acceptance={accepted[:m + 1].mean():.3f}, "
                f"logLik estimate={current_loglik:.3f}"
            )

    retained = chain[burnin:]
    mu_mat, phi_mat, sigma_mat = unconstrained_to_vectors(retained, p=p, phi_bounds=phi_bounds)
    natural_samples = np.concatenate((mu_mat, phi_mat, sigma_mat), axis=1)
    # Reorder columns to match get_parameter_names(p): (mu_i, phi_i, sigma_i, mu_ij, phi_ij, sigma_ij).
    dx = p * (p + 1) // 2
    col_order = []
    for k in range(dx):
        col_order.extend((k, dx + k, 2 * dx + k))
    natural_samples = natural_samples[:, col_order]

    names = get_parameter_names(p)
    posterior_mean = dict(zip(names, np.mean(natural_samples, axis=0)))
    posterior_sd = dict(zip(names, np.std(natural_samples, axis=0, ddof=1)))
    return {
        "chain_eta": chain,
        "samples": natural_samples,
        "log_likelihood_chain": loglik_chain,
        "accepted": accepted,
        "acceptance_rate": float(np.mean(accepted)),
        "posterior_mean": posterior_mean,
        "posterior_sd": posterior_sd,
        "parameter_names": names,
        "burnin": burnin,
        "n_particles": n_particles,
        "phi_bounds": phi_bounds,
        "p": p,
    }


def parameter_estimate_table(
    estimates: Mapping[str, float],
    reference: Optional[Mapping[str, float]] = None,
    p: int = 4,
) -> pd.DataFrame:
    """Create an ordered parameter table, optionally with reference and errors."""
    names = get_parameter_names(p)
    rows = []
    for name in names:
        row: Dict[str, Any] = {"Parameter": name, "Estimate": float(estimates[name])}
        if reference is not None:
            row["Reference"] = float(reference[name])
            row["Error"] = row["Estimate"] - row["Reference"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Role 4: Bayesian PMMH via `particles.mcmc.PMMH` & Head-to-Head Diagnostics
# ---------------------------------------------------------------------------
def _map_unconstrained_to_chmsv(kwargs: Mapping[str, Any]) -> Dict[str, float]:
    """Convert unconstrained PMMH parameter dict into natural ChMSV parameters."""
    mapped: Dict[str, float] = {}
    for key, val in kwargs.items():
        if key.startswith("phi_u_"):
            suffix = key[len("phi_u_") :]
            mapped[f"phi_{suffix}"] = float(1.0 / (1.0 + np.exp(-np.clip(float(val), -12.0, 12.0))))
        elif key.startswith("log_sigma_"):
            suffix = key[len("log_sigma_") :]
            mapped[f"sigma_{suffix}"] = float(np.exp(np.clip(float(val), -12.0, 5.0)))
        else:
            mapped[key] = float(val)
    return mapped


class ChMSV2Unconstrained(ChMSV2Asset):
    """Top-level picklable 2-asset ChMSV subclass accepting unconstrained PMMH parameters."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**_map_unconstrained_to_chmsv(kwargs))


class ChMSV4Unconstrained(ChMSV4Asset):
    """Top-level picklable 4-asset ChMSV subclass accepting unconstrained PMMH parameters."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**_map_unconstrained_to_chmsv(kwargs))


def build_pmmh_prior(p: int) -> dists.StructDist:
    """Build weakly informative Bayesian prior with unit-interval persistence phi in (0, 1)."""
    prior_dict: Dict[str, dists.ProbDist] = {}
    for i in range(1, p + 1):
        prior_dict[f"mu_{i}"] = dists.Normal(loc=0.0, scale=2.0)
        prior_dict[f"phi_u_{i}"] = dists.LogitD(dists.Beta(2.0, 1.5))
        prior_dict[f"log_sigma_{i}"] = dists.Normal(loc=float(np.log(0.3)), scale=0.8)
    for i, j in get_offdiag_pairs(p):
        prior_dict[f"mu_{i}{j}"] = dists.Normal(loc=0.0, scale=1.0)
        prior_dict[f"phi_u_{i}{j}"] = dists.LogitD(dists.Beta(2.0, 1.5))
        prior_dict[f"log_sigma_{i}{j}"] = dists.Normal(loc=float(np.log(0.1)), scale=1.0)
    return dists.StructDist(prior_dict)


def _build_pmmh_rw_cov(
    prior: dists.StructDist,
    p: int,
    proposal_scale: Optional[float] = None,
) -> np.ndarray:
    """Build diagonal random-walk covariance ordered identically to `prior.dtype`."""
    scale_mult = float(1.0 if p == 2 else 0.45) if proposal_scale is None else float(proposal_scale)
    sds = []
    for name, _ in prior.dtype:
        if name.startswith("mu_"):
            suffix = name[3:]
            sd = 0.06 if len(suffix) == 1 else 0.03
        elif name.startswith("phi_u_"):
            sd = 0.28
        elif name.startswith("log_sigma_"):
            sd = 0.10
        else:
            sd = 0.05
        sds.append(sd * scale_mult)
    return np.diag(np.asarray(sds, dtype=float) ** 2)


def _make_pmmh_init(
    y_obs: np.ndarray,
    prior: dists.StructDist,
    p: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize PMMH chain near sample-covariance LDL' factor plus jitter (data-only)."""
    cov_sample = np.cov(np.asarray(y_obs, dtype=float).T)
    if cov_sample.ndim == 0:
        cov_sample = np.array([[float(cov_sample)]])
    cov_sample = cov_sample + 1e-4 * np.eye(p)
    chol = np.linalg.cholesky(cov_sample)
    diag = np.maximum(np.diag(chol), 1e-3)
    unit_lower = chol / diag[None, :]
    h0 = 2.0 * np.log(diag)

    th0 = np.empty(1, dtype=prior.dtype)
    for i in range(1, p + 1):
        th0[f"mu_{i}"] = h0[i - 1] + float(rng.normal(0.0, 0.15))
        th0[f"phi_u_{i}"] = 1.1 + float(rng.normal(0.0, 0.25))
        th0[f"log_sigma_{i}"] = float(np.log(0.25) + rng.normal(0.0, 0.15))
    for i, j in get_offdiag_pairs(p):
        th0[f"mu_{i}{j}"] = float(unit_lower[i - 1, j - 1] + rng.normal(0.0, 0.05))
        th0[f"phi_u_{i}{j}"] = 0.7 + float(rng.normal(0.0, 0.25))
        th0[f"log_sigma_{i}{j}"] = float(np.log(0.08) + rng.normal(0.0, 0.15))
    return th0


def _pmmh_single_chain(task_args: Tuple[Any, ...]) -> Tuple[int, pd.DataFrame, Dict[str, Any]]:
    """Top-level picklable worker executing one `particles.mcmc.PMMH` chain."""
    (
        run_idx,
        y_obs,
        p,
        out_dir_str,
        Nx,
        niter,
        chain_seed,
        ess_rmin,
        proposal_scale,
    ) = task_args

    rng = np.random.default_rng(chain_seed)
    np.random.seed(chain_seed)

    ssm_cls = ChMSV2Unconstrained if p == 2 else ChMSV4Unconstrained
    prior = build_pmmh_prior(p)
    rw_cov = _build_pmmh_rw_cov(prior, p=p, proposal_scale=proposal_scale)
    th0 = _make_pmmh_init(y_obs, prior, p=p, rng=rng)

    t0 = time.perf_counter()
    sampler = mcmc.PMMH(
        niter=int(niter),
        verbose=0,
        ssm_cls=ssm_cls,
        prior=prior,
        data=y_obs,
        smc_options={"resampling": "systematic", "ESSrmin": float(ess_rmin)},
        Nx=int(Nx),
        theta0=th0,
        adaptive=False,
        rw_cov=rw_cov,
    )
    sampler.run()
    elapsed = float(time.perf_counter() - t0)

    names = get_parameter_names(p)
    natural_cols: Dict[str, np.ndarray] = {}
    for name in names:
        if name.startswith("phi_"):
            raw = sampler.chain.theta[f"phi_u_{name[4:]}"]
            natural_cols[name] = 1.0 / (1.0 + np.exp(-np.clip(raw, -12.0, 12.0)))
        elif name.startswith("sigma_"):
            raw = sampler.chain.theta[f"log_sigma_{name[6:]}"]
            natural_cols[name] = np.exp(np.clip(raw, -12.0, 5.0))
        else:
            natural_cols[name] = np.asarray(sampler.chain.theta[name], dtype=float)

    chain_df = pd.DataFrame(natural_cols, columns=names)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    chain_df.to_csv(out_dir / f"chain_{run_idx:02d}.csv", index=False)

    burn_idx = len(chain_df) // 2
    run_info = {
        "run": int(run_idx),
        "seed": int(chain_seed),
        "seconds": elapsed,
        "acceptance_rate": float(sampler.acc_rate),
        "Nx": int(Nx),
        "niter": int(niter),
        "mean_lpost": float(np.mean(sampler.chain.lpost[burn_idx:])),
    }
    return run_idx, chain_df, run_info


def benchmark(
    y_obs: np.ndarray,
    p: int,
    folder: Union[str, Path],
    *,
    Nx: int = 500,
    niter: int = 4000,
    runs: int = 6,
    seed: int = 100,
    workers: int = 1,
    ess_rmin: Optional[float] = None,
    proposal_scale: Optional[float] = None,
) -> Tuple[Sequence[pd.DataFrame], pd.DataFrame]:
    """Run multi-chain `particles.mcmc.PMMH`, persist CSV chains, and return diagnostics."""
    y_arr = np.asarray(y_obs, dtype=float)
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_ess = float(0.5 if p == 2 else 1.0) if ess_rmin is None else float(ess_rmin)

    tasks = [
        (
            r + 1,
            y_arr,
            int(p),
            str(out_dir),
            int(Nx),
            int(niter),
            int(seed + r),
            resolved_ess,
            proposal_scale,
        )
        for r in range(runs)
    ]

    chains: Sequence[Optional[pd.DataFrame]] = [None] * runs
    records: Sequence[Optional[Dict[str, Any]]] = [None] * runs

    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            for run_idx, chain_df, run_info in executor.map(_pmmh_single_chain, tasks):
                chains[run_idx - 1] = chain_df
                records[run_idx - 1] = run_info
                print(
                    f"  Chain {run_idx:02d}/{runs} (seed={run_info['seed']}): "
                    f"{run_info['seconds']:.1f}s, acc={run_info['acceptance_rate']:.1%}, "
                    f"mean lpost={run_info['mean_lpost']:.2f}"
                )
    else:
        for task in tasks:
            run_idx, chain_df, run_info = _pmmh_single_chain(task)
            chains[run_idx - 1] = chain_df
            records[run_idx - 1] = run_info
            print(
                f"  Chain {run_idx:02d}/{runs} (seed={run_info['seed']}): "
                f"{run_info['seconds']:.1f}s, acc={run_info['acceptance_rate']:.1%}, "
                f"mean lpost={run_info['mean_lpost']:.2f}"
            )

    runs_df = pd.DataFrame([rec for rec in records if rec is not None])
    runs_df.to_csv(out_dir / "runs.csv", index=False)
    return [ch for ch in chains if ch is not None], runs_df


def _chain_ar1_ess(x: np.ndarray) -> float:
    n = x.size
    if n < 4:
        return float(n)
    if np.std(x) < 1e-12:
        return 1.0
    x0 = x[:-1] - np.mean(x[:-1])
    x1 = x[1:] - np.mean(x[1:])
    denom = np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1))
    rho = 0.0 if denom <= 0.0 else float(np.sum(x0 * x1) / denom)
    rho = float(np.clip(rho, -0.99, 0.99))
    ess = n * (1.0 - rho) / (1.0 + rho)
    return float(np.clip(ess, 1.0, float(n)))


def _split_rhat_and_ess(halves: np.ndarray) -> Tuple[float, float]:
    """Compute Gelman-Rubin split R-hat and effective sample size across split halves."""
    m_chains, n_per = halves.shape
    if m_chains < 2 or n_per < 4:
        return 1.0, float(m_chains * n_per)
    chain_means = np.mean(halves, axis=1)
    chain_vars = np.var(halves, axis=1, ddof=1)
    within = float(np.mean(chain_vars))
    if within <= 1e-18:
        return 1.0, float(m_chains * n_per)
    between = float(n_per * np.var(chain_means, ddof=1))
    var_hat = ((n_per - 1.0) / n_per) * within + (between / n_per)
    rhat = float(np.sqrt(max(var_hat / within, 1.0)))

    # Initial-positive-sequence autocorrelation sum across split chains
    max_lag = min(n_per // 2, 100)
    acov_sum = 0.0
    prev_pair = np.inf
    for k in range(1, max_lag, 2):
        rho_k = []
        for lag in (k, k + 1):
            if lag >= n_per:
                rho_k.append(0.0)
                continue
            covs = []
            for c in range(m_chains):
                y = halves[c] - chain_means[c]
                covs.append(float(np.dot(y[:-lag], y[lag:]) / n_per))
            rho_val = 1.0 - (within - float(np.mean(covs))) / max(var_hat, 1e-18)
            rho_k.append(rho_val)
        pair_sum = rho_k[0] + rho_k[1]
        if pair_sum <= 0.0 or pair_sum > prev_pair:
            break
        acov_sum += pair_sum
        prev_pair = pair_sum

    tau = max(1.0 + 2.0 * acov_sum, 1.0)
    ess = float(np.clip((m_chains * n_per) / tau, 1.0, float(m_chains * n_per)))
    return rhat, ess


def summarize(
    chains: Sequence[pd.DataFrame],
    reference: Mapping[str, float],
    *,
    simulated: bool = True,
    burn: float = 0.5,
) -> pd.DataFrame:
    """Summarize multi-chain PMMH posterior means, intervals, split R-hat, and errors."""
    names = list(chains[0].columns)
    post_arrays = []
    split_arrays = []
    for ch in chains:
        start = int(burn * len(ch))
        arr = ch.iloc[start:][names].to_numpy(dtype=float)
        post_arrays.append(arr)
        half = arr.shape[0] // 2
        if half >= 4:
            split_arrays.append(arr[:half])
            split_arrays.append(arr[half : 2 * half])

    pooled = np.vstack(post_arrays)
    chain_means = np.vstack([arr.mean(axis=0) for arr in post_arrays])
    split_tensor = np.stack(split_arrays, axis=0) if split_arrays else None

    rows = []
    for j, name in enumerate(names):
        col = pooled[:, j]
        rhat, ess_split = (
            _split_rhat_and_ess(split_tensor[:, :, j])
            if split_tensor is not None
            else (np.nan, float(pooled.shape[0]))
        )
        ess_ar1 = float(sum(_chain_ar1_ess(arr[:, j]) for arr in post_arrays))
        ref_val = float(reference[name])
        row: Dict[str, Any] = {
            "PMMH_mean": float(np.mean(col)),
            "q025": float(np.quantile(col, 0.025)),
            "q975": float(np.quantile(col, 0.975)),
            "run_sd": float(np.std(chain_means[:, j], ddof=1)) if len(post_arrays) > 1 else 0.0,
            "ess_ar1": ess_ar1,
            "split_Rhat": rhat,
            "ess_split": ess_split,
            "reference": ref_val,
        }
        if simulated:
            errs = chain_means[:, j] - ref_val
            row["ME"] = float(np.mean(errs))
            row["RMSE"] = float(np.sqrt(np.mean(errs**2)))
        rows.append(row)

    df = pd.DataFrame(rows, index=names)
    df.index.name = "parameter"
    return df


def compute_likelihood_noise(
    y_obs: np.ndarray,
    params: Mapping[str, float],
    *,
    p: int = 4,
    particle_counts: Sequence[int] = (250, 500, 1000, 2000),
    repeats: int = 8,
    ess_rmin: float = 1.0,
    seed: int = 9100,
) -> pd.DataFrame:
    """Measure Bootstrap PF log-likelihood noise and runtime across particle counts."""
    y_arr = np.asarray(y_obs, dtype=float)
    ssm_cls = ChMSV2Asset if p == 2 else ChMSV4Asset
    model = ssm_cls(**dict(params))
    rows = []
    for idx, n_part in enumerate(particle_counts):
        lls = []
        times = []
        for r in range(repeats):
            np.random.seed(int(seed + idx * 100 + r))
            t0 = time.perf_counter()
            alg = particles.SMC(
                fk=ssm.Bootstrap(ssm=model, data=y_arr),
                N=int(n_part),
                resampling="systematic",
                ESSrmin=float(ess_rmin),
                collect="off",
            )
            alg.run()
            times.append(time.perf_counter() - t0)
            lls.append(float(alg.logLt))
        rows.append(
            {
                "N": int(n_part),
                "mean_log_likelihood": float(np.mean(lls)),
                "sd_log_likelihood": float(np.std(lls, ddof=1)) if repeats > 1 else 0.0,
                "seconds_per_filter": float(np.mean(times)),
                "repeats": int(repeats),
            }
        )
    return pd.DataFrame(rows)


def compare_likelihood(
    y_obs: np.ndarray,
    points: Mapping[str, Mapping[str, float]],
    *,
    p: int = 4,
    N: int = 2000,
    repeats: int = 10,
    ess_rmin: Optional[float] = None,
    seed: int = 9200,
) -> pd.DataFrame:
    """Evaluate fixed-parameter Bootstrap PF log-likelihood across estimation methods."""
    y_arr = np.asarray(y_obs, dtype=float)
    ssm_cls = ChMSV2Asset if p == 2 else ChMSV4Asset
    resolved_ess = float(0.5 if p == 2 else 1.0) if ess_rmin is None else float(ess_rmin)

    rows = []
    for idx, (method_name, param_map) in enumerate(points.items()):
        model = ssm_cls(**{k: float(v) for k, v in param_map.items()})
        lls = []
        for r in range(repeats):
            np.random.seed(int(seed + idx * 100 + r))
            alg = particles.SMC(
                fk=ssm.Bootstrap(ssm=model, data=y_arr),
                N=int(N),
                resampling="systematic",
                ESSrmin=resolved_ess,
                collect="off",
            )
            alg.run()
            lls.append(float(alg.logLt))
        arr = np.asarray(lls, dtype=float)
        m = float(np.max(arr))
        lme = float(m + np.log(np.mean(np.exp(arr - m))))
        if repeats > 1:
            jk = np.array([m + np.log(np.mean(np.exp(np.delete(arr, i) - m))) for i in range(repeats)])
            jk_se = float(np.sqrt(((repeats - 1) / repeats) * np.sum((jk - np.mean(jk)) ** 2)))
        else:
            jk_se = 0.0
        rows.append(
            {
                "method": method_name,
                "mean_log_likelihood": float(np.mean(arr)),
                "sd_log_likelihood": float(np.std(arr, ddof=1)) if repeats > 1 else 0.0,
                "logmeanexp": lme,
                "jackknife_se": jk_se,
                "N": int(N),
                "repeats": int(repeats),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def plot_results(
    chains: Sequence[pd.DataFrame],
    folder: Union[str, Path],
    *,
    reference: Optional[Mapping[str, float]] = None,
    burn: float = 0.5,
    title: Optional[str] = None,
) -> None:
    """Save multi-chain PMMH trace, density, and 95% credible interval figures."""
    import matplotlib.pyplot as plt

    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(chains[0].columns)
    npar = len(names)
    ncols = 3 if npar <= 9 else 5
    nrows = int(np.ceil(npar / ncols))
    post_chains = [ch.iloc[int(burn * len(ch)) :][names] for ch in chains]
    pooled = pd.concat(post_chains, axis=0)

    # 1. Trace plots
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.5 * nrows))
    for ax, name in zip(np.asarray(axes).ravel(), names):
        for ch in post_chains:
            ax.plot(ch[name].to_numpy(), lw=0.6, alpha=0.65)
        if reference is not None and name in reference:
            ax.axhline(float(reference[name]), color="black", linestyle="--", lw=1.0)
        ax.set_title(name, fontsize=9.5)
        ax.grid(alpha=0.2)
    for ax in np.asarray(axes).ravel()[npar:]:
        ax.set_visible(False)
    if title:
        fig.suptitle(f"{title}: Post-Burn-In Traces", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "trace_plots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Posterior densities
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.5 * nrows))
    for ax, name in zip(np.asarray(axes).ravel(), names):
        vals = pooled[name].to_numpy()
        ax.hist(vals, bins=30, density=True, color="#008BD2", alpha=0.45, edgecolor="none")
        ax.axvline(float(np.mean(vals)), color="#002752", lw=1.4, label="PMMH mean")
        if reference is not None and name in reference:
            ax.axvline(float(reference[name]), color="black", linestyle="--", lw=1.1, label="Ref")
        ax.set_title(name, fontsize=9.5)
        ax.grid(alpha=0.2)
    for ax in np.asarray(axes).ravel()[npar:]:
        ax.set_visible(False)
    if title:
        fig.suptitle(f"{title}: Posterior Densities", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "posterior_densities.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. 95% credible intervals
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.34 * npar)))
    y_pos = np.arange(npar)
    means = np.array([pooled[n].mean() for n in names])
    q025 = np.array([pooled[n].quantile(0.025) for n in names])
    q975 = np.array([pooled[n].quantile(0.975) for n in names])
    ax.hlines(y_pos, q025, q975, color="#008BD2", lw=2.2, label="95% Credible Interval")
    ax.plot(means, y_pos, "o", color="#002752", ms=5, label="PMMH Posterior Mean")
    if reference is not None:
        refs = np.array([float(reference[n]) for n in names])
        ax.plot(refs, y_pos, "D", color="#D97706", ms=4.5, label="Reference")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    if title:
        ax.set_title(title, fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "credible_intervals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

