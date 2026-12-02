"""Transparent ABC functions for Binomial model misspecification."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BinomialABCResult:
    """Accepted parameter draws and, for robust ABC, discrepancy draws."""

    samples: np.ndarray
    accepted_summaries: np.ndarray
    distances: np.ndarray
    adjustments: np.ndarray | None = None


def simulate_binomial_groups(probabilities, rng, n_groups, n_trials):
    """Simulate one Binomial count per group for each supplied probability."""
    probabilities = np.atleast_1d(np.asarray(probabilities, dtype=float))
    return rng.binomial(n_trials, probabilities[:, None], size=(len(probabilities), n_groups))


def simulate_beta_binomial_groups(probability, concentration, rng, n_groups, n_trials):
    """Simulate Beta-Binomial counts with mean ``probability``.

    Lower concentration produces more group-to-group variation.  At large
    concentration the distribution approaches Binomial sampling.
    """
    if not 0 < probability < 1:
        raise ValueError("probability must lie in (0, 1).")
    if concentration <= 0:
        raise ValueError("concentration must be positive.")
    latent_p = rng.beta(
        probability * concentration,
        (1.0 - probability) * concentration,
        size=n_groups,
    )
    return rng.binomial(n_trials, latent_p)


def group_summaries(counts, n_trials):
    """Return mean proportion and between-group count variance."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim == 1:
        counts = counts[None, :]
    if counts.ndim != 2:
        raise ValueError("counts must have one or two dimensions.")
    return np.column_stack([counts.mean(axis=1) / n_trials, counts.var(axis=1, ddof=1)])


def prior_standardizer(rng, n_draws, n_groups, n_trials, prior_bounds):
    """Estimate scales for summaries from Binomial prior-predictive draws."""
    p = rng.uniform(*prior_bounds, size=n_draws)
    summaries = group_summaries(
        simulate_binomial_groups(p, rng, n_groups, n_trials), n_trials
    )
    scale = summaries.std(axis=0, ddof=1)
    return summaries.mean(axis=0), np.where(scale > 0, scale, 1.0)


def rejection_abc(
    observed_counts, rng, n_groups, n_trials, n_prior, n_keep, prior_bounds, summary_scale
):
    """Standard rejection ABC under the assumed Binomial simulator."""
    p = rng.uniform(*prior_bounds, size=n_prior)
    simulated_summaries = group_summaries(
        simulate_binomial_groups(p, rng, n_groups, n_trials), n_trials
    )
    observed_summary = group_summaries(observed_counts, n_trials)[0]
    distances = np.linalg.norm(
        (simulated_summaries - observed_summary) / summary_scale, axis=1
    )
    kept = np.argpartition(distances, n_keep - 1)[:n_keep]
    kept = kept[np.argsort(distances[kept])]
    return BinomialABCResult(p[kept], simulated_summaries[kept], distances[kept])


def robust_summary_adjusted_abc(
    observed_counts,
    rng,
    n_groups,
    n_trials,
    n_prior,
    n_keep,
    prior_bounds,
    summary_scale,
    adjustment_scale=0.35,
    adjustment_scales=None,
    regression=False,
):
    """Robust ABC using Laplace discrepancies + optional local linear regression (R-ABC-S-Reg)."""
    if adjustment_scale <= 0:
        raise ValueError("adjustment_scale must be positive.")

    p = rng.uniform(*prior_bounds, size=n_prior)
    simulated_summaries = group_summaries(
        simulate_binomial_groups(p, rng, n_groups, n_trials), n_trials
    )
    observed_summary = group_summaries(observed_counts, n_trials)[0]

    if adjustment_scales is None:
        adjustment_scales = np.repeat(
            adjustment_scale, simulated_summaries.shape[1]
        )
    adjustment_scales = np.asarray(adjustment_scales, dtype=float)
    if adjustment_scales.shape != (simulated_summaries.shape[1],):
        raise ValueError("adjustment_scales must have one entry per summary.")
    if np.any(adjustment_scales < 0):
        raise ValueError("adjustment_scales cannot be negative.")

    adjustments = rng.laplace(
        0.0, adjustment_scales, size=simulated_summaries.shape
    )

    # Augmented standardized summaries: phi(z, Gamma) on standardized scale
    augmented_std_summaries = (
        simulated_summaries / summary_scale + adjustments
    )
    observed_std_summary = observed_summary / summary_scale

    distances = np.linalg.norm(
        augmented_std_summaries - observed_std_summary,
        axis=1,
    )

    kept = np.argpartition(distances, n_keep - 1)[:n_keep]
    kept = kept[np.argsort(distances[kept])]

    p_kept = p[kept]
    s_kept = simulated_summaries[kept]
    d_kept = distances[kept]
    adj_kept = adjustments[kept]

    if regression:
        # Differences between augmented accepted summaries and observed summary
        diff = augmented_std_summaries[kept] - observed_std_summary

        # Epanechnikov kernel weights based on acceptance threshold epsilon = max(d_kept)
        eps = d_kept[-1]
        if eps > 0:
            weights = 1.0 - (d_kept / eps) ** 2
        else:
            weights = np.ones_like(d_kept)

        # Design matrix with intercept: [1, (phi(z, Gamma) - eta(y))]
        X = np.column_stack([np.ones(n_keep), diff])

        # Weighted least squares: solve (X^T W X) beta = X^T W p_kept
        W_sqrt = np.sqrt(weights)[:, None]
        beta, _, _, _ = np.linalg.lstsq(X * W_sqrt, p_kept * W_sqrt, rcond=None)

        # Adjust p_kept by subtracting the linear slope effect of the discrepancy
        p_kept = p_kept - diff @ beta[1:]

        # Keep adjusted draws within prior bounds (optional clipping or reflection)
        p_kept = np.clip(p_kept, prior_bounds[0], prior_bounds[1])

    return BinomialABCResult(p_kept, s_kept, d_kept, adj_kept)
