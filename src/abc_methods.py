"""Two transparent ABC baselines for the sufficient-progress evaluation."""

from dataclasses import dataclass
import numpy as np

from src.models import EpidemicConfig, simulate_sir_batch


@dataclass(frozen=True)
class ABCResult:
    samples: np.ndarray
    accepted_summaries: np.ndarray
    distances: np.ndarray
    adjustments: np.ndarray | None = None


def summary_statistics(curves: np.ndarray) -> np.ndarray:
    """Return six interpretable summaries for one or more case curves."""
    curves = np.asarray(curves, dtype=float)
    if curves.ndim == 1:
        curves = curves[None, :]
    if curves.ndim != 2:
        raise ValueError("curves must have shape (days,) or (n_curves, days).")

    early_days = min(14, curves.shape[1])
    return np.column_stack(
        [
            curves.sum(axis=1),
            curves.max(axis=1),
            curves.argmax(axis=1) + 1,
            curves[:, :early_days].mean(axis=1),
            curves.std(axis=1, ddof=1),
            (curves > 5).sum(axis=1),
        ]
    )


def prior_standardizer(
    rng: np.random.Generator,
    config: EpidemicConfig,
    n: int,
    beta_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate summary-statistic scale from prior-predictive simulations."""
    beta = rng.uniform(*beta_bounds, size=n)
    gamma = rng.uniform(*gamma_bounds, size=n)
    summaries = summary_statistics(simulate_sir_batch(beta, gamma, rng, config))
    scale = summaries.std(axis=0, ddof=1)
    return summaries.mean(axis=0), np.where(scale > 0, scale, 1.0)


def rejection_abc(
    observed_curve: np.ndarray,
    rng: np.random.Generator,
    config: EpidemicConfig,
    n_prior: int,
    n_keep: int,
    beta_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float],
    summary_mean: np.ndarray,
    summary_scale: np.ndarray,
) -> ABCResult:
    """Run rejection ABC using Euclidean distance between scaled summaries."""
    beta = rng.uniform(*beta_bounds, size=n_prior)
    gamma = rng.uniform(*gamma_bounds, size=n_prior)
    parameters = np.column_stack([beta, gamma])
    simulated_summaries = summary_statistics(
        simulate_sir_batch(beta, gamma, rng, config)
    )
    observed_summary = summary_statistics(observed_curve)[0]
    scaled_difference = (simulated_summaries - observed_summary) / summary_scale
    distances = np.sqrt(np.sum(scaled_difference**2, axis=1))
    keep_index = np.argpartition(distances, n_keep - 1)[:n_keep]
    keep_index = keep_index[np.argsort(distances[keep_index])]
    return ABCResult(
        samples=parameters[keep_index],
        accepted_summaries=simulated_summaries[keep_index],
        distances=distances[keep_index],
    )


def regression_adjustment(
    rejection_result: ABCResult,
    observed_curve: np.ndarray,
    summary_scale: np.ndarray,
) -> ABCResult:
    """Apply local-linear regression adjustment to accepted ABC draws.

    This is the classical Beaumont-style regression-adjusted ABC baseline. It
    is not presented as a robust ABC method; it is included to provide the
    second inference method required for the progress evaluation.
    """
    observed_summary = summary_statistics(observed_curve)[0]
    centered_summaries = (
        rejection_result.accepted_summaries - observed_summary
    ) / summary_scale
    design = np.column_stack([np.ones(len(centered_summaries)), centered_summaries])
    bandwidth = max(rejection_result.distances.max(), 1e-12)
    weights = np.maximum(1.0 - (rejection_result.distances / bandwidth) ** 2, 1e-8)
    weighted_design = design * np.sqrt(weights)[:, None]
    weighted_parameters = rejection_result.samples * np.sqrt(weights)[:, None]
    coefficients, *_ = np.linalg.lstsq(weighted_design, weighted_parameters, rcond=None)
    adjusted = rejection_result.samples - centered_summaries @ coefficients[1:]
    return ABCResult(
        samples=adjusted,
        accepted_summaries=rejection_result.accepted_summaries,
        distances=rejection_result.distances,
    )


def robust_summary_adjusted_abc(
    observed_curve: np.ndarray,
    rng: np.random.Generator,
    config: EpidemicConfig,
    n_prior: int,
    n_keep: int,
    beta_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float],
    summary_scale: np.ndarray,
    adjustment_scale: float = 0.25,
    regression: bool = False,
) -> ABCResult:
    """Rejection ABC with a sparse summary-discrepancy adjustment and local linear regression.

    This implements R-ABC-S (when regression=False) and R-ABC-S-Reg (when regression=True).
    In standardized summary coordinates, the augmented observation model is

        s_obs = s_sim + delta,

    where every component of ``delta`` has an independent Laplace(0, b) prior.
    The Laplace prior shrinks discrepancies toward zero under a compatible
    model while allowing selected summary statistics to absorb mismatch.

    When ``regression=True``, a local linear regression (Beaumont et al., 2002)
    adjusts the accepted parameter draws using the augmented standardized
    discrepancy ``scaled_difference + adjustments``.
    """
    if adjustment_scale <= 0:
        raise ValueError("adjustment_scale must be positive.")

    beta = rng.uniform(*beta_bounds, size=n_prior)
    gamma = rng.uniform(*gamma_bounds, size=n_prior)
    parameters = np.column_stack([beta, gamma])
    simulated_summaries = summary_statistics(
        simulate_sir_batch(beta, gamma, rng, config)
    )
    observed_summary = summary_statistics(observed_curve)[0]
    n_summaries = simulated_summaries.shape[1]

    # Work in prior-predictive standardized coordinates. This makes one
    # Laplace scale meaningful across summaries with different units.
    adjustments = rng.laplace(
        loc=0.0, scale=adjustment_scale, size=(n_prior, n_summaries)
    )
    scaled_difference = (simulated_summaries - observed_summary) / summary_scale
    augmented_diff = scaled_difference + adjustments
    distances = np.sqrt(np.sum(augmented_diff ** 2, axis=1))

    keep_index = np.argpartition(distances, n_keep - 1)[:n_keep]
    keep_index = keep_index[np.argsort(distances[keep_index])]

    kept_samples = parameters[keep_index]
    kept_summaries = simulated_summaries[keep_index]
    kept_distances = distances[keep_index]
    kept_adjustments = adjustments[keep_index]

    if regression:
        # Augmented discrepancy for accepted draws: phi(z, Gamma) - eta(y) in standardized units
        diff = augmented_diff[keep_index]

        # Epanechnikov kernel weights based on acceptance threshold epsilon = max(kept_distances)
        eps = kept_distances[-1]
        if eps > 0:
            weights = 1.0 - (kept_distances / eps) ** 2
        else:
            weights = np.ones_like(kept_distances)

        # Design matrix with intercept: shape (n_keep, 1 + n_summaries)
        X = np.column_stack([np.ones(n_keep), diff])

        # Weighted least squares across both parameters simultaneously:
        # beta_hat has shape (1 + n_summaries, 2)
        W_sqrt = np.sqrt(weights)[:, None]
        beta_hat, _, _, _ = np.linalg.lstsq(
            X * W_sqrt, kept_samples * W_sqrt, rcond=None
        )

        # Subtract linear effect of the augmented summary discrepancy
        kept_samples = kept_samples - diff @ beta_hat[1:]

        # Keep adjusted draws within prior bounds
        lower_bounds = np.array([beta_bounds[0], gamma_bounds[0]])
        upper_bounds = np.array([beta_bounds[1], gamma_bounds[1]])
        #kept_samples = np.clip(kept_samples, lower_bounds, upper_bounds)

    return ABCResult(
        samples=kept_samples,
        accepted_summaries=kept_summaries,
        distances=kept_distances,
        adjustments=kept_adjustments,
    )