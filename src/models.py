"""Stochastic epidemic simulators used to create synthetic SBI data."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EpidemicConfig:
    """Fixed quantities shared by all simulated outbreaks."""

    population: int = 10_000
    initial_infected: int = 25
    initial_exposed: int = 0
    days: int = 80
    reporting_probability: float = 0.40


def simulate_sir(
    beta: float,
    gamma: float,
    rng: np.random.Generator,
    config: EpidemicConfig,
    reporting: str = "binomial",
    reporting_precision: float = 20.0,
) -> dict[str, np.ndarray]:
    """Simulate a discrete-time stochastic SIR epidemic.

    The inference model assumes ``reporting='binomial'``.  The
    ``beta_binomial`` option creates observation-model misspecification by
    allowing the reporting probability to vary from day to day.
    """
    s = config.population - config.initial_infected
    i = config.initial_infected
    r = 0
    susceptible = np.empty(config.days + 1, dtype=int)
    infected = np.empty(config.days + 1, dtype=int)
    recovered = np.empty(config.days + 1, dtype=int)
    new_infections = np.empty(config.days, dtype=int)
    reported = np.empty(config.days, dtype=int)
    susceptible[0], infected[0], recovered[0] = s, i, r

    for day in range(config.days):
        infection_probability = 1.0 - np.exp(-beta * i / config.population)
        recovery_probability = 1.0 - np.exp(-gamma)
        c = rng.binomial(s, infection_probability)
        d = rng.binomial(i, recovery_probability)

        if reporting == "binomial":
            y = rng.binomial(c, config.reporting_probability)
        elif reporting == "beta_binomial":
            a = config.reporting_probability * reporting_precision
            b = (1.0 - config.reporting_probability) * reporting_precision
            daily_reporting_probability = rng.beta(a, b)
            y = rng.binomial(c, daily_reporting_probability)
        else:
            raise ValueError("reporting must be 'binomial' or 'beta_binomial'.")

        s, i, r = s - c, i + c - d, r + d
        susceptible[day + 1], infected[day + 1], recovered[day + 1] = s, i, r
        new_infections[day], reported[day] = c, y

    return {
        "S": susceptible,
        "I": infected,
        "R": recovered,
        "new_infections": new_infections,
        "reported": reported,
    }


def simulate_seir(
    beta: float,
    gamma: float,
    sigma: float,
    rng: np.random.Generator,
    config: EpidemicConfig,
) -> dict[str, np.ndarray]:
    """Simulate an SEIR outbreak used for structural misspecification.

    The ABC inference simulator remains SIR, so it does not include the
    exposed compartment or incubation-rate parameter ``sigma``.
    """
    s = config.population - config.initial_infected - config.initial_exposed
    e = config.initial_exposed
    i = config.initial_infected
    r = 0
    susceptible = np.empty(config.days + 1, dtype=int)
    exposed = np.empty(config.days + 1, dtype=int)
    infected = np.empty(config.days + 1, dtype=int)
    recovered = np.empty(config.days + 1, dtype=int)
    new_exposures = np.empty(config.days, dtype=int)
    new_infectious = np.empty(config.days, dtype=int)
    reported = np.empty(config.days, dtype=int)
    susceptible[0], exposed[0], infected[0], recovered[0] = s, e, i, r

    for day in range(config.days):
        infection_probability = 1.0 - np.exp(-beta * i / config.population)
        progression_probability = 1.0 - np.exp(-sigma)
        recovery_probability = 1.0 - np.exp(-gamma)
        c = rng.binomial(s, infection_probability)
        q = rng.binomial(e, progression_probability)
        d = rng.binomial(i, recovery_probability)
        y = rng.binomial(q, config.reporting_probability)

        s, e, i, r = s - c, e + c - q, i + q - d, r + d
        susceptible[day + 1] = s
        exposed[day + 1] = e
        infected[day + 1] = i
        recovered[day + 1] = r
        new_exposures[day], new_infectious[day], reported[day] = c, q, y

    return {
        "S": susceptible,
        "E": exposed,
        "I": infected,
        "R": recovered,
        "new_exposures": new_exposures,
        "new_infectious": new_infectious,
        "reported": reported,
    }


def simulate_sir_batch(
    beta: np.ndarray,
    gamma: np.ndarray,
    rng: np.random.Generator,
    config: EpidemicConfig,
) -> np.ndarray:
    """Vectorized SIR simulations for the ABC prior sample.

    This is the assumed inference simulator: fixed binomial observation noise.
    It returns an ``(n_simulations, days)`` matrix of reported case curves.
    """
    beta = np.asarray(beta, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if beta.shape != gamma.shape:
        raise ValueError("beta and gamma must have the same shape.")

    n = beta.size
    s = np.full(n, config.population - config.initial_infected, dtype=np.int64)
    i = np.full(n, config.initial_infected, dtype=np.int64)
    reported = np.empty((n, config.days), dtype=np.int64)
    recovery_probability = 1.0 - np.exp(-gamma)

    for day in range(config.days):
        infection_probability = 1.0 - np.exp(-beta * i / config.population)
        c = rng.binomial(s, infection_probability)
        d = rng.binomial(i, recovery_probability)
        reported[:, day] = rng.binomial(c, config.reporting_probability)
        s -= c
        i += c - d
    return reported
