"""Original uniform prior supports, represented as (location, scale)."""
DEFAULT_PRIORS = {
    "kappa1": (0.00001, 2.0),
    "kappa2": (0.00001, 1.0),
    "beta_lt": (0.00001, 5.0),
    "beta_at": (0.00001, 5.0),
    "f_max": (5.0, 23.0),
    "theta": (0.025, 0.2),
    "alpha": (0.1, 4.0),
}


def make_prior(supports=None):
    import pyabc

    supports = DEFAULT_PRIORS if supports is None else supports
    if set(supports) != set(DEFAULT_PRIORS):
        raise ValueError("Prior specification must include all seven model parameters.")
    if any(len(v) != 2 or v[0] < 0 or v[1] <= 0 for v in supports.values()):
        raise ValueError("Uniform priors need nonnegative location and positive scale.")
    return pyabc.Distribution(
        **{name: pyabc.RV("uniform", *bounds) for name, bounds in supports.items()}
    )
