"""
Spline-based coefficient sampling for numpyro models.
"""
from __future__ import annotations

from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from patsy import dmatrix


# Names of splines (the `name` given to `make_spline_coeff`, e.g. "c_m1") that
# use the CENTERED parameterization, in which the spline coefficients are
# sampled directly, coefs ~ ZeroSumNormal(sigma_spline) (or HalfNormal(sigma_spline)
# increments for monotonic splines). All others use the non-centered form
# coefs = sigma_spline * raw. Model AND guide read this set when they are traced,
# so set it (e.g. with `centered_splines`) around every call that traces them:
# SVI, init_values_from_svi, hessian_report, MCMC.
CENTERED_SPLINES: set = set()


@contextmanager
def centered_splines(names):
    """`with centered_splines({"c_m1", "c_m2"}): mcmc.run(...)`"""
    global CENTERED_SPLINES
    old = CENTERED_SPLINES
    CENTERED_SPLINES = set(names)
    try:
        yield
    finally:
        CENTERED_SPLINES = old


def to_centered_spline_init(init, names):
    """
    Convert an init dict made for the non-centered parameterization (sites
    `spline_coefs_raw_{name}`, `sigma_spline_{name}`) into one for the centered
    parameterization of the splines in `names`: spline_coefs_{name} = sigma * raw.
    """
    out = dict(init)
    for n in names:
        kraw = f"spline_coefs_raw_{n}"
        if kraw in out:
            out[f"spline_coefs_{n}"] = out.pop(kraw) * out[f"sigma_spline_{n}"]
    return out


def make_spline_basis(F, spline_degree=3, spline_df=7):
    """
    B-spline basis in ln(frequency), shared by every model and guide that
    models a coefficient as a smooth function of frequency
    (`make_spline_coeff`, `make_spline_coeff_guide`).

    `spline_df` equally spaced points between min and max of ln(F) are
    generated and the end points are dropped twice, leaving
    `spline_df - 4` interior knots. With `include_intercept=True` the
    basis then has `spline_df - 4 + spline_degree + 1` columns, i.e.
    `spline_df` for cubic splines. Model and guide must be given the same
    F / spline_degree / spline_df so that both see the same basis.

    Parameters
    ----------
    F : array_like, shape (n_freq,)
        Frequencies (Hz), or 1/period for PSA models.
    spline_degree : int
    spline_df : int

    Returns
    -------
    patsy DesignMatrix, shape (n_freq, n_basis) -- pass it as
    `spline_basis` to `make_spline_coeff` / `make_spline_coeff_guide`.
    """
    ln_F = np.log(F)
    knot_list = np.linspace(np.min(ln_F), np.max(ln_F), spline_df)[1:-1]
    return dmatrix(
        "bs(x, knots=knots, degree=degree, include_intercept=True) - 1",
        {"x": ln_F, "knots": knot_list[1:-1], "degree": spline_degree},
    )


def make_spline_coeff(spline_basis, name, mu_loc=0, mu_scale=2,
                       positive=False, monotonic=None, transform="exp",
                       centered=None):
    """
    Model a function of frequency as a spline with a fixed number of
    knots, as a numpyro prior.

    Parameters
    ----------
    spline_basis : Array, shape (n_freq, n_spline_coefs)
        Precomputed spline basis matrix from `make_spline_basis`. It is
        evaluated on the frequency grid beforehand, not inside this function.
    name : str
        Name of the coefficient; used to construct numpyro sample-site
        names (`mu_{name}`, `sigma_spline_{name}`, etc.) and the final
        `numpyro.deterministic(name, ...)` site.
    mu_loc : float or array_like
        Prior mean for the overall mean of the spline.
    mu_scale : float or array_like
        Prior standard deviation for the overall mean of the spline.
    positive : bool
        Whether to constrain the coefficient to be positive.
    monotonic : {'increasing', 'decreasing', None}
        If set, enforces monotonicity in frequency via a cumulative sum
        of positive increments (n-1 increments, the first coefficient is 0;
        the B-spline basis sums to 1, so a free first increment would be
        confounded with `mu`). If None, no constraint.
    transform : {'exp', 'softplus', 'square'}
        Transformation to use if positive=True.
    centered : bool or None
        Parameterization of the coefficients. False (non-centered):
        coefs = sigma_spline * raw, site `spline_coefs_raw_{name}`. True
        (centered): the coefficients are sampled directly with scale
        sigma_spline, site `spline_coefs_{name}`: ZeroSumNormal(sigma_spline)
        for the non-monotonic case, HalfNormal(sigma_spline) increments for
        the monotonic one. Centered is better when the data determine the
        coefficients well (then raw ~ coef / sigma_spline is strongly
        coupled to sigma_spline). None: centered iff `name` is in
        `CENTERED_SPLINES`.

    Returns
    -------
    Array, shape (n_freq,)
        The spline evaluated at the frequencies implied by `spline_basis`.
    """
    if centered is None:
        centered = name in CENTERED_SPLINES

    mu = numpyro.sample(f"mu_{name}", dist.Normal(mu_loc, mu_scale))

    n_spline_coefs = spline_basis.shape[1]

    sigma_spline = numpyro.sample(f"sigma_spline_{name}", dist.HalfNormal(1))
    if monotonic in ("increasing", "decreasing"):
        if centered:
            increments = numpyro.sample(
                f"spline_coefs_{name}",
                dist.HalfNormal(sigma_spline * jnp.ones(n_spline_coefs - 1)),
            )
        else:
            spline_coefs_raw = numpyro.sample(
                f"spline_coefs_raw_{name}",
                dist.HalfNormal(jnp.ones(n_spline_coefs - 1)),
            )
            increments = sigma_spline * spline_coefs_raw
        cum = jnp.cumsum(jnp.concatenate([jnp.zeros(1), increments]))
        spline_coefs = cum if monotonic == "increasing" else -cum
    else:
        if centered:
            spline_coefs = numpyro.sample(
                f"spline_coefs_{name}",
                dist.ZeroSumNormal(sigma_spline, event_shape=(n_spline_coefs,)),
            )
        else:
            spline_coefs_raw = numpyro.sample(
                f"spline_coefs_raw_{name}",
                dist.ZeroSumNormal(1.0, event_shape=(n_spline_coefs,)),
            )
            spline_coefs = sigma_spline * spline_coefs_raw

    spline_term = mu + jnp.dot(spline_basis, spline_coefs)

    if positive:
        if transform == "exp":
            coeff = jnp.exp(spline_term)
        elif transform == "softplus":
            coeff = jax.nn.softplus(spline_term)
        elif transform == "square":
            coeff = spline_term ** 2
        else:
            raise ValueError(f"Unknown transform: {transform}")
        return numpyro.deterministic(name, coeff)
    else:
        return numpyro.deterministic(name, spline_term)
