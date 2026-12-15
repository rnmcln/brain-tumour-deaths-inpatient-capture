"""Small log-linear count models, written out so that the estimator is explicit."""

import numpy as np
from scipy import stats


def poisson_offset_trend(y, offset, x, max_iter=100, tol=1e-12):
    """Quasi-Poisson regression log E[y] = log(offset) + b0 + b1 * x.

    Fitted by iteratively reweighted least squares. The dispersion is the Pearson
    chi-square divided by the residual degrees of freedom and is floored at 1, so
    the standard errors are never smaller than under the Poisson model.
    Returns the slope, its standard error and the dispersion.
    """
    y = np.asarray(y, float)
    off = np.log(np.asarray(offset, float))
    X = np.column_stack([np.ones_like(y), np.asarray(x, float)])
    beta = np.array([np.log(y.sum() / np.exp(off).sum()), 0.0])
    for _ in range(max_iter):
        eta = X @ beta + off
        mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        W = mu
        XtW = X.T * W
        new = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    mu = np.exp(X @ beta + off)
    df = len(y) - X.shape[1]
    phi = max(1.0, float(np.sum((y - mu) ** 2 / mu) / df))
    cov = np.linalg.inv((X.T * mu) @ X) * phi
    return {"beta": beta, "se": np.sqrt(np.diag(cov)), "cov": cov, "dispersion": phi, "df": df}


def annual_percent_change(fit, level=0.95):
    """Annual percentage change in the rate ratio with a t-based interval."""
    b, se, df = fit["beta"][1], fit["se"][1], fit["df"]
    q = stats.t.ppf(0.5 + level / 2, df)
    return tuple(100 * (np.exp(v) - 1) for v in (b, b - q * se, b + q * se))


def predict_ratio(fit, x):
    """Fitted ratio y/offset at covariate value x."""
    return float(np.exp(fit["beta"][0] + fit["beta"][1] * x))


def ratio_of_ratios_ci(y1, n1, y0, n0, level=0.95):
    """Ratio of two Poisson rates with a log-normal interval."""
    rr = (y1 / n1) / (y0 / n0)
    se = np.sqrt(1 / y1 + 1 / y0)
    z = stats.norm.ppf(0.5 + level / 2)
    return rr, rr * np.exp(-z * se), rr * np.exp(z * se)
