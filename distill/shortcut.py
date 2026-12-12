"""Fenske-Underwood-Gilliland (FUG) shortcut design for multicomponent columns.

Given a feed, a light key (LK) and heavy key (HK) and their recoveries, the
shortcut method estimates:

* **Fenske**: minimum stages at total reflux, and how non-key components split
* **Underwood**: minimum reflux ratio
* **Gilliland** (Molokanov's fit): actual stages at a chosen reflux ratio
* **Kirkbride**: where to put the feed

Relative volatilities are evaluated from the :class:`Mixture` VLE model at
the distillate dew point and bottoms bubble point and averaged
geometrically, then the calculation is repeated with the updated product
compositions until they stop changing.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass
class ShortcutResult:
    Nmin: float
    Rmin: float
    R: float
    N: float                 # theoretical stages incl. reboiler
    feed_stage: float        # from the top (Kirkbride)
    D: float
    B: float
    d: np.ndarray            # component flows in distillate
    b: np.ndarray            # component flows in bottoms
    alpha: np.ndarray        # average relative volatility (to HK)
    theta: float

    @property
    def xD(self):
        return self.d / self.D

    @property
    def xB(self):
        return self.b / self.B


def fenske_nmin(alpha_lk, d_lk, b_lk, d_hk, b_hk):
    return np.log((d_lk / b_lk) * (b_hk / d_hk)) / np.log(alpha_lk)


def underwood(alpha, z, q, d, lk, hk):
    """Solve sum alpha_i z_i / (alpha_i - theta) = 1 - q for theta between the keys,
    then Rmin from V_min = sum alpha_i d_i / (alpha_i - theta)."""
    f = lambda th: np.sum(alpha * z / (alpha - th)) - (1.0 - q)
    eps = 1e-9 * (alpha[lk] - alpha[hk])
    theta = brentq(f, alpha[hk] + eps, alpha[lk] - eps, xtol=1e-14)
    Vmin_over = np.sum(alpha * d / (alpha - theta))   # V_min in the rectifying section
    D = d.sum()
    return Vmin_over / D - 1.0, theta


def gilliland_molokanov(R, Rmin, Nmin):
    X = (R - Rmin) / (R + 1.0)
    Y = 1.0 - np.exp((1.0 + 54.4 * X) / (11.0 + 117.2 * X) * (X - 1.0) / np.sqrt(X))
    return (Y + Nmin) / (1.0 - Y)


def kirkbride(N, z, lk, hk, xD, xB, D, B):
    ratio = ((z[hk] / z[lk]) * (xB[lk] / xD[hk]) ** 2 * (B / D)) ** 0.206
    NR = N * ratio / (1.0 + ratio)        # rectifying stages above the feed
    return NR + 1.0


def shortcut(mix, F, z, lk, hk, rec_lk, rec_hk, q=1.0, R=None, R_factor=1.3, iters=5):
    """FUG design.

    mix:     Mixture (sets pressure and VLE)
    z:       feed mole fractions
    lk, hk:  indices of the light and heavy key
    rec_lk:  fraction of LK recovered in the distillate
    rec_hk:  fraction of HK recovered in the bottoms
    """
    z = np.asarray(z, dtype=float)
    z = z / z.sum()
    f = F * z
    # Initial relative volatilities at the feed bubble point.
    Tf = mix.bubble_T(z)
    alpha = mix.relative_volatility(z, Tf, hk)
    for _ in range(iters):
        d_lk, b_lk = rec_lk * f[lk], (1 - rec_lk) * f[lk]
        b_hk, d_hk = rec_hk * f[hk], (1 - rec_hk) * f[hk]
        Nmin = fenske_nmin(alpha[lk], d_lk, b_lk, d_hk, b_hk)
        # Non-key distribution from Fenske: d_i/b_i = (d_hk/b_hk) * alpha_i^Nmin
        ratio = (d_hk / b_hk) * alpha ** Nmin
        d = f * ratio / (1.0 + ratio)
        d[lk], d[hk] = d_lk, d_hk
        b = f - d
        xD, xB = d / d.sum(), b / b.sum()
        # Re-evaluate volatilities at the column ends and average them.
        a_top = mix.relative_volatility(xD, mix.dew_T(xD), hk)
        a_bot = mix.relative_volatility(xB, mix.bubble_T(xB), hk)
        alpha_new = np.sqrt(a_top * a_bot)
        if np.max(np.abs(alpha_new - alpha)) < 1e-8:
            alpha = alpha_new
            break
        alpha = alpha_new
    Rmin, theta = underwood(alpha, z, q, d, lk, hk)
    if R is None:
        R = R_factor * Rmin
    N = gilliland_molokanov(R, Rmin, Nmin)
    D, B = d.sum(), b.sum()
    nf = kirkbride(N, z, lk, hk, d / D, b / B, D, B)
    return ShortcutResult(Nmin, Rmin, R, N, nf, D, B, d, b, alpha, theta)
