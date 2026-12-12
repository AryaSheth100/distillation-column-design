"""Vapor-liquid equilibrium and enthalpy models for distillation.

K-values use modified Raoult's law,  K_i = gamma_i(x, T) * Psat_i(T) / P,
with Antoine vapor pressures and a choice of activity-coefficient model
(ideal, Van Laar or NRTL). Enthalpies use a constant liquid heat capacity
and a Watson-corrected heat of vaporization, which is accurate enough for
column energy balances on the systems included here.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

MMHG = 133.322368  # Pa
T_REF = 298.15     # K, enthalpy reference (liquid)


@dataclass(frozen=True)
class Compound:
    name: str
    antoine: tuple      # (A, B, C) for log10(P/mmHg) = A - B / (T/C + C)
    Tc: float           # K
    Tb: float           # normal boiling point, K
    dHvap: float        # heat of vaporization at Tb, J/mol
    cpL: float          # liquid heat capacity, J/mol/K

    def psat(self, T):
        """Vapor pressure in Pa at temperature T in K."""
        A, B, C = self.antoine
        return 10.0 ** (A - B / (T - 273.15 + C)) * MMHG

    def hvap(self, T):
        """Heat of vaporization at T (Watson correlation), J/mol."""
        tr = np.clip((self.Tc - T) / (self.Tc - self.Tb), 0.0, None)
        return self.dHvap * tr ** 0.38


def _c(name, A, B, C, Tc, Tb_C, dH_kJ, cpL):
    return Compound(name, (A, B, C), Tc, Tb_C + 273.15, dH_kJ * 1e3, cpL)


# Antoine constants (mmHg, deg C) and properties from standard tables
# (Perry's Handbook, Smith-Van Ness-Abbott, NIST WebBook).
COMPOUNDS = {c.name: c for c in [
    _c("acetone",      7.02447, 1161.000, 224.000, 508.2,  56.1, 29.10, 125.5),
    _c("methanol",     8.08097, 1582.271, 239.726, 512.6,  64.7, 35.21,  81.1),
    _c("n-hexane",     6.87601, 1171.170, 224.410, 507.6,  68.7, 28.85, 195.6),
    _c("ethanol",      8.20417, 1642.890, 230.300, 513.9,  78.3, 38.56, 112.3),
    _c("benzene",      6.90565, 1211.033, 220.790, 562.2,  80.1, 30.72, 136.0),
    _c("n-heptane",    6.89677, 1264.900, 216.544, 540.2,  98.4, 31.77, 224.7),
    _c("water",        8.07131, 1730.630, 233.426, 647.1, 100.0, 40.66,  75.3),
    _c("toluene",      6.95464, 1344.800, 219.482, 591.8, 110.6, 33.18, 157.3),
    _c("ethylbenzene", 6.95719, 1424.255, 213.206, 617.2, 136.2, 35.57, 183.2),
    _c("o-xylene",     6.99891, 1474.679, 213.686, 630.3, 144.4, 36.24, 187.7),
]}


# ------------------------------------------------------------------ activity
class Ideal:
    """Ideal liquid solution: gamma = 1."""

    def gamma(self, x, T):
        return np.ones_like(np.asarray(x, dtype=float))


class VanLaar:
    """Two-parameter Van Laar model for a binary (A12, A21 are ln gamma at infinite dilution)."""

    def __init__(self, A12, A21):
        self.A12, self.A21 = A12, A21

    def gamma(self, x, T):
        x1, x2 = x[0], x[1]
        A12, A21 = self.A12, self.A21
        den = A12 * x1 + A21 * x2
        if den <= 0:
            return np.ones(2)
        ln1 = A12 * (A21 * x2 / den) ** 2
        ln2 = A21 * (A12 * x1 / den) ** 2
        return np.exp([ln1, ln2])


class NRTL:
    """Multicomponent NRTL with tau_ij = a_ij + b_ij / T and constant alpha_ij."""

    def __init__(self, a, b, alpha):
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.alpha = np.asarray(alpha, dtype=float)

    def gamma(self, x, T):
        x = np.asarray(x, dtype=float)
        tau = self.a + self.b / T
        G = np.exp(-self.alpha * tau)
        xG = x @ G                       # sum_k x_k G_ki  (column sums)
        xtG = x @ (tau * G)              # sum_j x_j tau_ji G_ji
        term1 = xtG / xG
        term2 = (G * (tau - xtG / xG)) @ (x / xG)  # sum_j x_j G_ij / xG_j * (tau_ij - ...)
        return np.exp(term1 + term2)


# Binary Van Laar parameters (Perry's Handbook) that reproduce the
# ethanol-water azeotrope near x = 0.89 and 78.2 C at 1 atm.
VAN_LAAR = {
    ("ethanol", "water"): (1.6798, 0.9227),
    ("methanol", "water"): (0.8041, 0.5619),
}


# ------------------------------------------------------------------- mixture
class Mixture:
    """A set of compounds at fixed column pressure P [Pa] with an activity model."""

    def __init__(self, names, P=101325.0, activity=None):
        self.names = list(names)
        self.comps = [COMPOUNDS[n] for n in self.names]
        self.n = len(self.names)
        self.P = P
        if activity is None:
            key = tuple(self.names)
            activity = VanLaar(*VAN_LAAR[key]) if key in VAN_LAAR else Ideal()
        self.activity = activity
        self.cpL = np.array([c.cpL for c in self.comps])

    def psat(self, T):
        return np.array([c.psat(T) for c in self.comps])

    def K(self, x, T):
        return self.activity.gamma(x, T) * self.psat(T) / self.P

    def bubble_T(self, x, lo=150.0, hi=700.0):
        x = np.asarray(x, dtype=float)
        x = x / x.sum()
        return brentq(lambda T: np.sum(self.K(x, T) * x) - 1.0, lo, hi, xtol=1e-10)

    def dew_T(self, y, lo=150.0, hi=700.0, iters=50):
        """Dew temperature; the liquid composition is iterated because gamma depends on it."""
        y = np.asarray(y, dtype=float)
        y = y / y.sum()
        x = y.copy()
        T = None
        for _ in range(iters):
            T_new = brentq(lambda T: np.sum(y / self.K(x, T)) - 1.0, lo, hi, xtol=1e-10)
            x_new = y / self.K(x, T_new)
            x_new /= x_new.sum()
            if T is not None and abs(T_new - T) < 1e-8 and np.max(np.abs(x_new - x)) < 1e-10:
                return T_new
            T, x = T_new, x_new
        return T

    def y_eq(self, x):
        """Equilibrium vapor composition and temperature for a liquid x."""
        x = np.asarray(x, dtype=float)
        T = self.bubble_T(x)
        y = self.K(x, T) * x
        return y / y.sum(), T

    # Enthalpies, J/mol, relative to liquid at 25 C.
    def hL(self, x, T):
        return float(np.dot(x, self.cpL) * (T - T_REF))

    def HV(self, y, T):
        hv = np.array([c.hvap(T) for c in self.comps])
        return float(np.dot(y, self.cpL * (T - T_REF) + hv))

    def relative_volatility(self, x, T, ref):
        """alpha_i = K_i / K_ref at the given state."""
        K = self.K(x, T)
        return K / K[ref]
