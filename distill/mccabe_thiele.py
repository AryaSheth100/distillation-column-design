"""McCabe-Thiele graphical method for binary distillation, done numerically.

Assumes constant molar overflow (CMO): liquid and vapor flows are constant
within each section, so the operating lines are straight. The equilibrium
curve can come from a constant relative volatility or from a full
:class:`~distill.thermo.Mixture` (Antoine + activity coefficients), which
handles non-ideal systems such as ethanol-water with its azeotrope and the
tangent pinch it causes.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


class EquilibriumCurve:
    """y*(x) for the light component, with a numerical inverse x*(y)."""

    def __init__(self, func, n=801):
        self._f = func
        xs = np.linspace(0.0, 1.0, n)
        ys = np.array([func(x) for x in xs])
        self.xs, self.ys = xs, ys
        self._interp = PchipInterpolator(xs, ys)

    @classmethod
    def from_alpha(cls, alpha):
        return cls(lambda x: alpha * x / (1.0 + (alpha - 1.0) * x))

    @classmethod
    def from_mixture(cls, mix):
        """Binary Mixture; component 0 is the light key."""
        def f(x):
            if x <= 0.0:
                return 0.0
            if x >= 1.0:
                return 1.0
            return mix.y_eq([x, 1.0 - x])[0][0]
        return cls(f)

    def y(self, x):
        return float(self._interp(np.clip(x, 0.0, 1.0)))

    def x(self, y, lo=0.0, hi=1.0):
        """Liquid in equilibrium with vapor y. Searches [lo, hi] (the branch below an azeotrope)."""
        return brentq(lambda x: self.y(x) - y, lo, hi, xtol=1e-12)

    def azeotrope(self):
        """Mole fraction where y* = x inside (0, 1), or None."""
        d = self.ys - self.xs
        idx = np.where(np.sign(d[1:-2]) != np.sign(d[2:-1]))[0]
        if idx.size == 0:
            return None
        i = idx[0] + 1
        return brentq(lambda x: self.y(x) - x, self.xs[i], self.xs[i + 1])


@dataclass
class McCabeThieleResult:
    stages: float                 # theoretical stages including the partial reboiler
    feed_stage: int               # optimal feed stage, counted from the top
    R: float
    Rmin: float
    Nmin: float                   # at total reflux
    steps: list = field(repr=False, default_factory=list)  # (x, y) corner points
    x_int: float = 0.0            # intersection of the operating lines
    y_int: float = 0.0


class McCabeThiele:
    """Binary column design by stepping off stages between the operating lines.

    xF, xD, xB: light-component mole fractions in feed, distillate, bottoms.
    q: feed quality (1 = saturated liquid, 0 = saturated vapor).
    R: reflux ratio L/D; or pass R_factor to use R = R_factor * Rmin.
    """

    def __init__(self, eq, xF, xD, xB, q=1.0, R=None, R_factor=None):
        if not (0 < xB < xF < xD < 1):
            raise ValueError("need 0 < xB < xF < xD < 1")
        self.eq, self.xF, self.xD, self.xB, self.q = eq, xF, xD, xB, q
        self.Rmin = self.minimum_reflux()
        if R is None:
            R = (R_factor or 1.3) * self.Rmin
        if R <= self.Rmin:
            raise ValueError(f"R = {R:.4f} is at or below Rmin = {self.Rmin:.4f}")
        self.R = R

    # ------------------------------------------------------------ geometry
    def q_line(self, x):
        q, xF = self.q, self.xF
        return q / (q - 1.0) * x - xF / (q - 1.0)

    def _q_eq_intersection(self):
        """Where the q-line meets the equilibrium curve."""
        if abs(self.q - 1.0) < 1e-12:
            return self.xF, self.eq.y(self.xF)
        if abs(self.q) < 1e-12:
            return self.eq.x(self.xF, 0.0, self.xF), self.xF
        x = brentq(lambda x: self.eq.y(x) - self.q_line(x), 1e-9, 1 - 1e-9)
        return x, self.eq.y(x)

    def minimum_reflux(self):
        """Rmin from the pinch: the steepest line from (xD, xD) that still touches
        the equilibrium curve between the q-line intersection and xD.

        For ideal systems the pinch is at the feed; for non-ideal systems
        (e.g. ethanol-water) it can be a *tangent pinch* higher up the column,
        which the scan over the whole curve catches.
        """
        xq, yq = self._q_eq_intersection()
        xs = np.linspace(xq, self.xD, 2000, endpoint=False)
        ys = np.array([self.eq.y(x) for x in xs])
        slope = np.max((self.xD - ys) / (self.xD - xs))   # L/V at minimum reflux
        return slope / (1.0 - slope)

    def total_reflux_stages(self):
        """Minimum number of stages: step between the curve and the y = x diagonal."""
        n, x = 0, self.xD
        while x > self.xB and n < 500:
            x_new = self.eq.x(x)
            n += 1
            if x_new <= self.xB:
                return n - 1 + (x - self.xB) / (x - x_new)
            x = x_new
        return float(n)

    def operating_lines(self):
        R, xD, xB = self.R, self.xD, self.xB
        rect = lambda x: R / (R + 1.0) * x + xD / (R + 1.0)
        if abs(self.q - 1.0) < 1e-12:
            x_int = self.xF
        else:
            x_int = (xD / (R + 1.0) + self.xF / (self.q - 1.0)) / (
                self.q / (self.q - 1.0) - R / (R + 1.0))
        y_int = rect(x_int)
        s = (y_int - xB) / (x_int - xB)
        strip = lambda x: xB + s * (x - xB)
        return rect, strip, x_int, y_int

    # --------------------------------------------------------------- solve
    def solve(self, max_stages=500):
        rect, strip, x_int, y_int = self.operating_lines()
        steps = [(self.xD, self.xD)]
        x, y = self.xD, self.xD
        n, feed_stage = 0, None
        stages = None
        while n < max_stages:
            x_new = self.eq.x(y)                 # horizontal step to the curve
            n += 1
            steps.append((x_new, y))
            if x_new <= self.xB:
                stages = n - 1 + (x - self.xB) / (x - x_new)   # fractional last stage
                break
            if feed_stage is None and x_new < x_int:
                feed_stage = n                  # switch lines once we pass the intersection
            line = rect if feed_stage is None else strip
            y = line(x_new)                      # vertical step to the operating line
            steps.append((x_new, y))
            x = x_new
        if stages is None:
            raise RuntimeError("stage stepping did not reach xB; R too close to Rmin?")
        return McCabeThieleResult(stages, feed_stage or n, self.R, self.Rmin,
                                  self.total_reflux_stages(), steps, x_int, y_int)

    # ---------------------------------------------------------------- plot
    def plot(self, ax=None, title=None):
        import matplotlib.pyplot as plt
        res = self.solve()
        rect, strip, x_int, y_int = self.operating_lines()
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        ax.plot(self.eq.xs, self.eq.ys, color="#1f5aa6", lw=2, label="equilibrium curve")
        ax.plot([0, 1], [0, 1], color="0.5", lw=1)
        ax.plot([x_int, self.xD], [y_int, self.xD], color="#c2571a", lw=1.5, label="rectifying line")
        ax.plot([self.xB, x_int], [self.xB, y_int], color="#2e8b57", lw=1.5, label="stripping line")
        if abs(self.q - 1.0) < 1e-12:
            ax.plot([self.xF, self.xF], [self.xF, y_int], "k--", lw=1, label="q-line")
        else:
            ax.plot([self.xF, x_int], [self.xF, y_int], "k--", lw=1, label="q-line")
        sx, sy = zip(*res.steps)
        ax.plot(sx, sy, color="0.2", lw=1)
        n_st = (len(res.steps) + 1) // 2
        every = 1 if n_st <= 16 else 5
        for k in range(1, len(res.steps), 2):
            xs, ys = res.steps[k]
            num = (k + 1) // 2
            if num % every and num not in (1, n_st):
                continue
            ax.annotate(str((k + 1) // 2), (xs, ys), xytext=(-9, 2), textcoords="offset points",
                        fontsize=7, color="0.25")
        for v in (self.xB, self.xF, self.xD):
            ax.axvline(v, color="0.85", lw=0.8, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("x, light component in liquid")
        ax.set_ylabel("y, light component in vapor")
        ax.set_title(title or f"McCabe-Thiele: {res.stages:.1f} stages, feed on {res.feed_stage}, "
                              f"R = {self.R:.2f} ({self.R / self.Rmin:.2f} Rmin)", fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.2)
        return ax, res
