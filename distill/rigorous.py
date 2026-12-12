"""Rigorous stage-by-stage column model: the MESH equations solved with the
Wang-Henke bubble-point method.

For every stage j and component i the model satisfies

* **M**aterial balances:   L_{j-1} x_{i,j-1} + V_{j+1} y_{i,j+1} + F_j z_{i,j}
                           - (L_j + U_j) x_{i,j} - V_j y_{i,j} = 0
* **E**quilibrium:         y_{i,j} = K_{i,j} x_{i,j}
* **S**ummations:          sum_i y_{i,j} = sum_i x_{i,j} = 1
* **H**eat (enthalpy) balances on every stage

Stage 1 is a total condenser (distillate leaves as liquid, U_1 = D) and
stage N is a partial reboiler. Substituting y = Kx into the material
balances gives, for each component, a tridiagonal linear system in the
liquid compositions down the column, solved in O(N) with the Thomas
algorithm. Stage temperatures are then updated from bubble points and
vapor flows from the energy balances, and the loop repeats until the
temperature profile stops changing.
"""

from dataclasses import dataclass, field

import numpy as np


def thomas(a, b, c, d):
    """Solve tridiagonal systems  a_j x_{j-1} + b_j x_j + c_j x_{j+1} = d_j.

    Arrays have shape (N, nc): the same stage structure solved for nc
    right-hand sides (one per component) at once.
    """
    N = b.shape[0]
    cp = np.zeros_like(b)
    dp = np.zeros_like(d)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for j in range(1, N):
        m = b[j] - a[j] * cp[j - 1]
        cp[j] = c[j] / m if j < N - 1 else 0.0
        dp[j] = (d[j] - a[j] * dp[j - 1]) / m
    x = np.zeros_like(d)
    x[-1] = dp[-1]
    for j in range(N - 2, -1, -1):
        x[j] = dp[j] - cp[j] * x[j + 1]
    return x


@dataclass
class ColumnResult:
    T: np.ndarray            # stage temperatures, K
    x: np.ndarray            # liquid mole fractions, shape (N, nc)
    y: np.ndarray            # vapor mole fractions, shape (N, nc)
    L: np.ndarray            # liquid flow leaving each stage
    V: np.ndarray            # vapor flow leaving each stage
    Qc: float                # condenser duty (heat removed), W if flows in mol/s
    Qr: float                # reboiler duty (heat added)
    D: float
    B: float
    iterations: int
    names: list = field(default_factory=list)

    @property
    def xD(self):
        return self.x[0]

    @property
    def xB(self):
        return self.x[-1]

    def summary(self):
        lines = [f"converged in {self.iterations} iterations",
                 f"condenser duty {self.Qc / 1e3:10.2f} kW   reboiler duty {self.Qr / 1e3:10.2f} kW",
                 f"{'component':14s} {'distillate':>11s} {'bottoms':>11s}"]
        for i, n in enumerate(self.names):
            lines.append(f"{n:14s} {self.xD[i]:11.5f} {self.xB[i]:11.5f}")
        return "\n".join(lines)


class Column:
    """Conventional column: total condenser, partial reboiler, one feed.

    N:           total stages *including* condenser (stage 1) and reboiler (stage N)
    feed_stage:  stage the feed enters (2 .. N-1)
    F, z, q:     feed rate (mol/s), composition and thermal condition
    D, R:        distillate rate and reflux ratio (the two column specs)
    cmo:         True skips the energy balances (constant molar overflow)
    """

    def __init__(self, mix, N, feed_stage, F, z, q, D, R, cmo=False):
        if not 2 <= feed_stage <= N - 1:
            raise ValueError("feed stage must be between 2 and N-1")
        self.mix, self.N, self.nf = mix, N, feed_stage
        self.F = F
        self.z = np.asarray(z, dtype=float) / np.sum(z)
        self.q, self.D, self.R, self.cmo = q, D, R, cmo
        self.B = F - D
        if self.B <= 0:
            raise ValueError("distillate rate must be less than the feed rate")

    def _feed_enthalpy(self):
        """Feed enthalpy from q: saturated liquid enthalpy minus (q - 1) times the latent heat."""
        mix, z = self.mix, self.z
        Tb = mix.bubble_T(z)
        hL = mix.hL(z, Tb)
        lam = mix.HV(z, Tb) - hL
        return hL - (self.q - 1.0) * lam

    def solve(self, tol=1e-6, maxiter=500, verbose=False):
        mix, N, nf, D, B, R = self.mix, self.N, self.nf - 1, self.D, self.B, self.R
        nc = mix.n
        Fj = np.zeros(N)
        Fj[nf] = self.F
        zF = np.zeros((N, nc))
        zF[nf] = self.z
        hF = self._feed_enthalpy()

        # Initial guesses: linear T between the bubble points of the
        # lightest and heaviest feed components; CMO vapor flows.
        Tb_pure = np.array([c.Tb for c in mix.comps])
        present = self.z > 1e-12
        T = np.linspace(Tb_pure[present].min(), Tb_pure[present].max(), N)
        V = np.zeros(N)
        V[1:nf + 1] = (R + 1.0) * D
        V[nf + 1:] = (R + 1.0) * D - (1.0 - self.q) * self.F
        x = np.tile(self.z, (N, 1))
        cumF = np.cumsum(Fj)
        omega, stall, last_dT = 1.0, 0, np.inf

        for it in range(1, maxiter + 1):
            # Liquid flows from total material balances around the top of the column.
            L = np.empty(N)
            L[:-1] = V[1:] + cumF[:-1] - D
            L[-1] = B
            K = np.array([mix.K(x[j], T[j]) for j in range(N)])

            # Tridiagonal component balances (one system per component).
            a = np.zeros((N, nc))
            b = np.zeros((N, nc))
            c = np.zeros((N, nc))
            a[1:] = L[:-1, None]
            b[:] = -(L[:, None] + V[:, None] * K)
            b[0] = -(L[0] + D)                       # total condenser: V_1 = 0, U_1 = D
            c[:-1] = V[1:, None] * K[1:]
            d = -Fj[:, None] * zF
            x = thomas(a, b, c, d)
            x = np.clip(x, 0.0, None)
            x /= x.sum(axis=1, keepdims=True)

            # New temperatures from stage bubble points.
            T_new = np.array([mix.bubble_T(x[j]) for j in range(N)])
            K = np.array([mix.K(x[j], T_new[j]) for j in range(N)])
            y = K * x
            y /= y.sum(axis=1, keepdims=True)
            y[0] = x[0]   # total condenser: report the vapor entering as distillate composition

            hL = np.array([mix.hL(x[j], T_new[j]) for j in range(N)])
            HV = np.array([mix.HV(y[j], T_new[j]) for j in range(N)])
            HV[0] = np.nan

            V_new = V.copy()
            V_new[1] = (R + 1.0) * D
            if not self.cmo:
                # Energy balance on stage j gives V_{j+1} from V_j (Wang-Henke form).
                for j in range(1, N - 1):
                    S = cumF[j - 1] - D
                    alpha_j = hL[j - 1] - HV[j]
                    beta_j = HV[j + 1] - hL[j]
                    gamma_j = S * (hL[j] - hL[j - 1]) + Fj[j] * (hL[j] - (hF if j == nf else 0.0))
                    V_new[j + 1] = (gamma_j - alpha_j * V_new[j]) / beta_j
            else:
                V_new[2:nf + 1] = (R + 1.0) * D
                V_new[nf + 1:] = (R + 1.0) * D - (1.0 - self.q) * self.F

            dT = np.max(np.abs(T_new - T))
            dV = np.max(np.abs(V_new[1:] - V[1:]) / V_new[1:])
            # Wide-boiling feeds can make the plain iteration oscillate; when the
            # temperature change stops shrinking, under-relax the updates.
            if dT > 0.9 * last_dT:
                stall += 1
                if stall >= 3:
                    omega, stall = max(0.15, 0.6 * omega), 0
            else:
                stall = 0
            last_dT = dT
            T = T + omega * (T_new - T)
            V = V + omega * (V_new - V)
            if verbose:
                print(f"iter {it:3d}  max dT = {dT:.3e} K  max dV/V = {dV:.3e}")
            if dT < tol and dV < tol:
                break
        else:
            raise RuntimeError("Wang-Henke iteration did not converge")

        L = np.empty(N)
        L[:-1] = V[1:] + cumF[:-1] - D
        L[-1] = B
        hL = np.array([mix.hL(x[j], T[j]) for j in range(N)])
        H2 = mix.HV(y[1], T[1])
        Qc = V[1] * H2 - (L[0] + D) * hL[0]
        Qr = D * hL[0] + B * hL[-1] + Qc - self.F * hF
        V[0] = 0.0
        return ColumnResult(T, x, y, L, V, Qc, Qr, D, B, it, mix.names)


def plot_profiles(res, title="", path=None):
    import matplotlib.pyplot as plt
    N = len(res.T)
    stages = np.arange(1, N + 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    axes[0].plot(res.T - 273.15, stages, "o-", color="#c2571a", ms=3)
    axes[0].set_xlabel("Temperature [°C]")
    axes[0].set_ylabel("Stage (1 = condenser)")
    for i, n in enumerate(res.names):
        axes[1].plot(res.x[:, i], stages, "o-", ms=3, label=n)
    axes[1].set_xlabel("Liquid mole fraction")
    axes[1].legend(fontsize=8)
    axes[2].plot(res.L[:-1], stages[:-1], "o-", ms=3, label="L (liquid)")
    axes[2].plot(res.V[1:], stages[1:], "s-", ms=3, label="V (vapor)")
    axes[2].set_xlabel("Molar flow [mol/s]")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].yaxis.get_major_locator().set_params(integer=True)
    axes[0].invert_yaxis()
    fig.suptitle(title or "Column profiles (Wang-Henke)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
