"""Benzene / toluene / o-xylene column: FUG shortcut design, then rigorous
Wang-Henke simulation of that design, then a feed-stage optimization."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt
import numpy as np

from distill import Column, Mixture, plot_profiles, shortcut

mix = Mixture(["benzene", "toluene", "o-xylene"], P=101325.0)
F, z = 100.0, np.array([0.35, 0.35, 0.30])          # mol/s

s = shortcut(mix, F, z, lk=0, hk=1, rec_lk=0.98, rec_hk=0.98, q=1.0, R_factor=1.3)
print("Shortcut (Fenske-Underwood-Gilliland-Kirkbride)")
print(f"  alpha (rel. to toluene) = {np.round(s.alpha, 3)}")
print(f"  Nmin = {s.Nmin:.2f}   Rmin = {s.Rmin:.3f}   R = {s.R:.3f}   N = {s.N:.2f}   "
      f"feed stage = {s.feed_stage:.1f}")

N = int(np.ceil(s.N)) + 1                  # + total condenser
nf = int(round(s.feed_stage)) + 1
col = Column(mix, N, nf, F, z, q=1.0, D=s.D, R=s.R)
res = col.solve()
print(f"\nRigorous Wang-Henke, {N} stages (incl. condenser + reboiler), feed on stage {nf}")
print(res.summary())
print(f"  benzene recovery in distillate: {res.D * res.xD[0] / (F * z[0]):.4f}")
print(f"  toluene recovery in bottoms:    {res.B * res.xB[1] / (F * z[1]):.4f}")
plot_profiles(res, f"BTX column: {N} stages, feed on {nf}, R = {s.R:.2f}",
              os.path.join(_common.DOCS, "btx_profiles.png"))

# Feed-stage sweep: where should the feed go?
stages = list(range(3, N - 1))
purity, duty = [], []
for f in stages:
    r = Column(mix, N, f, F, z, 1.0, s.D, s.R).solve()
    purity.append(r.xD[0])
    duty.append(r.Qr / 1e3)
best = stages[int(np.argmax(purity))]
print(f"\nBest feed stage from rigorous sweep: {best} (Kirkbride estimate: {nf})")

fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(stages, purity, "o-", color="#1f5aa6")
ax.axvline(best, color="#2e8b57", ls="--", lw=1, label=f"rigorous optimum (stage {best})")
ax.axvline(nf, color="#c2571a", ls=":", lw=1.5, label=f"Kirkbride estimate (stage {nf})")
ax.set_xlabel("Feed stage (1 = condenser)")
ax.set_ylabel("Benzene mole fraction in distillate")
ax.set_title("Feed-stage optimization at fixed R and D")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "feed_stage.png"), dpi=140)
