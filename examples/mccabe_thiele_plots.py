"""McCabe-Thiele diagrams: ideal benzene/toluene vs non-ideal ethanol/water."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt

from distill import EquilibriumCurve, McCabeThiele, Mixture

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

bt = McCabeThiele(EquilibriumCurve.from_mixture(Mixture(["benzene", "toluene"])),
                  xF=0.5, xD=0.95, xB=0.05, q=1.0, R_factor=1.3)
_, r1 = bt.plot(axes[0])
axes[0].set_title(f"Benzene / toluene, 1 atm\n{r1.stages:.1f} stages, feed on {r1.feed_stage}, "
                  f"R = {bt.R:.2f}, Rmin = {bt.Rmin:.2f}", fontsize=10)

eq = EquilibriumCurve.from_mixture(Mixture(["ethanol", "water"]))
ew = McCabeThiele(eq, xF=0.1, xD=0.86, xB=0.01, q=1.0, R_factor=1.3)
_, r2 = ew.plot(axes[1])
xaz = eq.azeotrope()
axes[1].plot(xaz, xaz, "r*", ms=12, label=f"azeotrope x = {xaz:.3f}")
axes[1].legend(loc="lower right", fontsize=8)
axes[1].set_title(f"Ethanol / water (Van Laar), 1 atm: tangent pinch\n{r2.stages:.1f} stages, "
                  f"feed on {r2.feed_stage}, R = {ew.R:.2f}, Rmin = {ew.Rmin:.2f}", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "mccabe_thiele.png"), dpi=140)

for name, res, mt in (("benzene/toluene", r1, bt), ("ethanol/water", r2, ew)):
    print(f"{name:16s} Rmin={mt.Rmin:.3f}  R={mt.R:.3f}  Nmin={res.Nmin:.2f}  "
          f"N={res.stages:.2f}  feed stage={res.feed_stage}")
