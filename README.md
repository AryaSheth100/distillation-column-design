# distillation-column-design

[![tests](https://github.com/AryaSheth100/distillation-column-design/actions/workflows/tests.yml/badge.svg)](https://github.com/AryaSheth100/distillation-column-design/actions/workflows/tests.yml)

Distillation column design from first principles in Python: **McCabe-Thiele** for binaries (including non-ideal systems with azeotropes and tangent pinches), the **Fenske-Underwood-Gilliland-Kirkbride** shortcut method for multicomponent columns, and a **rigorous stage-by-stage MESH model** solved with the Wang-Henke bubble-point method and the Thomas algorithm.

![McCabe-Thiele diagrams](docs/mccabe_thiele.png)

```text
$ python examples/btx_column.py
Shortcut (Fenske-Underwood-Gilliland-Kirkbride)
  alpha (rel. to toluene) = [2.426 1.    0.357]
  Nmin = 8.78   Rmin = 1.397   R = 1.816   N = 18.81   feed stage = 9.8

Rigorous Wang-Henke, 20 stages (incl. condenser + reboiler), feed on stage 11
converged in 78 iterations
condenser duty    3039.76 kW   reboiler duty    3166.26 kW
component       distillate     bottoms
benzene            0.97897     0.01132
toluene            0.02103     0.52714
o-xylene           0.00000     0.46154
  benzene recovery in distillate: 0.9790
  toluene recovery in bottoms:    0.9790

Best feed stage from rigorous sweep: 10 (Kirkbride estimate: 11)
```

The shortcut design was sized for 98% key recoveries; simulating it rigorously gives 97.9%. That's the normal workflow in industry: shortcut to get N, R and the feed location, then rigorous simulation to check and refine.

## Features

- **VLE**: modified Raoult's law, Antoine vapor pressures, activity models (ideal, Van Laar, multicomponent NRTL)
- **Enthalpy model** for energy balances: liquid heat capacity + Watson-corrected heat of vaporization
- **McCabe-Thiele**: stage stepping, optimal feed stage, minimum reflux (detects tangent pinches), total-reflux minimum stages, publication-style diagrams
- **Shortcut (FUG)**: Fenske Nmin and non-key distribution, Underwood Rmin, Gilliland/Molokanov stages, Kirkbride feed location, with relative volatilities re-evaluated at the column ends
- **Rigorous column**: full MESH equations, Wang-Henke bubble-point method, tridiagonal component balances, stage energy balances, adaptive under-relaxation for wide-boiling feeds, condenser and reboiler duties
- Feed-stage optimization by sweeping the rigorous model
- 10-compound property database (aromatics, alkanes, alcohols, water, acetone)

## Usage

```bash
pip install numpy scipy matplotlib pytest
python -m pytest -q                      # 18 tests
python examples/mccabe_thiele_plots.py   # docs/mccabe_thiele.png
python examples/btx_column.py            # docs/btx_profiles.png, docs/feed_stage.png
```

```python
from distill import Mixture, EquilibriumCurve, McCabeThiele, shortcut, Column

# Binary design
eq = EquilibriumCurve.from_mixture(Mixture(["benzene", "toluene"]))
res = McCabeThiele(eq, xF=0.5, xD=0.95, xB=0.05, q=1.0, R_factor=1.3).solve()
res.stages, res.feed_stage, res.Rmin

# Multicomponent: shortcut, then rigorous
mix = Mixture(["benzene", "toluene", "o-xylene"])
s = shortcut(mix, F=100, z=[0.35, 0.35, 0.30], lk=0, hk=1, rec_lk=0.98, rec_hk=0.98)
col = Column(mix, N=20, feed_stage=11, F=100, z=[0.35, 0.35, 0.30], q=1.0, D=s.D, R=s.R)
out = col.solve()            # out.T, out.x, out.y, out.L, out.V, out.Qc, out.Qr
```

## How it works

### 1. Vapor-liquid equilibrium (`thermo.py`)

Each component's K-value is `K_i = γ_i P_i^sat(T) / P`. Vapor pressures come from the Antoine equation. The activity coefficient γ captures how unlike molecules interact in the liquid:

- **Ideal** (γ = 1) works for chemically similar mixtures like benzene/toluene.
- **Van Laar** is a two-parameter binary model. With literature parameters it puts the ethanol-water azeotrope at x ≈ 0.91 and 78.2 °C (experiment: 0.894 and 78.15 °C).
- **NRTL** handles any number of components. The tests check the matrix implementation against the closed-form binary equations.

A **bubble point** is the temperature where `Σ K_i x_i = 1`, found with Brent's method. The **dew point** iterates on the liquid composition too, because γ depends on it.

### 2. McCabe-Thiele (`mccabe_thiele.py`)

With constant molar overflow, the mass balance in each column section is a straight *operating line*. Stages are stepped off from the top: horizontally from the operating line to the equilibrium curve (one equilibrium stage), then vertically back to the operating line (the mass balance between stages). The code switches from the rectifying to the stripping line as soon as it passes their intersection, which gives the optimal feed stage.

**Minimum reflux** is the slope of the steepest rectifying line that just touches the equilibrium curve. For ideal systems the touch point is at the feed. For ethanol-water the curve bends toward the diagonal near the azeotrope, so the line touches there first: a *tangent pinch*. The code scans the whole curve for the binding point, which is why it gets Rmin = 1.93 for the ethanol column above. A feed-pinch calculation would give 1.23, and a column built on that number would never reach spec.

### 3. Shortcut design (`shortcut.py`)

- **Fenske**: at total reflux, `N_min = ln[(d/b)_LK / (d/b)_HK] / ln α_LK`. The same equation tells you how non-key components split.
- **Underwood**: solve `Σ α_i z_i / (α_i − θ) = 1 − q` for the root θ between the keys, then `R_min = Σ α_i d_i / (α_i − θ) / D − 1`.
- **Gilliland** (Molokanov's equation) connects `(R − R_min)/(R + 1)` to `(N − N_min)/(N + 1)`.
- **Kirkbride** splits the stages above and below the feed.

Relative volatilities change along the column, so the code evaluates them at the distillate dew point and the bottoms bubble point, takes the geometric mean, and repeats until the product compositions stop changing.

### 4. Rigorous MESH model (`rigorous.py`)

The rigorous model solves the **M**aterial balances, **E**quilibrium relations, **S**ummation equations and **H**eat balances on every stage simultaneously. The Wang-Henke method splits this into steps that are each easy to solve:

1. **Component balances.** With temperatures and flows fixed, substituting `y = Kx` into each component's material balance gives a *tridiagonal* linear system down the column: each stage only connects to the stage above and below. The Thomas algorithm solves it in O(N), for all components at once.
2. **Temperatures.** Normalize each stage's liquid composition and update the stage temperature to its bubble point.
3. **Vapor flows.** Energy balances give the next stage's vapor flow from the current one: `V_{j+1} = (γ_j − α_j V_j) / β_j`, where α, β and γ are differences of liquid and vapor enthalpies. Liquid flows follow from total material balances.
4. **Repeat** until the temperature profile stops changing.

Feeds with a wide boiling range can make the plain iteration oscillate. When the temperature change stops shrinking, the solver automatically under-relaxes the updates, which is how the feed-stage sweep converges for every feed location, including bad ones.

![Column profiles](docs/btx_profiles.png)

The temperature, composition and flow profiles show what the shortcut can't: toluene peaks just above the feed, o-xylene is fully confined to the stripping section, and the liquid flow jumps at the feed stage because the feed is saturated liquid.

![Feed stage optimization](docs/feed_stage.png)

## Validation

| Test | Check |
|---|---|
| Antoine constants | reproduce each compound's normal boiling point within 1% in pressure |
| NRTL | matrix form equals the closed-form binary equations |
| Ethanol-water | azeotrope between 0.87 and 0.93 at 78.2 ± 0.5 °C |
| Thomas algorithm | matches a dense linear solve |
| McCabe-Thiele Rmin | equals the analytic constant-α result |
| Total reflux | stage count equals the Fenske equation |
| Underwood (binary) | equals the McCabe-Thiele Rmin |
| Gilliland | N → N_min as R → ∞; N → ∞ as R → R_min |
| Rigorous column | component balances close to 1e-8; stage energy balances hold; CMO mode reproduces McCabe-Thiele; shortcut design meets its spec within 1% |

## Project layout

```
distill/
  thermo.py          Antoine, activity models, bubble/dew points, enthalpies
  mccabe_thiele.py   binary graphical method, Rmin with tangent pinch, plots
  shortcut.py        Fenske, Underwood, Gilliland, Kirkbride
  rigorous.py        MESH equations, Wang-Henke, Thomas algorithm, profile plots
examples/            scripts that generate the figures in docs/
tests/               pytest suite
```

## References

- J. C. Wang and G. E. Henke, "Tridiagonal matrix for distillation," *Hydrocarbon Processing* 45(8) (1966) 155–163.
- J. D. Seader, E. J. Henley, D. K. Roper, *Separation Process Principles*, Wiley.
- A. J. V. Underwood, "Fractional distillation of multicomponent mixtures," *Chem. Eng. Prog.* 44 (1948) 603–614.
- Y. K. Molokanov et al., "An approximation method for calculating the basic parameters of multicomponent fractionation," *Int. Chem. Eng.* 12 (1972) 209–212.
