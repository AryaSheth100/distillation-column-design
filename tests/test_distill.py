import numpy as np
import pytest

from distill import (COMPOUNDS, Mixture, NRTL, EquilibriumCurve, McCabeThiele, Column,
                     shortcut, thomas, gilliland_molokanov, underwood)


# ------------------------------------------------------------------ thermo
@pytest.mark.parametrize("name", ["benzene", "toluene", "water", "ethanol", "methanol"])
def test_antoine_reproduces_normal_boiling_point(name):
    c = COMPOUNDS[name]
    assert c.psat(c.Tb) == pytest.approx(101325.0, rel=0.01)


def test_nrtl_binary_matches_closed_form():
    a = np.array([[0.0, 0.3], [0.9, 0.0]])
    b = np.array([[0.0, 150.0], [-80.0, 0.0]])
    alpha = np.full((2, 2), 0.3)
    T, x1 = 350.0, 0.3
    x2 = 1 - x1
    t12, t21 = a[0, 1] + b[0, 1] / T, a[1, 0] + b[1, 0] / T
    G12, G21 = np.exp(-0.3 * t12), np.exp(-0.3 * t21)
    ln1 = x2**2 * (t21 * (G21 / (x1 + x2 * G21))**2 + t12 * G12 / (x2 + x1 * G12)**2)
    ln2 = x1**2 * (t12 * (G12 / (x2 + x1 * G12))**2 + t21 * G21 / (x1 + x2 * G21)**2)
    g = NRTL(a, b, alpha).gamma(np.array([x1, x2]), T)
    np.testing.assert_allclose(np.log(g), [ln1, ln2], rtol=1e-10)


def test_ethanol_water_azeotrope():
    mix = Mixture(["ethanol", "water"])
    eq = EquilibriumCurve.from_mixture(mix)
    xaz = eq.azeotrope()
    assert 0.87 < xaz < 0.93          # experimental: 0.894
    _, T = mix.y_eq([xaz, 1 - xaz])
    assert T - 273.15 == pytest.approx(78.2, abs=0.5)


def test_thomas_matches_dense_solve():
    rng = np.random.default_rng(0)
    N = 12
    a, c = rng.random((N, 1)), rng.random((N, 1))
    b = 3 + rng.random((N, 1))
    d = rng.random((N, 1))
    A = np.diag(b[:, 0]) + np.diag(a[1:, 0], -1) + np.diag(c[:-1, 0], 1)
    np.testing.assert_allclose(thomas(a, b, c, d)[:, 0], np.linalg.solve(A, d[:, 0]))


# ------------------------------------------------------------ McCabe-Thiele
def test_minimum_reflux_matches_analytic_for_constant_alpha():
    alpha, xF, xD, xB = 2.5, 0.4, 0.95, 0.05
    mt = McCabeThiele(EquilibriumCurve.from_alpha(alpha), xF, xD, xB, q=1.0, R_factor=1.5)
    Rmin = (xD / xF - alpha * (1 - xD) / (1 - xF)) / (alpha - 1)
    assert mt.Rmin == pytest.approx(Rmin, rel=1e-3)


def test_total_reflux_matches_fenske():
    alpha, xD, xB = 2.5, 0.98, 0.02
    mt = McCabeThiele(EquilibriumCurve.from_alpha(alpha), 0.5, xD, xB, R_factor=1.5)
    fenske = np.log(xD / (1 - xD) * (1 - xB) / xB) / np.log(alpha)
    assert mt.total_reflux_stages() == pytest.approx(fenske, abs=0.3)


def test_stages_decrease_with_reflux():
    eq = EquilibriumCurve.from_alpha(2.4)
    n = [McCabeThiele(eq, 0.5, 0.95, 0.05, R_factor=f).solve().stages for f in (1.1, 1.5, 3.0)]
    assert n[0] > n[1] > n[2]


def test_ethanol_water_tangent_pinch():
    """Rmin for ethanol-water is set by a tangent pinch, not by the feed:
    the operating line through the feed intersection would cross the curve."""
    eq = EquilibriumCurve.from_mixture(Mixture(["ethanol", "water"]))
    mt = McCabeThiele(eq, xF=0.1, xD=0.86, xB=0.01, R_factor=1.5)
    yq = eq.y(0.1)
    Rmin_feed_pinch = (0.86 - yq) / (yq - 0.1)
    assert mt.Rmin > 1.3 * Rmin_feed_pinch


# ------------------------------------------------------------------ FUG
def test_gilliland_limits():
    assert gilliland_molokanov(1e6, 1.0, 7.0) == pytest.approx(7.0, rel=1e-3)
    assert gilliland_molokanov(1.0001, 1.0, 7.0) > 100


def test_underwood_binary_equals_mccabe_rmin():
    alpha = np.array([2.5, 1.0])
    z = np.array([0.4, 0.6])
    xD, xB, F = 0.95, 0.05, 1.0
    D = F * (z[0] - xB) / (xD - xB)
    d = np.array([xD * D, (1 - xD) * D])
    Rmin, _ = underwood(alpha, z, 1.0, d, 0, 1)
    mt = McCabeThiele(EquilibriumCurve.from_alpha(2.5), 0.4, xD, xB, R_factor=1.5)
    assert Rmin == pytest.approx(mt.Rmin, rel=2e-3)


# ---------------------------------------------------------------- rigorous
@pytest.fixture(scope="module")
def btx():
    mix = Mixture(["benzene", "toluene", "o-xylene"])
    z = np.array([0.35, 0.35, 0.30])
    s = shortcut(mix, 100.0, z, lk=0, hk=1, rec_lk=0.98, rec_hk=0.98, R_factor=1.3)
    N = int(np.ceil(s.N)) + 1
    col = Column(mix, N, int(round(s.feed_stage)) + 1, 100.0, z, 1.0, s.D, s.R)
    return mix, z, s, col.solve()


def test_rigorous_component_balance_closes(btx):
    _, z, _, r = btx
    np.testing.assert_allclose(r.D * r.xD + r.B * r.xB, 100.0 * z, atol=1e-8)


def test_rigorous_stage_energy_balances(btx):
    mix, _, _, r = btx
    hL = np.array([mix.hL(r.x[j], r.T[j]) for j in range(len(r.T))])
    HV = np.array([mix.HV(r.y[j], r.T[j]) for j in range(len(r.T))])
    # interior stages above the feed: L_{j-1} h_{j-1} + V_{j+1} H_{j+1} = L_j h_j + V_j H_j
    for j in range(2, 6):
        lhs = r.L[j - 1] * hL[j - 1] + r.V[j + 1] * HV[j + 1]
        rhs = r.L[j] * hL[j] + r.V[j] * HV[j]
        assert lhs == pytest.approx(rhs, rel=1e-4)


def test_shortcut_design_meets_spec_rigorously(btx):
    _, z, _, r = btx
    rec_lk = r.D * r.xD[0] / (100.0 * z[0])
    rec_hk = r.B * r.xB[1] / (100.0 * z[1])
    assert rec_lk == pytest.approx(0.98, abs=0.01)
    assert rec_hk == pytest.approx(0.98, abs=0.01)


def test_rigorous_cmo_agrees_with_mccabe_thiele():
    mix = Mixture(["benzene", "toluene"])
    mt = McCabeThiele(EquilibriumCurve.from_mixture(mix), 0.5, 0.95, 0.05, R_factor=1.3)
    res = mt.solve()
    D = 100 * (0.5 - 0.05) / 0.9
    r = Column(mix, int(np.ceil(res.stages)) + 1, res.feed_stage + 1, 100, [0.5, 0.5], 1.0,
               D, mt.R, cmo=True).solve()
    assert r.xD[0] >= 0.95 - 1e-3 and r.xB[0] <= 0.05 + 1e-3
