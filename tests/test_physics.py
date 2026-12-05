"""物理の式の検証（仕様書の式と実装が合っていることを確かめる）。"""

import numpy as np
import pytest
from uncertainties import ufloat

from stfmr import lineshape as ls
from stfmr import thickness, torque
from stfmr.config import Layout, Wedge
from stfmr.constants import MU_B, hbar, mu_0
from stfmr.resonance import fit_kittel, fit_linewidth, kittel_H

GAMMA = 2.1 * MU_B / hbar


# ------------------------------------------------------------------ (E3.1)

@pytest.mark.parametrize("VA_sign", [+1, -1])
def test_lineshape_roundtrip(VA_sign):
    """合成スペクトルから V_S, V_A, H_FMR, Δ が戻ること。"""
    rng = np.random.default_rng(0)
    H = np.linspace(60e3, 180e3, 1500)
    true = dict(VS=4e-6, VA=VA_sign * 30e-6, H0=115e3, D=2.7e3, V0=1e-5, V1=2e-11)
    V = ls.model(H, *true.values()) + rng.normal(0, 2e-8, H.size)
    fit = ls.fit_branch(H, V, +1, window=12)
    assert fit.VS.n == pytest.approx(true["VS"], rel=1e-2)
    assert fit.VA.n == pytest.approx(true["VA"], rel=1e-2)
    assert fit.H0.n == pytest.approx(true["H0"], rel=1e-4)
    assert fit.D.n == pytest.approx(true["D"], rel=1e-2)
    assert fit.D.n > 0


# ------------------------------------------------------------------ (E3.2)–(E3.3), (E5.6)

def _llg_mixing_voltage(H, f, alpha, Meff, phi, I_rf, dR, H_DL, H_A, gamma=GAMMA):
    """線形化した LLG 方程式（§3.3 の符号規約）から整流電圧を数値で求める。"""
    gm, w = gamma * mu_0, 2 * np.pi * f
    dRdphi = -dR * np.sin(2 * phi)
    out = []
    for h in H:
        A = np.array([[1j * w, gm * (h + Meff) + 1j * w * alpha], [-(gm * h + 1j * w * alpha), 1j * w]])
        b = np.array([gm * H_DL * np.cos(phi), -gm * H_A * np.cos(phi)])
        m2 = np.linalg.solve(A, b)[0]
        out.append(0.5 * I_rf * np.real(dRdphi * m2))
    return np.array(out)


def test_absolute_formula_against_llg():
    """(E5.6), (E5.11) が線形化 LLG の数値解と一致すること（α の 1 次の補正の範囲で）。"""
    f, alpha, Meff, phi, I_rf, dR = 11e9, 0.003, 7.5e5, np.deg2rad(135), 5e-3, 3.0
    H_DL, H_A = 20.0, 50.0
    H0 = kittel_H(f, Meff, GAMMA)
    H = np.linspace(H0 - 20e3, H0 + 20e3, 3001)
    V = _llg_mixing_voltage(H, f, alpha, Meff, phi, I_rf, dR, H_DL, H_A)
    fit = ls.fit_branch(H, V, +1, window=12)
    dRdphi = -dR * np.sin(2 * phi)
    hdl = torque.H_DL(fit.VS.n, fit.D.n, fit.H0.n, Meff, dRdphi, I_rf, np.cos(phi))
    ha = torque.H_A(fit.VA.n, fit.D.n, fit.H0.n, Meff, dRdphi, I_rf, np.cos(phi))
    assert hdl == pytest.approx(H_DL, rel=0.01)
    assert ha == pytest.approx(H_A, rel=0.001)


def test_inhomogeneous_broadening_measured_delta():
    """ローレンツ分布の不均一広がりがあっても、測定した Δ を使えば H_DL が戻ること（§3.2）。"""
    f, alpha, Meff, phi, I_rf, dR, H_DL = 11e9, 0.003, 7.5e5, np.deg2rad(135), 5e-3, 3.0, 20.0
    H0 = kittel_H(f, Meff, GAMMA)
    G = 600.0
    Hg = np.linspace(H0 - 60e3, H0 + 60e3, 24001)
    Vg = _llg_mixing_voltage(Hg, f, alpha, Meff, phi, I_rf, dR, H_DL, 0.0)
    offs = np.linspace(-40 * G, 40 * G, 4001)
    w = G / np.pi / (offs**2 + G**2); w /= w.sum()
    H = np.linspace(H0 - 15e3, H0 + 15e3, 1501)
    V = sum(wi * np.interp(H + o, Hg, Vg) for o, wi in zip(offs, w))
    fit = ls.fit_branch(H, V, +1, window=12)
    hdl = torque.H_DL(fit.VS.n, fit.D.n, fit.H0.n, Meff, -dR * np.sin(2 * phi), I_rf, np.cos(phi))
    assert hdl == pytest.approx(H_DL, rel=0.03)


# ------------------------------------------------------------------ (E4.1), (E4.2)

def test_kittel_and_linewidth_roundtrip():
    f = np.arange(8, 15) * 1e9
    H = kittel_H(f, 6.5e5, GAMMA)
    kit = fit_kittel(f, H, np.full_like(H, 10.0), GAMMA)
    assert kit.Meff.n == pytest.approx(6.5e5, rel=1e-6)
    D = 150.0 + 2 * np.pi / (GAMMA * mu_0) * 0.009 * f
    lw = fit_linewidth(f, D, np.full_like(D, 5.0), GAMMA)
    assert lw.alpha.n == pytest.approx(0.009, rel=1e-6)
    assert lw.Delta0.n == pytest.approx(150.0, rel=1e-6)


# ------------------------------------------------------------------ §6: thickness correction

WEDGE = Wedge(rate=0.0475e-9, shutter_speed=0.08e-3, start_position=2e-3, duration=187.5)
LAYOUT = Layout(x1=1e-3, pitch=0.6e-3, bar_width=8e-6, bar_length=180e-6)


def test_wedge_design():
    """(E6.1): 2–17 mm で 0 → 8.906 nm。"""
    assert thickness.d_wedge(1.5e-3, WEDGE) == 0.0
    assert thickness.d_wedge(17e-3, WEDGE) == pytest.approx(0.0475e-9 * 187.5)
    assert thickness.bar_position(26, LAYOUT) == pytest.approx(16e-3)


def test_calibration_relations():
    """§6.6 の解析的な関係: d* → d_ref、スケールで ρ と ξ_DL が k 倍、シフト（クリップなし）で ρ が不変。"""
    n = np.arange(1, 27)
    x = thickness.bar_position(n, LAYOUT)
    d_true = 0.7 * thickness.d_wedge(x, WEDGE)          # 実際は公称の 0.7 倍とする
    rho_true = 100e-8
    G = 3e-4 + (LAYOUT.bar_width / LAYOUT.bar_length) * d_true / rho_true
    d_nom = thickness.d_wedge(x, WEDGE)
    fit = thickness.fit_conductance(n, d_nom, G, (5, 25))
    G_ref = 3e-4 + (LAYOUT.bar_width / LAYOUT.bar_length) * 3e-9 / rho_true
    cal = thickness.calibrate(fit, [G_ref, G_ref], 3e-9, WEDGE)
    assert cal.k == pytest.approx(0.7, rel=1e-9)        # スケール補正で真の膜厚に戻る
    sets = thickness.thickness_sets(x, WEDGE, cal, ("shift", "scale"))
    rho = {k: thickness.fit_conductance(n, d, G, (5, 25)).rho(LAYOUT).n for k, (d, _) in sets.items()}
    assert rho["scale"] == pytest.approx(rho_true, rel=1e-9)
    assert rho["scale"] == pytest.approx(cal.k * rho["nom"], rel=1e-9)
    xiE = ufloat(-5e3, 1e2)
    assert torque.xi_DL(xiE, rho["scale"]).n == pytest.approx(cal.k * torque.xi_DL(xiE, rho["nom"]).n)
    # シフト補正で、フィット範囲のバーがすべて傾斜部分に残るなら傾きは変わらない
    i = (n >= 5) & (n <= 25)
    if np.all(sets["shift"][0][i] > 0):
        assert rho["shift"] == pytest.approx(rho["nom"], rel=1e-9)
