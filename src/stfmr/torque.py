"""トルク効率の定量（絶対値法、仕様書 §5）。

符号は §3.3 の規約による。物理的な符号（sub/Py/Pt/cap で正）への変換は符号因子 s で行う。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from uncertainties import ufloat
from uncertainties import umath

from .constants import e, hbar, mu_0
from .resonance import kittel_factor


def H_DL(VS, Delta, H_FMR, Meff, dR_dphi, I_rf, cos_phi):
    """(E5.6): H_DL = 2 V_S Δ (2H + M_eff) / [ (dR/dφ) I_rf cosφ sqrt(H(H + M_eff)) ]"""
    return 2 * VS * Delta / (dR_dphi * I_rf * cos_phi * kittel_factor(H_FMR, Meff))


def H_A(VA, Delta, H_FMR, Meff, dR_dphi, I_rf, cos_phi):
    """(E5.11): H_A = H_Oe + H_FL（(E5.6) に 1/sqrt(1 + M_eff/H) を掛けたもの）"""
    return H_DL(VA, Delta, H_FMR, Meff, dR_dphi, I_rf, cos_phi) / umath.sqrt(1 + Meff / H_FMR)


def electric_field(I_rf, R4T, L):
    """(E5.7): E = I_rf R_4T / L"""
    return I_rf * R4T / L


def xi_E(H_DL_, Ms, t, E):
    """(E5.8): ξ_DL^E = (2e/ħ) μ0 M_s t H_DL / E  [(Ω m)^-1]"""
    return 2 * e / hbar * mu_0 * Ms * t * H_DL_ / E


def xi_DL(xiE, rho_HM):
    """(E5.9): ξ_DL = ξ_DL^E ρ_HM"""
    return xiE * rho_HM


# ------------------------------------------------------------------ (E5.12)

def sech_model(d, xi_inf, lam):
    """(E5.12): ξ_DL(d) = ξ_∞ [1 - sech(d/λ_s)]"""
    return xi_inf * (1 - 1 / np.cosh(d / lam))


@dataclass
class DiffusionFit:
    xi_inf: object | None
    lam: object | None
    ok: bool
    message: str = ""


def fit_diffusion(d, xi, sxi) -> DiffusionFit:
    d, xi, sxi = map(np.asarray, (d, xi, sxi))
    m = (d > 0) & np.isfinite(xi)
    if m.sum() < 3:
        return DiffusionFit(None, None, False, "fewer than 3 points")
    sig = sxi[m] if np.all(sxi[m] > 0) else None
    try:
        p0 = [xi[m][np.argmax(np.abs(xi[m]))], np.median(d[m])]
        p, c = curve_fit(sech_model, d[m], xi[m], p0=p0, sigma=sig, maxfev=20000)
        if not np.all(np.isfinite(c)):
            raise RuntimeError("covariance not determined")
        return DiffusionFit(ufloat(p[0], np.sqrt(c[0, 0])), ufloat(abs(p[1]), np.sqrt(c[1, 1])), True)
    except Exception as exc:  # フィットが収束しない場合も結果は出す
        return DiffusionFit(None, None, False, str(exc))
