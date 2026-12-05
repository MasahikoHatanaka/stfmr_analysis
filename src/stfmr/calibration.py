"""RF 電流の較正、AMR、4 端子抵抗（仕様書 §5.3, §5.4, §10.1）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from uncertainties import correlated_values, ufloat
from uncertainties import umath

from .io import Measurement


# ------------------------------------------------------------------ AMR (E5.4, E5.5)

def amr_model(phi_deg, R_perp, dR, phi0_deg):
    """(E5.4): R(φ) = R_⊥ + ΔR_AMR cos²(φ - φ0)"""
    return R_perp + dR * np.cos(np.deg2rad(phi_deg - phi0_deg)) ** 2


@dataclass
class AMRFit:
    R_perp: object    # ufloat [Ω]（= 2 端子抵抗 R_2T）
    dR: object        # ufloat [Ω]
    phi0_deg: object  # ufloat [deg]
    phi: np.ndarray
    R: np.ndarray
    path: str

    def dR_dphi(self, phi_deg):
        """(E5.5): dR/dφ = -ΔR_AMR sin 2(φ - φ0)。φ はステージの角度 [deg]。"""
        x = (phi_deg - self.phi0_deg) * np.pi / 180
        return -self.dR * umath.sin(2 * x)


def fit_amr(m: Measurement) -> AMRFit:
    phi, R = m.col("Degree/deg"), m.col("Resistance/Ohm")
    p0 = [R.min(), np.ptp(R), phi[np.argmax(R)]]
    p, c = curve_fit(amr_model, phi, R, p0=p0)
    if p[1] < 0:                     # ΔR > 0 になるように φ0 を 90° ずらす
        p = [p[0] + p[1], -p[1], p[2] + 90]
        p, c = curve_fit(amr_model, phi, R, p0=p)
    p[2] = (p[2] + 90) % 180 - 90    # φ0 を (-90°, 90°] に
    Rp, dR, ph0 = correlated_values(p, c)
    return AMRFit(Rp, dR, ph0, phi, R, str(m.path))


# ------------------------------------------------------------------ Joule heating (E5.1–E5.3)

@dataclass
class JHDCFit:
    """(E5.1): R(I_dc) = R_0 + β I_dc²"""

    R0: object
    beta: object    # [Ω/A²]
    I: np.ndarray   # [A]
    R: np.ndarray
    path: str


def fit_jhdc(m: Measurement) -> JHDCFit:
    I = m.col("Current/mA") * 1e-3
    R = m.col("Resistance/Ohm")
    p, c = curve_fit(lambda I, R0, b: R0 + b * I**2, I, R, p0=[R.min(), 1e5])
    R0, b = correlated_values(p, c)
    return JHDCFit(R0, b, I, R, str(m.path))


@dataclass
class JHRFFit:
    """(E5.2): R(P) = R_0' + κ P"""

    R0: object
    kappa: object   # [Ω/W]
    f: float        # 測定周波数 [Hz]
    P: np.ndarray   # [W]
    R: np.ndarray
    path: str


def fit_jhrf(m: Measurement) -> JHRFFit:
    P = m.col("RF power/mW") * 1e-3
    R = m.col("Resistance/Ohm")
    p, c = curve_fit(lambda P, R0, k: R0 + k * P, P, R, p0=[R.min(), 1.0])
    R0, k = correlated_values(p, c)
    return JHRFFit(R0, k, m.param("MW Frequency"), P, R, str(m.path))


def rf_current(jhdc: JHDCFit, jhrf: JHRFFit, P: float):
    """(E5.3): I_rf = sqrt(2 κ P / β)（RF 電流の振幅）"""
    return umath.sqrt(2 * jhrf.kappa * P / jhdc.beta)


# ------------------------------------------------------------------ 4-terminal resistance

def four_terminal_resistance(m: Measurement):
    """4 端子抵抗: 正負の電流の V–I の傾き（§10.1）。"""
    I, V = m.col("Current(A)"), m.col("Voltage(V)")
    p, c = np.polyfit(I, V, 1, cov=True)
    return ufloat(p[0], np.sqrt(c[0, 0]))
