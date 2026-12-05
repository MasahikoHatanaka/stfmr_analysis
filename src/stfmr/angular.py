"""磁場角度依存（仕様書 §7.3, (E7.1), (E7.2)）。

H_FMR と Δ が角度で変わる影響を除くため、各角度で次の規格化をしてからフィットする（§7.3）:

    y_S(φ) = 2 V_S Δ / (I_rf K),   K = sqrt(H(H+M_eff)) / (2H+M_eff)
    y_A(φ) = 2 V_A Δ / (I_rf K sqrt(1 + M_eff/H))

(E3.2) より、従来型のトルクだけなら y_S = (dR/dφ) cosφ H_DL = -ΔR_AMR sin2φ cosφ H_DL となる。
したがって H_DL = -S_y / ΔR_AMR、H_A = -A_y / ΔR_AMR。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from uncertainties import correlated_values

from .resonance import kittel_factor


def basis(phi_rad):
    """(E7.1), (E7.2) の基底: sin2φ cosφ, sin2φ sinφ, sin2φ"""
    s2 = np.sin(2 * phi_rad)
    return np.vstack([s2 * np.cos(phi_rad), s2 * np.sin(phi_rad), s2]).T


def angular_model(phi_rad, cy, cx, cz):
    return basis(phi_rad) @ np.array([cy, cx, cz])


@dataclass
class AngularFit:
    phi_deg: np.ndarray     # 電流方向から測った角度（φ0 を差し引いた値）
    y: np.ndarray
    sy: np.ndarray
    coef: tuple             # (c_y, c_x, c_z) ufloat

    def curve(self, phi_deg):
        return angular_model(np.deg2rad(phi_deg), *[c.n for c in self.coef])


def _fit(phi_deg, y, sy):
    p, c = curve_fit(angular_model, np.deg2rad(phi_deg), y, p0=[np.max(np.abs(y)), 0, 0],
                     sigma=sy if np.all(sy > 0) else None)
    return tuple(correlated_values(p, c))


def normalized_points(spectra, Meff, I_rf, phi0_deg):
    """正磁場側を φ、負磁場側（|H| 座標）を φ + 180° の点として、規格化した y_S, y_A を作る。"""
    phi, yS, yA = [], [], []
    for sp in spectra:
        for br, add in ((sp.pos, 0.0), (sp.neg, 180.0)):
            K = kittel_factor(br.H0, Meff)
            sq = (1 + Meff / br.H0) ** 0.5
            phi.append(sp.angle_deg - phi0_deg.n + add)
            yS.append(2 * br.VS * br.D / (I_rf * K))
            yA.append(2 * br.VA * br.D / (I_rf * K * sq))
    return np.array(phi), yS, yA


def fit_angular(spectra, Meff, I_rf, phi0_deg):
    phi, yS, yA = normalized_points(spectra, Meff, I_rf, phi0_deg)
    out = []
    for y in (yS, yA):
        v = np.array([u.n for u in y])
        s = np.array([u.s for u in y])
        out.append(AngularFit(phi, v, s, _fit(phi, v, s)))
    return out[0], out[1]
