"""ラインシェイプのフィット（仕様書 §3.1, (E3.1)）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from uncertainties import correlated_values

from .constants import mu_0
from .io import Measurement


def F_S(H, H0, D):
    """対称ローレンツ関数 F_S（(E3.1)）。D は HWHM。"""
    return D**2 / ((H - H0) ** 2 + D**2)


def F_A(H, H0, D):
    """反対称ローレンツ関数 F_A（(E3.1)）。"""
    return D * (H - H0) / ((H - H0) ** 2 + D**2)


def model(H, VS, VA, H0, D, V0, V1):
    """(E3.1): V_mix = V_S F_S + V_A F_A + V_0 + V_1 H"""
    return VS * F_S(H, H0, D) + VA * F_A(H, H0, D) + V0 + V1 * H


@dataclass
class BranchFit:
    """正または負磁場側のフィット結果。H は |H| [A/m]（負磁場側も |H| を横軸にする、§3.1）。"""

    sign: int
    VS: object      # ufloat [V]
    VA: object      # ufloat [V]
    H0: object      # ufloat [A/m]
    D: object       # ufloat [A/m]（HWHM）
    V0: float
    V1: float
    H: np.ndarray   # フィットに使った |H|
    V: np.ndarray
    H_all: np.ndarray
    V_all: np.ndarray

    def curve(self, H):
        return model(H, self.VS.n, self.VA.n, self.H0.n, self.D.n, self.V0, self.V1)


def _fit(H, V, p0):
    popt, pcov = curve_fit(model, H, V, p0=p0, maxfev=40000)
    if not np.all(np.isfinite(pcov)):
        raise RuntimeError("covariance not determined")
    return popt, pcov


def fit_branch(H_abs: np.ndarray, V: np.ndarray, sign: int, window: float) -> BranchFit:
    """|H| を横軸にして (E3.1) をフィットする。

    1. 全域でフィット（初期値は |V - 中央値| が最大の点）
    2. 共鳴の周り ±window×Δ の範囲で再フィット
    """
    o = np.argsort(H_abs)
    H_abs, V = H_abs[o], V[o]
    base = np.median(V)
    i0 = np.argmax(np.abs(V - base))
    D0 = 0.03 * H_abs[i0] + 500.0
    p0 = [V[i0] - base, 0.0, H_abs[i0], D0, base, 0.0]
    popt, _ = _fit(H_abs, V, p0)
    H0, D = popt[2], abs(popt[3])
    m = np.abs(H_abs - H0) < window * D
    if m.sum() < 30:
        m = np.ones_like(H_abs, bool)
    popt, pcov = _fit(H_abs[m], V[m], popt)
    if popt[3] < 0:
        # (E3.1) は (Δ, V_A) → (-Δ, -V_A) で不変なので、Δ > 0 の表現にそろえる（共分散も同じ変換をする）
        J = np.diag([1, -1, 1, -1, 1, 1])
        popt, pcov = J @ popt, J @ pcov @ J
    VS, VA, H0u, Du, _, _ = correlated_values(popt, pcov)
    return BranchFit(sign, VS, VA, H0u, Du, popt[4], popt[5], H_abs[m], V[m], H_abs, V)


@dataclass
class SpectrumFit:
    """1 つの ST-FMR スペクトル（正負磁場）。"""

    path: str
    f: float          # [Hz]
    P: float          # [W]
    angle_deg: float  # ステージの角度 [deg]
    pos: BranchFit
    neg: BranchFit

    # §5.7: 磁場反転で反転する成分（奇成分）と反転しない成分（偶成分）
    @property
    def VS_odd(self):
        return (self.pos.VS - self.neg.VS) / 2

    @property
    def VS_even(self):
        return (self.pos.VS + self.neg.VS) / 2

    @property
    def VA_odd(self):
        return (self.pos.VA - self.neg.VA) / 2

    @property
    def H_FMR(self):
        """正負の |H_FMR| の平均（§4.1）。"""
        return (self.pos.H0 + self.neg.H0) / 2

    @property
    def Delta(self):
        return (self.pos.D + self.neg.D) / 2


def fit_spectrum(meas: Measurement, min_abs_field_mT: float, window: float) -> SpectrumFit:
    B = meas.col("Magnetic Field/mT") * 1e-3   # [T]
    H = B / mu_0                                # [A/m]
    V = meas.col("Voltage/V")
    Hmin = min_abs_field_mT * 1e-3 / mu_0
    pos = fit_branch(H[H > Hmin], V[H > Hmin], +1, window)
    neg = fit_branch(-H[H < -Hmin], V[H < -Hmin], -1, window)
    return SpectrumFit(str(meas.path), meas.param("MW Frequency"), meas.param("Power"),
                       meas.param("angle"), pos, neg)
