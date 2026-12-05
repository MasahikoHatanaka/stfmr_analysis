"""バー位置・膜厚・HM 抵抗率・膜厚補正（仕様書 §2.2, §2.3, §6）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from uncertainties import ufloat

from .config import Layout, Wedge


def bar_position(n, layout: Layout):
    """(E2.1): x_n = x_1 + (n - 1) p"""
    return layout.x1 + (np.asarray(n) - 1) * layout.pitch


def d_wedge(x, wedge: Wedge, dx: float = 0.0):
    """(E6.1)（dx ≠ 0 のときは (E6.4)）: d(x) = r clip((x - x_s + Δx)/v, 0, T)"""
    t = np.clip((np.asarray(x) - wedge.start_position + dx) / wedge.shutter_speed, 0.0, wedge.duration)
    return wedge.rate * t


@dataclass
class ConductanceFit:
    """(E2.2) / (E6.2): G = G_0 + a d（a = (w/L)/ρ_HM）"""

    G0: float
    a: float
    cov: np.ndarray   # (a, G0) の共分散（np.polyfit の順）
    bars: np.ndarray  # フィットに使ったバー
    d: np.ndarray
    G: np.ndarray

    def rho(self, layout: Layout):
        """ρ_HM = (w/L) / a [Ω m]"""
        a = ufloat(self.a, np.sqrt(self.cov[0, 0]))
        return (layout.bar_width / layout.bar_length) / a


def fit_conductance(bars, d, G, fit_bars: tuple[int, int]) -> ConductanceFit:
    """fit_bars の範囲で、膜厚が正のバーだけを使って直線フィットする。"""
    bars, d, G = map(np.asarray, (bars, d, G))
    m = (bars >= fit_bars[0]) & (bars <= fit_bars[1]) & (d > 0)
    (a, G0), cov = np.polyfit(d[m], G[m], 1, cov=True)
    return ConductanceFit(G0, a, cov, bars[m], d[m], G[m])


@dataclass
class Calibration:
    """reference による校正（§6.2, §6.3）。"""

    G_ref: float
    sG_ref: float
    d_star: float
    sd_star: float
    d_ref: float
    dx: float        # シフト補正の位置のずれ Δx [m]
    k: float         # スケール補正の係数
    in_range: bool   # d* がフィットに使った膜厚範囲内か
    G_refs: np.ndarray


def calibrate(fit: ConductanceFit, G_refs, d_ref: float, wedge: Wedge) -> Calibration:
    G_refs = np.asarray(G_refs)
    Gr = G_refs.mean()
    sGr = G_refs.std(ddof=1) / np.sqrt(len(G_refs)) if len(G_refs) > 1 else 0.0
    a, G0 = fit.a, fit.G0
    ds = (Gr - G0) / a                                                     # (E6.3)
    var = sGr**2 + fit.cov[1, 1] + ds**2 * fit.cov[0, 0] + 2 * ds * fit.cov[0, 1]
    sds = np.sqrt(var) / abs(a)                                            # (E6.6)
    dx = (d_ref - ds) / wedge.gradient                                     # (E6.4)
    k = d_ref / ds                                                         # (E6.5)
    in_range = fit.d.min() <= ds <= fit.d.max()
    return Calibration(Gr, sGr, ds, sds, d_ref, dx, k, in_range, G_refs)


def thickness_sets(x, wedge: Wedge, cal: Calibration | None, modes) -> dict:
    """補正前・補正後の膜厚の組（§6.6）。値は (d, d_err) の配列の組。"""
    d_nom = d_wedge(x, wedge)
    out = {"nom": (d_nom, np.zeros_like(d_nom))}
    if cal is None:
        return out
    if "shift" in modes:
        d = d_wedge(x, wedge, cal.dx)
        out["shift"] = (d, np.where(d > 0, cal.sd_star, 0.0))
    if "scale" in modes:
        d = cal.k * d_nom
        out["scale"] = (d, d * cal.sd_star / cal.d_star)
    return out
