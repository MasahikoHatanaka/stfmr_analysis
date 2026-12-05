"""共鳴条件とダンピング（仕様書 §4, (E4.1), (E4.2)）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from uncertainties import correlated_values, ufloat
from uncertainties import umath

from .constants import mu_0


def kittel_f(H, Meff, gamma):
    """(E4.1): f = (γμ0/2π) sqrt(H (H + M_eff))"""
    return gamma * mu_0 / (2 * np.pi) * np.sqrt(H * (H + Meff))


def kittel_H(f, Meff, gamma):
    """(E4.1) を H について解いたもの。"""
    w = 2 * np.pi * f / (gamma * mu_0)
    return -Meff / 2 + np.sqrt(Meff**2 / 4 + w**2)


@dataclass
class KittelFit:
    Meff: object  # ufloat [A/m]
    gamma: float
    f: np.ndarray
    H: np.ndarray
    sH: np.ndarray


def fit_kittel(f, H, sH, gamma: float) -> KittelFit:
    """γ を固定して M_eff だけをフィットする（§4.1）。誤差は H 側に与える。"""
    f, H, sH = map(np.asarray, (f, H, sH))
    p, c = curve_fit(lambda f, M: kittel_H(f, M, gamma), f, H, p0=[7e5],
                     sigma=sH, absolute_sigma=False)
    return KittelFit(ufloat(p[0], np.sqrt(c[0, 0])), gamma, f, H, sH)


@dataclass
class LinewidthFit:
    """(E4.2): Δ = Δ0 + (2π/(γμ0)) α f"""

    alpha: object   # ufloat
    Delta0: object  # ufloat [A/m]
    gamma: float
    f: np.ndarray
    D: np.ndarray
    sD: np.ndarray

    @property
    def alpha_positive(self) -> bool:
        return self.alpha.n > 0

    @property
    def delta0_nonnegative(self) -> bool:
        """Δ0 ≥ 0 を 2σ 以内で満たすか（§4.2）。"""
        return self.Delta0.n + 2 * self.Delta0.s >= 0


def fit_linewidth(f, D, sD, gamma: float) -> LinewidthFit:
    """制約なしで直線フィットする（§4.2: 下限は課さない）。"""
    f, D, sD = map(np.asarray, (f, D, sD))
    k = 2 * np.pi / (gamma * mu_0)
    p, c = curve_fit(lambda f, a, D0: D0 + k * a * f, f, D, p0=[0.01, 0.0], sigma=sD)
    a, D0 = correlated_values(p, c)
    return LinewidthFit(a, D0, gamma, f, D, sD)


def kittel_factor(H, Meff):
    """sqrt(H (H + M_eff)) / (2H + M_eff)。(E3.3) の γμ0 / (2π df/dH) の半分にあたる。"""
    root = umath.sqrt(H * (H + Meff)) if hasattr(H, "s") or hasattr(Meff, "s") else np.sqrt(H * (H + Meff))
    return root / (2 * H + Meff)
