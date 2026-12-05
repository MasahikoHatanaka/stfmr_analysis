"""物理定数（scipy.constants から取得する。数値を直接書かない）。"""

from scipy.constants import e, hbar, mu_0, physical_constants

MU_B = physical_constants["Bohr magneton"][0]

__all__ = ["e", "hbar", "mu_0", "MU_B"]
