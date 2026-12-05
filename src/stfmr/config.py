"""設定ファイル（config/analysis.yaml）とマニフェスト（config/manifest.yaml）の読み込み。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Material:
    """FM の磁化パラメータ（§2.5）。"""

    name: str
    Ms: float
    t_dead: float
    gamma_over_2pi: float
    Ms_source: str = ""
    t_dead_source: str = ""
    gamma_source: str = ""

    @property
    def gamma(self) -> float:
        """磁気回転比 γ [rad s^-1 T^-1]。"""
        return 2 * np.pi * self.gamma_over_2pi


@dataclass(frozen=True)
class Stack:
    """積層（§2.1）。"""

    key: str
    material: Material
    t_FM: float
    d_Ti: float
    d_ref: float

    @property
    def t_eff(self) -> float:
        """FM の実効膜厚 t = t_nom - t_dead（§2.5）。"""
        return self.t_FM - self.material.t_dead


@dataclass(frozen=True)
class Layout:
    """バーの配置と寸法（§2.2）。"""

    x1: float
    pitch: float
    bar_width: float
    bar_length: float


@dataclass(frozen=True)
class Wedge:
    """傾斜シャッターの設計値（§6.1）。"""

    rate: float
    shutter_speed: float
    start_position: float
    duration: float

    @property
    def gradient(self) -> float:
        """傾斜部分の膜厚勾配 g_x = r / v [m/m]。"""
        return self.rate / self.shutter_speed


@dataclass(frozen=True)
class AnalysisConfig:
    stacks: dict[str, Stack]
    layout: Layout
    wedge: Wedge
    calibration_modes: tuple[str, ...]
    fit_bars: tuple[int, int]
    min_abs_field_mT: float
    window_in_linewidths: float
    sign_factor: int | None
    sign_reference_file: str | None
    raw: dict = field(repr=False, default_factory=dict)


def load_config(path: str | Path) -> AnalysisConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    mats = {}
    for name, m in raw["materials"]["FM"].items():
        mats[name] = Material(
            name=name,
            Ms=float(m["Ms"]),
            t_dead=float(m.get("t_dead", 0.0)),
            gamma_over_2pi=float(m["gamma_over_2pi"]),
            Ms_source=m.get("Ms_source") or "",
            t_dead_source=m.get("t_dead_source") or "",
            gamma_source=m.get("gamma_source") or "",
        )
    stacks = {}
    for key, s in raw["stacks"].items():
        stacks[key] = Stack(
            key=key,
            material=mats[s.get("FM", raw["materials"]["default_FM"])],
            t_FM=float(s["t_FM"]),
            d_Ti=float(s.get("d_Ti", 0.0)),
            d_ref=float(raw["reference"][key]["d_ref"]),
        )
    lay = raw["layout"]
    wed = raw["wedge"]
    cal = raw["calibration"]
    ls = raw["lineshape"]
    tq = raw.get("torque", {})
    s = tq.get("sign_factor")
    return AnalysisConfig(
        stacks=stacks,
        layout=Layout(float(lay["x1"]), float(lay["pitch"]), float(lay["bar_width"]), float(lay["bar_length"])),
        wedge=Wedge(float(wed["rate"]), float(wed["shutter_speed"]), float(wed["start_position"]), float(wed["duration"])),
        calibration_modes=tuple(cal["modes"]),
        fit_bars=(int(cal["fit_bars"][0]), int(cal["fit_bars"][1])),
        min_abs_field_mT=float(ls["min_abs_field_mT"]),
        window_in_linewidths=float(ls["window_in_linewidths"]),
        sign_factor=None if s is None else int(s),
        sign_reference_file=tq.get("sign_reference_file"),
        raw=raw,
    )


def load_manifest(path: str | Path) -> tuple[dict, Path]:
    """マニフェストを読み、(内容, data_root の絶対パス) を返す。

    data_root がマニフェストからの相対パスなら、リポジトリの直下（config/ の 1 つ上）を基準にする。
    """
    path = Path(path).resolve()
    man = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = Path(man["data_root"])
    if not root.is_absolute():
        root = (path.parent.parent / root).resolve()
    return man, root
