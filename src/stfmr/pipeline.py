"""解析の流れ（仕様書 §5〜§7 を順に実行する）。

1. 4 端子抵抗 → HM 抵抗率と膜厚補正（§2.3, §6）
2. バーごとに: ラインシェイプ (E3.1) → Kittel (E4.1)・線幅 (E4.2) → AMR・ジュール加熱 (E5.1–E5.5)
   → H_DL (E5.6), H_A (E5.11), E (E5.7), ξ^E (E5.8)
3. 膜厚の組（nom / shift / scale）ごとに: ξ_DL (E5.9) とスピン拡散モデル (E5.12)
4. 1 測定点での周波数・パワー・角度依存（§7）
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from . import angular, calibration as cal, lineshape, resonance, thickness, torque
from .config import AnalysisConfig, Stack
from .constants import mu_0
from .io import read_measurement

SETS = ("nom", "shift", "scale")


# ====================================================================== results

@dataclass
class BarResult:
    stack: str
    n: int
    spectra: list
    kittel: resonance.KittelFit | None = None
    linewidth: resonance.LinewidthFit | None = None
    amr: cal.AMRFit | None = None
    jhdc: cal.JHDCFit | None = None
    jhrf: cal.JHRFFit | None = None
    R4T: object = None
    torque_spectrum: lineshape.SpectrumFit | None = None
    I_rf: object = None
    E: object = None
    H_DL: object = None
    H_A: object = None
    xiE: object = None
    xi: dict = field(default_factory=dict)   # 膜厚の組 → ξ_DL
    d: dict = field(default_factory=dict)    # 膜厚の組 → (d, d_err)
    missing: list = field(default_factory=list)

    @property
    def has_torque(self) -> bool:
        return self.xiE is not None


@dataclass
class StackResult:
    stack: Stack
    bars4t: np.ndarray            # 4 端子抵抗を測ったバーの番号
    R4T: dict                     # n → ufloat
    x: np.ndarray                 # bars4t の位置
    G_refs: np.ndarray
    cond_nom: thickness.ConductanceFit
    calib: thickness.Calibration
    dsets: dict                   # 膜厚の組 → (d, d_err)（bars4t の順）
    cond: dict                    # 膜厚の組 → ConductanceFit
    rho: dict                     # 膜厚の組 → ufloat
    bars: dict                    # n → BarResult
    diffusion: dict = field(default_factory=dict)  # 膜厚の組 → DiffusionFit

    def d_of(self, kappa: str, n: int):
        i = int(np.where(self.bars4t == n)[0][0])
        d, s = self.dsets[kappa]
        return d[i], s[i]


@dataclass
class DependenceResult:
    stack: str
    n: int
    freq: list
    power: list
    angle: list
    kittel: resonance.KittelFit
    linewidth: resonance.LinewidthFit
    amr: cal.AMRFit
    jhdc: cal.JHDCFit
    jhrf: cal.JHRFFit
    amr_a: cal.AMRFit
    jhdc_a: cal.JHDCFit
    jhrf_a: cal.JHRFFit
    power_rows: list
    power_exponent: dict
    ang_S: angular.AngularFit
    ang_A: angular.AngularFit
    I_rf_angle: object
    H_DL_angle: object
    H_A_angle: object


@dataclass
class Results:
    config: AnalysisConfig
    stacks: dict
    dependence: DependenceResult | None
    checks: list
    fit_failures: list


# ====================================================================== helpers

def _sign(cfg: AnalysisConfig) -> int:
    return 1 if cfg.sign_factor is None else cfg.sign_factor


def _fit_spectra(paths, root, cfg, failures):
    out = []
    for p in paths:
        try:
            out.append(lineshape.fit_spectrum(read_measurement(root / p), cfg.min_abs_field_mT,
                                              cfg.window_in_linewidths))
        except Exception as exc:
            failures.append((p, str(exc)))
    return out


def _resonance(spectra, gamma):
    if len({round(s.f) for s in spectra}) < 2:
        return None, None
    f = np.array([s.f for s in spectra])
    H = np.array([s.H_FMR.n for s in spectra]); sH = np.array([s.H_FMR.s for s in spectra])
    D = np.array([s.Delta.n for s in spectra]); sD = np.array([s.Delta.s for s in spectra])
    return resonance.fit_kittel(f, H, sH, gamma), resonance.fit_linewidth(f, D, sD, gamma)


def _torque_from_spectrum(sp, Meff, amr, jhdc, jhrf):
    """1 つのスペクトルから I_rf, H_DL, H_A を求める（§5.3〜§5.8）。正磁場側の角度で評価する。"""
    I_rf = cal.rf_current(jhdc, jhrf, sp.P)
    phi = sp.angle_deg
    dRdphi = amr.dR_dphi(phi)
    cosphi = math.cos(math.radians(phi - amr.phi0_deg.n))
    hdl = torque.H_DL(sp.VS_odd, sp.Delta, sp.H_FMR, Meff, dRdphi, I_rf, cosphi)
    ha = torque.H_A(sp.VA_odd, sp.Delta, sp.H_FMR, Meff, dRdphi, I_rf, cosphi)
    return I_rf, hdl, ha


# ====================================================================== stacks

def analyse_stack(key: str, man: dict, root, cfg: AnalysisConfig, failures, checks) -> StackResult:
    st = cfg.stacks[key]
    ms = man["stacks"][key]
    mat = st.material

    # --- 4 端子抵抗と膜厚（§2.3, §6）
    bars4t = np.array(sorted(int(k) for k in ms["four_terminal"]))
    R4T = {n: cal.four_terminal_resistance(read_measurement(root / ms["four_terminal"][n])) for n in bars4t}
    G = np.array([1 / R4T[n].n for n in bars4t])
    x = thickness.bar_position(bars4t, cfg.layout)
    d_nom = thickness.d_wedge(x, cfg.wedge)
    cond_nom = thickness.fit_conductance(bars4t, d_nom, G, cfg.fit_bars)
    G_refs = np.array([1 / cal.four_terminal_resistance(read_measurement(root / p)).n for p in ms["reference"]])
    calib = thickness.calibrate(cond_nom, G_refs, st.d_ref, cfg.wedge)
    dsets = thickness.thickness_sets(x, cfg.wedge, calib, cfg.calibration_modes)
    cond = {k: thickness.fit_conductance(bars4t, d, G, cfg.fit_bars) for k, (d, _) in dsets.items()}
    rho = {k: c.rho(cfg.layout) for k, c in cond.items()}
    checks.append(("膜厚校正", key, "d* がフィット範囲内", f"{calib.d_star*1e9:.3f} nm", calib.in_range, ""))
    for k, (d, _) in dsets.items():
        checks.append(("膜厚", key, f"単調非減少 ({k})", "", bool(np.all(np.diff(d) >= 0)), ""))

    # --- バーごと（§5）
    bars = {}
    for n_key, files in ms["bars"].items():
        n = int(n_key)
        br = BarResult(key, n, _fit_spectra(files.get("stfmr") or [], root, cfg, failures))
        br.kittel, br.linewidth = _resonance(br.spectra, mat.gamma)
        for kind in ("amr", "jhdc", "jhrf"):
            if not files.get(kind):
                br.missing.append(kind)
        if br.linewidth is not None:
            checks.append(("線幅", f"{key} bar{n}", "alpha > 0", f"{br.linewidth.alpha.n:.4g}", br.linewidth.alpha_positive, ""))
            checks.append(("線幅", f"{key} bar{n}", "Delta0 >= 0 (2σ)", f"{br.linewidth.Delta0.n*mu_0*1e3:.3f} mT",
                           br.linewidth.delta0_nonnegative, ""))
            checks.append(("磁化", f"{key} bar{n}", "Meff <= Ms", f"{br.kittel.Meff.n/mat.Ms:.3f}", br.kittel.Meff.n <= mat.Ms, "Meff/Ms"))
        checks.append(("ファイル", f"{key} bar{n}", "絶対値法に必要なファイル", ",".join(br.missing) or "-", not br.missing, ""))
        if n in R4T:
            br.R4T = R4T[n]
        if br.missing or br.kittel is None or br.R4T is None:
            bars[n] = br
            continue
        br.amr = cal.fit_amr(read_measurement(root / files["amr"]))
        br.jhdc = cal.fit_jhdc(read_measurement(root / files["jhdc"]))
        br.jhrf = cal.fit_jhrf(read_measurement(root / files["jhrf"]))
        cand = [s for s in br.spectra if abs(s.f - br.jhrf.f) < 1e6]
        if not cand:
            br.missing.append(f"{br.jhrf.f/1e9:g} GHz の ST-FMR")
            bars[n] = br
            continue
        sp = br.torque_spectrum = cand[0]
        br.I_rf, hdl, br.H_A = _torque_from_spectrum(sp, br.kittel.Meff, br.amr, br.jhdc, br.jhrf)
        br.H_DL = _sign(cfg) * hdl
        br.E = torque.electric_field(br.I_rf, br.R4T, cfg.layout.bar_length)
        br.xiE = torque.xi_E(br.H_DL, mat.Ms, st.t_eff, br.E)
        i = int(np.where(bars4t == n)[0][0])
        for k in dsets:
            d, sd = dsets[k][0][i], dsets[k][1][i]
            br.d[k] = (d, sd)
            if d > 0:
                br.xi[k] = torque.xi_DL(br.xiE, rho[k])
        bars[n] = br

    res = StackResult(st, bars4t, R4T, x, G_refs, cond_nom, calib, dsets, cond, rho, bars)
    for k in dsets:
        pts = [(b.d[k][0], b.xi[k]) for b in bars.values() if k in b.xi]
        if pts:
            res.diffusion[k] = torque.fit_diffusion([p[0] for p in pts], [p[1].n for p in pts], [p[1].s for p in pts])
    return res


# ====================================================================== dependence (§7)

def analyse_dependence(man: dict, root, cfg: AnalysisConfig, failures, checks) -> DependenceResult:
    dep = man["dependence"]
    st = cfg.stacks[dep["stack"]]
    gamma = st.material.gamma
    freq = sorted(_fit_spectra(dep["frequency"], root, cfg, failures), key=lambda s: s.f)
    power = sorted(_fit_spectra(dep["power"], root, cfg, failures), key=lambda s: s.P)
    angle = sorted(_fit_spectra(dep["angle"], root, cfg, failures), key=lambda s: s.angle_deg)
    kit, lw = _resonance(freq, gamma)
    c, ca = dep["calibration"], dep["angle_calibration"]
    amr, jhdc, jhrf = (cal.fit_amr(read_measurement(root / c["amr"])), cal.fit_jhdc(read_measurement(root / c["jhdc"])),
                       cal.fit_jhrf(read_measurement(root / c["jhrf"])))
    amr_a, jhdc_a, jhrf_a = (cal.fit_amr(read_measurement(root / ca["amr"])), cal.fit_jhdc(read_measurement(root / ca["jhdc"])),
                             cal.fit_jhrf(read_measurement(root / ca["jhrf"])))

    # パワー依存（§7.2）
    rows = []
    for sp in power:
        I_rf, hdl, ha = _torque_from_spectrum(sp, kit.Meff, amr, jhdc, jhrf)
        rows.append(dict(P=sp.P, I_rf=I_rf, VS=sp.VS_odd, VA=sp.VA_odd, H_DL=_sign(cfg) * hdl, H_A=ha,
                         H_FMR=sp.H_FMR, Delta=sp.Delta))
    expo = {}
    for name in ("VS", "VA"):
        P = np.array([r["P"] for r in rows]); V = np.array([abs(r[name].n) for r in rows])
        (nexp, lnA), cov = np.polyfit(np.log(P), np.log(V), 1, cov=True)
        expo[name] = (nexp, math.sqrt(cov[0, 0]))
        checks.append(("パワー依存", f"{dep['stack']} bar{dep['sample_id']}", f"{name} ∝ P^n", f"n = {nexp:.3f}",
                       abs(nexp - 1) <= 0.1, ""))

    # 角度依存（§7.3）
    I_rf_a = cal.rf_current(jhdc_a, jhrf_a, angle[0].P)
    aS, aA = angular.fit_angular(angle, kit.Meff, I_rf_a, amr_a.phi0_deg)
    hdl_a = _sign(cfg) * (-aS.coef[0] / amr_a.dR)
    ha_a = -aA.coef[0] / amr_a.dR
    return DependenceResult(dep["stack"], int(dep["sample_id"]), freq, power, angle, kit, lw, amr, jhdc, jhrf,
                            amr_a, jhdc_a, jhrf_a, rows, expo, aS, aA, I_rf_a, hdl_a, ha_a)


# ====================================================================== run

def run(man: dict, root, cfg: AnalysisConfig) -> Results:
    failures, checks = [], []
    stacks = {k: analyse_stack(k, man, root, cfg, failures, checks) for k in man["stacks"]}
    dep = analyse_dependence(man, root, cfg, failures, checks) if man.get("dependence") else None
    for name, m in {k: s.material for k, s in cfg.stacks.items()}.items():
        checks.append(("設定", name, "Ms の出典", m.Ms_source or "(空)", bool(m.Ms_source), ""))
        checks.append(("設定", name, "γ の出典", m.gamma_source or "(空)", bool(m.gamma_source), ""))
    checks.append(("設定", "-", "符号因子 s", str(cfg.sign_factor), cfg.sign_factor is not None,
                   "未設定の間は符号未確定"))
    for p, msg in failures:
        checks.append(("フィット", p, "ラインシェイプのフィット", msg, False, ""))
    return Results(cfg, stacks, dep, checks, failures)
