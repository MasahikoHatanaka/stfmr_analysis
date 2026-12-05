"""グラフの出力（仕様書 §10.3）。ファイル名は図の番号（A1, B1, …）で始まる。

軸ラベルは英語（実行環境に日本語フォントがない場合でも文字化けしないため）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import lineshape as ls
from .constants import mu_0
from .pipeline import SETS, Results
from .resonance import kittel_H
from .torque import sech_model

mT = 1e3 * mu_0                    # A/m → mT
STACK_STYLE = {"HM/FM": dict(color="C0", label="Py/Hf (2-layer)"),
               "Ti/HM/FM": dict(color="C3", label="Py/Hf/Ti (3-layer)")}
SET_STYLE = {"nom": dict(marker="o", ls="-", label="nominal"),
             "shift": dict(marker="s", ls="--", label="shift-corrected"),
             "scale": dict(marker="^", ls=":", label="scale-corrected")}
SET_TITLE = {"nom": "nominal thickness", "shift": "shift-corrected thickness", "scale": "scale-corrected thickness"}


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _nv(u):
    return (np.nan, np.nan) if u is None else (u.n, u.s) if hasattr(u, "n") else (u, 0.0)


def _tag(stack: str) -> str:
    return stack.replace("/", "-")


def _ascii(name: str) -> str:
    """図のタイトル用（日本語フォントがないため）。"""
    return name.replace("コピー", "copy")


def _n_zero(res: Results, kappa: str) -> str:
    z = [f"{_tag(k)}: {sum(1 for n in sr.bars if n in sr.bars4t and sr.d_of(kappa, n)[0] <= 0)}"
         for k, sr in res.stacks.items()]
    return "bars with d = 0 omitted (" + ", ".join(z) + ")"


# ====================================================================== A: spectra

def plot_spectrum(sp: ls.SpectrumFit, title: str, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", gridspec_kw=dict(height_ratios=[3, 1]))
    for j, br in enumerate((sp.pos, sp.neg)):
        ax, axr = axes[0, j], axes[1, j]
        x = br.H_all * mT
        ax.plot(x, br.V_all * 1e6, ".", ms=2, color="0.6", label="data")
        Hf = np.linspace(br.H.min(), br.H.max(), 800)
        bg = br.V0 + br.V1 * Hf
        ax.plot(Hf * mT, br.curve(Hf) * 1e6, "k-", lw=1.2, label="fit (E3.1)")
        ax.plot(Hf * mT, (br.VS.n * ls.F_S(Hf, br.H0.n, br.D.n) + bg) * 1e6, "C0--", lw=1, label="symmetric + bg")
        ax.plot(Hf * mT, (br.VA.n * ls.F_A(Hf, br.H0.n, br.D.n) + bg) * 1e6, "C3--", lw=1, label="antisymmetric + bg")
        ax.set_xlim(br.H.min() * mT, br.H.max() * mT)
        ax.set_ylabel("V_mix (uV)")
        ax.set_title(f"{'+H' if br.sign > 0 else '-H (vs |H|)'}: V_S={br.VS.n*1e6:.3f}, V_A={br.VA.n*1e6:.3f} uV, "
                     f"mu0H_FMR={br.H0.n*mT:.2f}, mu0Delta={br.D.n*mT:.3f} mT", fontsize=8)
        ax.legend(fontsize=7)
        axr.plot(br.H * mT, (br.V - br.curve(br.H)) * 1e6, ".", ms=2, color="0.3")
        axr.axhline(0, color="k", lw=0.5)
        axr.set_xlabel("|mu0 H| (mT)")
        axr.set_ylabel("resid. (uV)")
    fig.suptitle(title, fontsize=9)
    _save(fig, path)


# ====================================================================== B: per bar

def plot_kittel(kit, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.errorbar(kit.f / 1e9, kit.H * mT, kit.sH * mT, fmt="o", color="k")
    f = np.linspace(0.8 * kit.f.min(), 1.05 * kit.f.max(), 200)
    ax.plot(f / 1e9, kittel_H(f, kit.Meff.n, kit.gamma) * mT, "C0-",
            label=f"Kittel (E4.1), gamma/2pi={kit.gamma/2/np.pi/1e9:.2f} GHz/T fixed\nmu0Meff = {kit.Meff.n*mT:.1f} ± {kit.Meff.s*mT:.1f} mT")
    ax.set_xlabel("f (GHz)"); ax.set_ylabel("mu0 H_FMR (mT)"); ax.legend(fontsize=7); ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_linewidth(lw, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.errorbar(lw.f / 1e9, lw.D * mT, lw.sD * mT, fmt="o", color="k")
    f = np.linspace(0, 1.05 * lw.f.max(), 200)
    k = 2 * np.pi / (lw.gamma * mu_0)
    ok = "" if (lw.alpha_positive and lw.delta0_nonnegative) else "  [constraint violated]"
    ax.plot(f / 1e9, (lw.Delta0.n + k * lw.alpha.n * f) * mT, "C0-",
            label=f"(E4.2): alpha = {lw.alpha.n:.4g} ± {lw.alpha.s:.2g}\nmu0Delta0 = {lw.Delta0.n*mT:.3f} ± {lw.Delta0.s*mT:.3f} mT{ok}")
    ax.set_xlabel("f (GHz)"); ax.set_ylabel("mu0 Delta (HWHM, mT)"); ax.set_xlim(0); ax.legend(fontsize=7)
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_amr(amr, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(amr.phi, amr.R, "o", color="k", ms=4, label="data")
    p = np.linspace(amr.phi.min(), amr.phi.max(), 400)
    ax.plot(p, amr.R_perp.n + amr.dR.n * np.cos(np.deg2rad(p - amr.phi0_deg.n)) ** 2, "C0-",
            label=f"(E5.4): R_perp = {amr.R_perp.n:.2f} Ohm\ndR_AMR = {amr.dR.n:.3f} Ohm, phi0 = {amr.phi0_deg.n:.2f} deg")
    ax.set_xlabel("stage angle (deg)"); ax.set_ylabel("R (2-terminal, Ohm)"); ax.legend(fontsize=7); ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_jhdc(j, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    pos = j.I > 0
    ax.plot(j.I[pos] * 1e3, j.R[pos], "o", color="C0", label="+I")
    ax.plot(j.I[~pos] * 1e3, j.R[~pos], "s", color="C1", label="-I")
    m = np.abs(j.I).max() * 1.05
    I = np.linspace(-m, m, 400)
    ax.plot(I * 1e3, j.R0.n + j.beta.n * I**2, "k-",
            label=f"(E5.1): R0 + beta I^2\nbeta = {j.beta.n:.4g} ± {j.beta.s:.2g} Ohm/A^2")
    ax.set_xlabel("I_dc (mA)"); ax.set_ylabel("R (Ohm)"); ax.legend(fontsize=7); ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_jhrf(j, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(j.P * 1e3, j.R, "o", color="k", label="data")
    P = np.linspace(0, j.P.max() * 1.05, 100)
    ax.plot(P * 1e3, j.R0.n + j.kappa.n * P, "C0-",
            label=f"(E5.2): R0' + kappa P\nkappa = {j.kappa.n:.4g} ± {j.kappa.s:.2g} Ohm/W ({j.f/1e9:g} GHz)")
    ax.set_xlabel("P (source, mW)"); ax.set_ylabel("R (Ohm)"); ax.legend(fontsize=7); ax.set_title(title, fontsize=9)
    _save(fig, path)


# ====================================================================== C: thickness calibration

def plot_calibration(res: Results, out: Path):
    cfg = res.config
    for key, sr in res.stacks.items():
        tag, c = _tag(key), sr.calib
        # C1
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.linspace(0, cfg.wedge.start_position + cfg.wedge.duration * cfg.wedge.shutter_speed + 1e-3, 500)
        from .thickness import d_wedge
        ax.plot(x * 1e3, d_wedge(x, cfg.wedge) * 1e9, "k-", label="nominal (E6.1)")
        if "shift" in sr.dsets:
            ax.plot(x * 1e3, d_wedge(x, cfg.wedge, c.dx) * 1e9, "C1--", label=f"shift (E6.4), dx = {c.dx*1e3:.2f} mm")
        if "scale" in sr.dsets:
            ax.plot(x * 1e3, c.k * d_wedge(x, cfg.wedge) * 1e9, "C2:", label=f"scale (E6.5), k = {c.k:.3f}")
        for i, n in enumerate(sr.bars4t):
            ax.axvline(sr.x[i] * 1e3, color="0.85", lw=0.6, zorder=0)
        ax.set_xlabel("x (mm)"); ax.set_ylabel("d_Hf (nm)"); ax.legend(fontsize=7)
        ax.set_title(f"C1 thickness profile and bar positions ({STACK_STYLE[key]['label']})", fontsize=9)
        _save(fig, out / f"C1_{tag}_thickness_profile.png")
        # C2
        fig, ax = plt.subplots(figsize=(6, 4))
        d, _ = sr.dsets["nom"]
        G = np.array([1 / sr.R4T[int(n)].n for n in sr.bars4t])
        used = np.isin(sr.bars4t, sr.cond_nom.bars)
        ax.plot(d[used] * 1e9, G[used] * 1e3, "o", color="k", label=f"bars {cfg.fit_bars[0]}-{cfg.fit_bars[1]} (fit)")
        ax.plot(d[~used] * 1e9, G[~used] * 1e3, "o", mfc="none", color="0.5", label="not used")
        for i, n in enumerate(sr.bars4t):
            ax.annotate(str(int(n)), (d[i] * 1e9, G[i] * 1e3), fontsize=6, xytext=(2, 2), textcoords="offset points")
        dd = np.linspace(0, d.max() * 1.05, 100)
        ax.plot(dd * 1e9, (sr.cond_nom.G0 + sr.cond_nom.a * dd) * 1e3, "C0-",
                label=f"(E6.2): rho_Hf(nominal) = {sr.rho['nom'].n*1e8:.1f} uOhm cm")
        ax.axhspan((c.G_ref - c.sG_ref) * 1e3, (c.G_ref + c.sG_ref) * 1e3, color="C2", alpha=0.3)
        ax.axhline(c.G_ref * 1e3, color="C2", label=f"reference ({c.d_ref*1e9:g} nm nominal)")
        ax.axvline(c.d_star * 1e9, color="C2", ls="--", label=f"d* = {c.d_star*1e9:.3f} ± {c.sd_star*1e9:.3f} nm")
        ax.set_xlabel("d_nom (nm)"); ax.set_ylabel("G = 1/R_4T (mS)"); ax.legend(fontsize=7)
        ax.set_title(f"C2 conductance vs nominal thickness ({STACK_STYLE[key]['label']})", fontsize=9)
        _save(fig, out / f"C2_{tag}_conductance.png")
        # C3
        fig, ax = plt.subplots(figsize=(5, 4))
        for k in ("shift", "scale"):
            if k in sr.dsets:
                ax.plot(d * 1e9, sr.dsets[k][0] * 1e9, marker=SET_STYLE[k]["marker"], ls=SET_STYLE[k]["ls"], label=SET_STYLE[k]["label"])
        ax.plot([0, d.max() * 1e9], [0, d.max() * 1e9], "k-", lw=0.5, label="d_cal = d_nom")
        ax.set_xlabel("d_nom (nm)"); ax.set_ylabel("d_cal (nm)"); ax.legend(fontsize=7)
        ax.set_title(f"C3 corrected vs nominal ({STACK_STYLE[key]['label']})", fontsize=9)
        _save(fig, out / f"C3_{tag}_dcal_vs_dnom.png")


# ====================================================================== D, E, G: vs thickness

def _series(res: Results, kappa: str, getter):
    """(stack, d, value, err, label) の組を返す。getter(br, sr, kappa) は [(label, ufloat), ...] を返す。

    その膜厚の組で d = 0 になるバーは除く（§6.1: d = 0 のバーは対象外）。
    """
    out = []
    for key, sr in res.stacks.items():
        pts: dict[str, list] = {}
        for n, br in sorted(sr.bars.items()):
            if n not in sr.bars4t:
                continue
            d = sr.d_of(kappa, n)[0]
            if d <= 0:
                continue
            vals = getter(br, sr, kappa) or []
            for lab, u in vals:
                v, s = _nv(u)
                pts.setdefault(lab, []).append((d, v, s))
        for lab, p in pts.items():
            p = np.array(sorted(p))
            out.append((key, p[:, 0], p[:, 1], p[:, 2], lab))
    return out


def plot_vs_d(res: Results, out: Path, fid: str, title: str, ylabel: str, getter, scale=1.0, note=""):
    sets = [k for k in SETS if k in next(iter(res.stacks.values())).dsets]
    # 別々のパネル
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), sets):
        for key, d, v, s, lab in _series(res, k, getter):
            st = STACK_STYLE[key]
            mk = "o" if lab in ("", "odd") else "s"
            ax.errorbar(d * 1e9, v * scale, s * scale, fmt=mk + "-", color=st["color"], ms=4, capsize=2,
                        mfc=st["color"] if mk == "o" else "none", label=f"{st['label']} {lab}".strip())
        ax.set_xlabel(f"d_Hf ({SET_TITLE[k]}, nm)"); ax.set_title(f"{SET_TITLE[k]}\n{_n_zero(res, k)}", fontsize=8)
        ax.axhline(0, color="k", lw=0.4)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"{fid} {title}{note}", fontsize=10)
    _save(fig, out / f"{fid}_vs_d_separate.png")
    # 重ねた図
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for k in sets:
        for key, d, v, s, lab in _series(res, k, getter):
            st, ss = STACK_STYLE[key], SET_STYLE[k]
            ax.errorbar(d * 1e9, v * scale, s * scale, marker=ss["marker"], ls=ss["ls"], color=st["color"], ms=4,
                        capsize=2, label=f"{st['label']} {lab} / {ss['label']}".replace("  ", " "))
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("d_Hf (nm)"); ax.set_ylabel(ylabel); ax.legend(fontsize=6)
    ax.set_title(f"{fid} {title}{note}", fontsize=9)
    _save(fig, out / f"{fid}_vs_d_overlay.png")


def _ts(br):
    return br.torque_spectrum


def plot_thickness_series(res: Results, out: Path):
    unsigned = "" if res.config.sign_factor is not None else "  [sign not fixed]"
    P = lambda *a, **k: plot_vs_d(res, out, *a, **k)
    P("D1", "effective magnetization", "mu0 M_eff (mT)",
      lambda b, s, k: [("", b.kittel.Meff)] if b.kittel else None, mT)
    P("D2", "Gilbert damping", "alpha", lambda b, s, k: [("", b.linewidth.alpha)] if b.linewidth else None)
    P("D3", "inhomogeneous broadening", "mu0 Delta0 (mT)",
      lambda b, s, k: [("", b.linewidth.Delta0)] if b.linewidth else None, mT)
    P("D4a", "resonance field at the torque frequency", "mu0 H_FMR (mT)",
      lambda b, s, k: [("", _ts(b).H_FMR)] if _ts(b) else None, mT)
    P("D4b", "linewidth at the torque frequency", "mu0 Delta (mT)",
      lambda b, s, k: [("", _ts(b).Delta)] if _ts(b) else None, mT)
    P("D5a", "AMR amplitude", "dR_AMR (Ohm)", lambda b, s, k: [("", b.amr.dR)] if b.amr else None)
    P("D5b", "AMR ratio", "dR_AMR / R_perp (%)", lambda b, s, k: [("", b.amr.dR / b.amr.R_perp)] if b.amr else None, 100)
    P("D6", "RF current amplitude", "I_rf (mA)", lambda b, s, k: [("", b.I_rf)] if b.I_rf is not None else None, 1e3)
    P("D7a", "4-terminal resistance", "R_4T (Ohm)", lambda b, s, k: [("", b.R4T)] if b.R4T is not None else None)
    P("D7b", "electric field amplitude", "E (kV/m)", lambda b, s, k: [("", b.E)] if b.E is not None else None, 1e-3)
    P("D8", "symmetric amplitude: odd / even under field reversal", "V_S (uV)",
      lambda b, s, k: [("odd", _ts(b).VS_odd), ("even", _ts(b).VS_even)] if _ts(b) else None, 1e6)
    P("D9", "damping-like effective field", "mu0 H_DL (uT)",
      lambda b, s, k: [("", b.H_DL)] if b.H_DL is not None else None, mT * 1e3, note=unsigned)
    P("D10", "in-plane field H_Oe + H_FL", "mu0 H_A (uT)",
      lambda b, s, k: [("", b.H_A)] if b.H_A is not None else None, mT * 1e3)
    P("D11", "2-terminal base resistance (AMR R_perp)", "R_perp (Ohm)",
      lambda b, s, k: [("", b.amr.R_perp)] if b.amr else None)
    P("E1", "damping-like efficiency per electric field", "xi_DL^E (10^5 / Ohm m)",
      lambda b, s, k: [("", b.xiE)] if b.xiE is not None else None, 1e-5, note=unsigned)
    P("E2", "damping-like efficiency per HM current density", "xi_DL",
      lambda b, s, k: [("", b.xi[k])] if k in b.xi else None, note=unsigned)
    P("E4", "in-plane field per electric field", "mu0 H_A / E (uT per kV/m)",
      lambda b, s, k: [("", b.H_A / b.E)] if b.H_A is not None else None, mT * 1e3 * 1e3)
    P("G2", "M_eff / M_s (literature)", "M_eff / M_s",
      lambda b, s, k: [("", b.kittel.Meff / s.stack.material.Ms)] if b.kittel else None)
    plot_diffusion(res, out, unsigned)
    plot_rho_table(res, out)


def plot_diffusion(res: Results, out: Path, note: str):
    """E3: ξ_DL とスピン拡散モデル (E5.12)。3 層膜は「モデルの適用範囲外」と表示する。"""
    sets = [k for k in SETS if k in next(iter(res.stacks.values())).dsets]
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), sets):
        for key, sr in res.stacks.items():
            st = STACK_STYLE[key]
            pts = sorted((b.d[k][0], b.xi[k].n, b.xi[k].s) for b in sr.bars.values() if k in b.xi)
            if not pts:
                continue
            d, v, s = map(np.array, zip(*pts))
            ax.errorbar(d * 1e9, v, s, fmt="o", color=st["color"], ms=4, capsize=2, label=st["label"])
            f = sr.diffusion.get(k)
            if f and f.ok:
                dd = np.linspace(0, d.max() * 1.05, 200)
                extra = " [model not applicable]" if key == "Ti/HM/FM" else ""
                ax.plot(dd * 1e9, sech_model(dd, f.xi_inf.n, f.lam.n), "-", color=st["color"],
                        label=f"(E5.12) xi_inf={f.xi_inf.n:.3g}±{f.xi_inf.s:.2g}, lambda_s={f.lam.n*1e9:.2f}±{f.lam.s*1e9:.2f} nm{extra}")
            elif f:
                ax.text(0.02, 0.02, f"{st['label']}: fit failed ({f.message[:40]})", transform=ax.transAxes, fontsize=6)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xlabel(f"d_Hf ({SET_TITLE[k]}, nm)"); ax.set_title(SET_TITLE[k], fontsize=9); ax.legend(fontsize=6)
    np.atleast_1d(axes)[0].set_ylabel("xi_DL")
    fig.suptitle(f"E3 xi_DL with spin-diffusion model (E5.12){note}", fontsize=10)
    _save(fig, out / "E3_xi_DL_diffusion_fit.png")


def plot_rho_table(res: Results, out: Path):
    sets = [k for k in SETS if k in next(iter(res.stacks.values())).dsets]
    cells = [[STACK_STYLE[key]["label"]] + [f"{sr.rho[k].n*1e8:.1f} ± {sr.rho[k].s*1e8:.1f}" for k in sets]
             for key, sr in res.stacks.items()]
    fig, ax = plt.subplots(figsize=(7, 1.6))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=["rho_Hf (uOhm cm)"] + [SET_TITLE[k] for k in sets], loc="center")
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.5)
    ax.set_title("E5 Hf resistivity from G vs d (E2.2)", fontsize=9)
    _save(fig, out / "E5_rho_table.png")


# ====================================================================== G1

def plot_resistance_comparison(res: Results, out: Path):
    fig, axes = plt.subplots(2, len(res.stacks), figsize=(6 * len(res.stacks), 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    for j, (key, sr) in enumerate(res.stacks.items()):
        ax, axd = axes[0, j], axes[1, j]
        n4 = sr.bars4t
        ax.plot(n4, [sr.R4T[int(n)].n for n in n4], "o-", color="k", ms=4, label="R_4T (4-terminal, zero field)")
        nb = [n for n, b in sorted(sr.bars.items()) if b.amr]
        if not nb:
            nb = []
        Rp = [sr.bars[n].amr.R_perp.n for n in nb]
        ax.plot(nb, Rp, "s", color="C1", ms=5, label="R_2T (AMR R_perp, GSG)")
        ax.set_ylabel("R (Ohm)"); ax.legend(fontsize=7); ax.set_title(STACK_STYLE[key]["label"], fontsize=9)
        diff = [sr.bars[n].amr.R_perp.n - sr.R4T[n].n for n in nb if n in sr.R4T]
        dR = [sr.bars[n].amr.dR.n for n in nb if n in sr.R4T]
        nn = [n for n in nb if n in sr.R4T]
        axd.plot(nn, diff, "s-", color="C1", ms=4, label="R_2T - R_4T")
        axd.fill_between(nn, -np.array(dR), 0, color="0.85", label="reference band [-dR_AMR, 0]")
        axd.axhline(0, color="k", lw=0.5)
        axd.set_xlabel("sample_id"); axd.set_ylabel("diff (Ohm)"); axd.legend(fontsize=7)
    fig.suptitle("G1 4-terminal vs 2-terminal resistance", fontsize=10)
    _save(fig, out / "G1_resistance_4T_vs_2T.png")


# ====================================================================== F: dependence

def plot_dependence(res: Results, out: Path):
    dp = res.dependence
    tag = f"{_tag(dp.stack)}_bar{dp.n}"
    plot_kittel(dp.kittel, f"F1 Kittel ({dp.stack} bar {dp.n})", out / f"F1_{tag}_kittel.png")
    plot_linewidth(dp.linewidth, f"F2 linewidth ({dp.stack} bar {dp.n})", out / f"F2_{tag}_linewidth.png")
    rows = dp.power_rows
    P = np.array([r["P"] for r in rows]) * 1e3
    # F3
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, c in (("VS", "C0"), ("VA", "C3")):
        v = np.array([abs(r[name].n) for r in rows]) * 1e6; s = np.array([r[name].s for r in rows]) * 1e6
        n_, sn = dp.power_exponent[name]
        ax.errorbar(P, v, s, fmt="o", color=c, label=f"|{name}_odd|: n = {n_:.3f} ± {sn:.3f}")
        A = np.exp(np.mean(np.log(v) - n_ * np.log(P)))
        ax.plot(P, A * P**n_, "-", color=c, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("P (mW)"); ax.set_ylabel("|V| (uV)"); ax.legend(fontsize=7)
    ax.set_title(f"F3 power dependence ({dp.stack} bar {dp.n})", fontsize=9)
    _save(fig, out / f"F3_{tag}_V_vs_P.png")
    # F4
    fig, ax = plt.subplots(figsize=(5, 4))
    y = [r["H_DL"] / r["I_rf"] for r in rows]
    ax.errorbar(P, [u.n * mT * 1e3 * 1e-3 for u in y], [u.s * mT * 1e3 * 1e-3 for u in y], fmt="o", color="k")
    ax.set_xlabel("P (mW)"); ax.set_ylabel("mu0 H_DL / I_rf (uT/mA)")
    ax.set_title(f"F4 H_DL / I_rf vs P ({dp.stack} bar {dp.n})", fontsize=9)
    _save(fig, out / f"F4_{tag}_HDL_per_Irf_vs_P.png")
    # F5
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    a1.errorbar(P, [r["Delta"].n * mT for r in rows], [r["Delta"].s * mT for r in rows], fmt="o", color="k")
    a1.set_xlabel("P (mW)"); a1.set_ylabel("mu0 Delta (mT)")
    a2.errorbar(P, [r["H_FMR"].n * mT for r in rows], [r["H_FMR"].s * mT for r in rows], fmt="o", color="k")
    a2.set_xlabel("P (mW)"); a2.set_ylabel("mu0 H_FMR (mT)")
    fig.suptitle(f"F5 linewidth and resonance field vs P ({dp.stack} bar {dp.n})", fontsize=9)
    _save(fig, out / f"F5_{tag}_Delta_HFMR_vs_P.png")
    # F6
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    phi = np.linspace(0, 360, 721)
    for row, (fit, name) in enumerate(((dp.ang_S, "S"), (dp.ang_A, "A"))):
        ax = axes[row, 0]
        ax.errorbar(fit.phi_deg % 360, fit.y, fit.sy, fmt="o", color="k", ms=4, label="normalized data (+H: phi, -H: phi+180)")
        ax.plot(phi, fit.curve(phi), "k-", label="fit (E7.1)" if name == "S" else "fit (E7.2)")
        b = np.vstack([np.sin(2 * np.deg2rad(phi)) * np.cos(np.deg2rad(phi)),
                       np.sin(2 * np.deg2rad(phi)) * np.sin(np.deg2rad(phi)), np.sin(2 * np.deg2rad(phi))])
        for i, (lab, c) in enumerate(((f"{name}_y sin2phi cosphi", "C0"), (f"{name}_x sin2phi sinphi", "C2"), (f"{name}_z sin2phi", "C3"))):
            ax.plot(phi, fit.coef[i].n * b[i], "--", color=c, lw=1, label=f"{lab}: {fit.coef[i].n:.3g} ± {fit.coef[i].s:.2g}")
        ax.set_xlabel("phi - phi0 (deg)"); ax.set_ylabel(f"y_{name} (Ohm A/m)"); ax.legend(fontsize=6)
        ax2 = axes[row, 1]
        for sp in dp.angle:
            for br, add, mk in ((sp.pos, 0, "o"), (sp.neg, 180, "s")):
                v = (br.VS if name == "S" else br.VA)
                ax2.errorbar((sp.angle_deg - dp.amr_a.phi0_deg.n + add) % 360, v.n * 1e6, v.s * 1e6, fmt=mk, color="k", ms=3,
                             mfc="k" if add == 0 else "none")
        ax2.set_xlabel("phi - phi0 (deg)"); ax2.set_ylabel(f"V_{name} raw (uV)  (filled: +H, open: -H)")
    fig.suptitle(f"F6 angular dependence ({dp.stack} bar {dp.n}); mu0H_DL(S_y) = {dp.H_DL_angle.n*mT*1e3:.2f} ± "
                 f"{dp.H_DL_angle.s*mT*1e3:.2f} uT, mu0H_A(A_y) = {dp.H_A_angle.n*mT*1e3:.2f} uT", fontsize=9)
    _save(fig, out / f"F6_{tag}_angular.png")
    # F7
    fig, ax = plt.subplots(figsize=(5, 4))
    for sp in dp.angle:
        for br, add, mk in ((sp.pos, 0, "o"), (sp.neg, 180, "s")):
            ax.errorbar((sp.angle_deg - dp.amr_a.phi0_deg.n + add) % 360, br.H0.n * mT, br.H0.s * mT, fmt=mk, color="k",
                        ms=4, mfc="k" if add == 0 else "none")
    ax.set_xlabel("phi - phi0 (deg)"); ax.set_ylabel("mu0 H_FMR (mT)  (filled: +H, open: -H)")
    ax.set_title(f"F7 resonance field vs angle ({dp.stack} bar {dp.n})", fontsize=9)
    _save(fig, out / f"F7_{tag}_HFMR_vs_angle.png")


# ====================================================================== all

def plot_all(res: Results, out: Path, spectra: bool = True):
    out.mkdir(parents=True, exist_ok=True)
    for key, sr in res.stacks.items():
        tag = _tag(key)
        for n, br in sorted(sr.bars.items()):
            t = f"{STACK_STYLE[key]['label']} bar {n}"
            if spectra:
                for sp in br.spectra:
                    plot_spectrum(sp, f"A1 {t}: {_ascii(Path(sp.path).name)}", out / f"A1_{tag}_bar{n:02d}_{sp.f/1e9:g}GHz_{sp.P*1e3:g}mW_{sp.angle_deg:g}deg.png")
            if br.kittel:
                plot_kittel(br.kittel, f"B1 Kittel ({t})", out / f"B1_{tag}_bar{n:02d}_kittel.png")
                plot_linewidth(br.linewidth, f"B2 linewidth ({t})", out / f"B2_{tag}_bar{n:02d}_linewidth.png")
            if br.amr:
                plot_amr(br.amr, f"B3 AMR ({t})", out / f"B3_{tag}_bar{n:02d}_amr.png")
                plot_jhdc(br.jhdc, f"B4 JHDC ({t})", out / f"B4_{tag}_bar{n:02d}_jhdc.png")
                plot_jhrf(br.jhrf, f"B5 JHRF ({t})", out / f"B5_{tag}_bar{n:02d}_jhrf.png")
    plot_calibration(res, out)
    plot_thickness_series(res, out)
    plot_resistance_comparison(res, out)
    if res.dependence:
        dp = res.dependence
        tag = f"{_tag(dp.stack)}_bar{dp.n}"
        if spectra:
            for grp, sps in (("freq", dp.freq), ("power", dp.power), ("angle", dp.angle)):
                for sp in sps:
                    plot_spectrum(sp, f"A1 dependence ({grp}) {dp.stack} bar {dp.n}: {_ascii(Path(sp.path).name)}",
                                  out / f"A1_dep_{grp}_{tag}_{sp.f/1e9:g}GHz_{sp.P*1e3:g}mW_{sp.angle_deg:g}deg.png")
        plot_dependence(res, out)
        plot_amr(dp.amr_a, f"B3 AMR for angle set ({dp.stack} bar {dp.n})", out / f"B3_dep_angle_{tag}_amr.png")
        plot_jhdc(dp.jhdc_a, f"B4 JHDC for angle set ({dp.stack} bar {dp.n})", out / f"B4_dep_angle_{tag}_jhdc.png")
        plot_jhrf(dp.jhrf_a, f"B5 JHRF for angle set ({dp.stack} bar {dp.n})", out / f"B5_dep_angle_{tag}_jhrf.png")
