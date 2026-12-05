"""数値の出力（CSV）。値と誤差は `<名前>` と `<名前>_err` の 2 列にする。"""

from __future__ import annotations

import csv
from pathlib import Path

from .constants import mu_0
from .pipeline import SETS, Results


def _v(u, scale=1.0):
    if u is None:
        return ("", "")
    if hasattr(u, "n"):
        return (u.n * scale, u.s * scale)
    return (u * scale, "")


def _write(path: Path, header: list[str], rows: list[list]):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_tables(res: Results, out: Path):
    mT = 1e3 * mu_0  # A/m → mT
    # --- 膜厚表（§2.2）
    rows = []
    for key, sr in res.stacks.items():
        for i, n in enumerate(sr.bars4t):
            br = sr.bars.get(int(n))
            amr = br.amr if br else None
            row = [key, int(n), sr.x[i] * 1e3]
            for k in SETS:
                if k in sr.dsets:
                    row += [sr.dsets[k][0][i] * 1e9, sr.dsets[k][1][i] * 1e9]
                else:
                    row += ["", ""]
            row += [*_v(sr.R4T[int(n)]), *_v(amr.R_perp if amr else None), *_v(amr.dR if amr else None)]
            rows.append(row)
    _write(out / "thickness_table.csv",
           ["stack", "sample_id", "x_mm", "d_nom_nm", "d_nom_err_nm", "d_shift_nm", "d_shift_err_nm",
            "d_scale_nm", "d_scale_err_nm", "R_4T_Ohm", "R_4T_err", "R_2T_Rperp_Ohm", "R_2T_err", "dR_AMR_Ohm", "dR_AMR_err"],
           rows)

    # --- 膜厚校正（§6）
    rows = []
    for key, sr in res.stacks.items():
        c = sr.calib
        row = [key, sr.cond_nom.G0 * 1e3, sr.cond_nom.a * 1e3 * 1e-9, c.G_ref * 1e3, c.sG_ref * 1e3,
               c.d_star * 1e9, c.sd_star * 1e9, c.d_ref * 1e9, c.dx * 1e3, c.k, c.in_range]
        for k in SETS:
            row += [*_v(sr.rho.get(k), 1e8)]
        rows.append(row)
    _write(out / "thickness_calibration.csv",
           ["stack", "G0_mS", "slope_mS_per_nm", "G_ref_mS", "G_ref_err_mS", "d_star_nm", "d_star_err_nm",
            "d_ref_nm", "shift_dx_mm", "scale_k", "d_star_in_range",
            "rho_nom_uOhmcm", "rho_nom_err", "rho_shift_uOhmcm", "rho_shift_err", "rho_scale_uOhmcm", "rho_scale_err"],
           rows)

    # --- バーごとの中間パラメータと結果（§5）
    for key, sr in res.stacks.items():
        rows = []
        for n, br in sorted(sr.bars.items()):
            sp = br.torque_spectrum
            row = [n, ";".join(br.missing)]
            for k in SETS:
                row += [br.d[k][0] * 1e9 if k in br.d else ""]
            row += [*_v(br.kittel.Meff if br.kittel else None, mT),
                    *_v(br.linewidth.alpha if br.linewidth else None),
                    *_v(br.linewidth.Delta0 if br.linewidth else None, mT),
                    *_v(sp.H_FMR if sp else None, mT), *_v(sp.Delta if sp else None, mT),
                    *_v(br.amr.R_perp if br.amr else None), *_v(br.amr.dR if br.amr else None),
                    *_v(br.amr.phi0_deg if br.amr else None),
                    *_v(br.jhdc.beta if br.jhdc else None), *_v(br.jhrf.kappa if br.jhrf else None),
                    *_v(br.I_rf, 1e3), *_v(br.R4T), *_v(br.E, 1e-3),
                    *_v(sp.VS_odd if sp else None, 1e6), *_v(sp.VS_even if sp else None, 1e6),
                    *_v(sp.VA_odd if sp else None, 1e6),
                    *_v(br.H_DL, mT * 1e3), *_v(br.H_A, mT * 1e3), *_v(br.xiE, 1e-5)]
            for k in SETS:
                row += [*_v(br.xi.get(k))]
            rows.append(row)
        hdr = ["sample_id", "missing", "d_nom_nm", "d_shift_nm", "d_scale_nm",
               "mu0Meff_mT", "err", "alpha", "err", "mu0Delta0_mT", "err",
               "mu0H_FMR_mT", "err", "mu0Delta_mT", "err", "R_perp_Ohm", "err", "dR_AMR_Ohm", "err",
               "phi0_deg", "err", "beta_Ohm_per_A2", "err", "kappa_Ohm_per_W", "err",
               "I_rf_mA", "err", "R_4T_Ohm", "err", "E_kV_per_m", "err",
               "VS_odd_uV", "err", "VS_even_uV", "err", "VA_odd_uV", "err",
               "mu0H_DL_uT", "err", "mu0H_A_uT", "err", "xiE_1e5_per_Ohm_m", "err",
               "xi_DL_nom", "err", "xi_DL_shift", "err", "xi_DL_scale", "err"]
        _write(out / f"bars_{key.replace('/', '-')}.csv", hdr, rows)

    # --- スピン拡散モデル（E5.12）
    rows = []
    for key, sr in res.stacks.items():
        for k, f in sr.diffusion.items():
            rows.append([key, k, f.ok, *_v(f.xi_inf), *_v(f.lam, 1e9), f.message])
    _write(out / "diffusion_fit.csv", ["stack", "thickness_set", "ok", "xi_inf", "err", "lambda_s_nm", "err", "message"], rows)

    # --- ラインシェイプ（E3.1）
    rows = []
    for key, sr in res.stacks.items():
        for n, br in sorted(sr.bars.items()):
            for sp in br.spectra:
                for b in (sp.pos, sp.neg):
                    rows.append([key, n, Path(sp.path).name, sp.f / 1e9, sp.P * 1e3, sp.angle_deg, b.sign,
                                 *_v(b.VS, 1e6), *_v(b.VA, 1e6), *_v(b.H0, mT), *_v(b.D, mT)])
    if res.dependence:
        dp = res.dependence
        for grp, sps in (("frequency", dp.freq), ("power", dp.power), ("angle", dp.angle)):
            for sp in sps:
                for b in (sp.pos, sp.neg):
                    rows.append([dp.stack + f" ({grp})", dp.n, Path(sp.path).name, sp.f / 1e9, sp.P * 1e3,
                                 sp.angle_deg, b.sign, *_v(b.VS, 1e6), *_v(b.VA, 1e6), *_v(b.H0, mT), *_v(b.D, mT)])
    _write(out / "lineshape_fits.csv",
           ["stack", "sample_id", "file", "f_GHz", "P_mW", "angle_deg", "field_sign",
            "VS_uV", "err", "VA_uV", "err", "mu0H_FMR_mT", "err", "mu0Delta_mT", "err"], rows)

    # --- 1 測定点（§7）
    if res.dependence:
        dp = res.dependence
        _write(out / "dependence_power.csv",
               ["P_mW", "I_rf_mA", "err", "VS_odd_uV", "err", "VA_odd_uV", "err", "mu0H_DL_uT", "err",
                "mu0H_A_uT", "err", "mu0H_FMR_mT", "err", "mu0Delta_mT", "err"],
               [[r["P"] * 1e3, *_v(r["I_rf"], 1e3), *_v(r["VS"], 1e6), *_v(r["VA"], 1e6), *_v(r["H_DL"], mT * 1e3),
                 *_v(r["H_A"], mT * 1e3), *_v(r["H_FMR"], mT), *_v(r["Delta"], mT)] for r in dp.power_rows])
        rows = [["S", *[x for c in dp.ang_S.coef for x in _v(c)]], ["A", *[x for c in dp.ang_A.coef for x in _v(c)]]]
        _write(out / "dependence_angle_coefficients.csv",
               ["component", "c_y", "err", "c_x", "err", "c_z", "err"], rows)
        _write(out / "dependence_summary.csv", ["quantity", "value", "err", "unit"], [
            ["mu0Meff", *_v(dp.kittel.Meff, mT), "mT"], ["alpha", *_v(dp.linewidth.alpha), ""],
            ["mu0Delta0", *_v(dp.linewidth.Delta0, mT), "mT"],
            ["power exponent VS", *dp.power_exponent["VS"], ""], ["power exponent VA", *dp.power_exponent["VA"], ""],
            ["I_rf (angle set)", *_v(dp.I_rf_angle, 1e3), "mA"],
            ["mu0H_DL from S_y", *_v(dp.H_DL_angle, mT * 1e3), "uT"],
            ["mu0H_A from A_y", *_v(dp.H_A_angle, mT * 1e3), "uT"]])

    # --- チェック（§8）
    _write(out / "checks.csv", ["category", "target", "check", "value", "ok", "note"],
           [list(c) for c in res.checks])
