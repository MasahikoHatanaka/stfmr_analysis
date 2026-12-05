"""コマンドラインの入口。

    python -m stfmr run [--config config/analysis.yaml] [--manifest config/manifest.yaml] [--out output] [--yes]

1. 実行前のファイル検査（§10.1）: マニフェストのファイルが欠けている・空ならエラーで止める。
   マニフェストにないファイルがあれば一覧を表示し、続けるかを尋ねる（--yes で確認を省略）。
2. 解析（pipeline.run）
3. 数値（CSV）とグラフ（figures/）を output/stfmr_analisis_YYYYMMDD/ に保存する。
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

from . import io, pipeline, plots, report
from .config import load_config, load_manifest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stfmr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="解析を実行する")
    r.add_argument("--config", default="config/analysis.yaml")
    r.add_argument("--manifest", default="config/manifest.yaml")
    r.add_argument("--out", default="output")
    r.add_argument("--yes", action="store_true", help="マニフェストにないファイルがあっても確認せずに続ける")
    r.add_argument("--no-spectra", action="store_true", help="A1（スペクトルごとの図）を出力しない")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    man, root = load_manifest(a.manifest)

    # --- 実行前のファイル検査（§10.1）
    chk = io.check_files(man, root)
    if not chk.ok:
        for f in chk.missing:
            print(f"[エラー] マニフェストのファイルが存在しない: {f}")
        for f in chk.empty:
            print(f"[エラー] マニフェストのファイルが空（ヘッダのみ）: {f}")
        return 1
    if chk.unlisted:
        print(io.format_unlisted(chk.unlisted))
        if not a.yes:
            ans = input("これらのファイルは使わずに続けますか？ [y/N] ").strip().lower()
            if ans != "y":
                print("中止しました。")
                return 1

    out = Path(a.out) / f"stfmr_analisis_{dt.date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "unlisted_files.txt").write_text(io.format_unlisted(chk.unlisted) + "\n", encoding="utf-8")
    shutil.copy(a.config, out / "config_used.yaml")
    shutil.copy(a.manifest, out / "manifest_used.yaml")

    print(f"data_root: {root}")
    res = pipeline.run(man, root, cfg)
    report.write_tables(res, out)
    plots.plot_all(res, out / "figures", spectra=not a.no_spectra)

    bad = [c for c in res.checks if not c[4]]
    print(f"出力: {out}")
    print(f"チェック: {len(res.checks)} 項目中 {len(bad)} 項目が要注意（checks.csv）")
    for c in bad:
        print(f"  - [{c[0]}] {c[1]}: {c[2]} = {c[3]} {c[5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
