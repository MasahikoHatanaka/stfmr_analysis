# ST-FMR トルク効率解析

ST-FMR（絶対値法）によるスピン軌道トルク効率の解析コード。

- 物理仕様書: [docs/physics.md](docs/physics.md)
- 解析コードの各関数は、仕様書の式番号（例: `(E5.6)`）と 1 対 1 で対応させている（docstring に式番号を記載）。

## 使い方

```bash
pip install -e .[test]
```

```bash
python -m stfmr run
```

- 設定: `config/analysis.yaml`（材料定数、バー寸法、傾斜成膜、reference、符号因子など）
- 使うファイル: `config/manifest.yaml`（データは `data_root` からの相対パス。既定は `../stfmr_analisis_20261115`）
- 実行前に、マニフェストにないファイルの一覧を表示して続けるかを尋ねる。確認を省くときは `--yes`。
- スペクトルごとの図（A1）を省くときは `--no-spectra`。
- 出力: `output/stfmr_analisis_YYYYMMDD/`（CSV と `figures/`。図の番号は仕様書 §10.3）

## テスト

```bash
python -m pytest
```

合成データでのフィットの往復、絶対値法の式と線形化 LLG 方程式の一致、膜厚補正の解析的な関係（仕様書 §6.6）を確かめる。

## モジュールと仕様書の対応

| モジュール | 内容 | 仕様書 |
|---|---|---|
| `io.py` | CSV の読み込み、実行前のファイル検査 | §10.1 |
| `lineshape.py` | ラインシェイプのフィット | (E3.1) |
| `resonance.py` | Kittel 式、線幅 | (E4.1), (E4.2) |
| `calibration.py` | AMR、ジュール加熱、RF 電流、4 端子抵抗 | (E5.1)–(E5.5) |
| `torque.py` | H_DL, H_A, E, ξ^E, ξ_DL, スピン拡散モデル | (E5.6)–(E5.12) |
| `thickness.py` | バー位置、傾斜膜、コンダクタンス、膜厚補正 | (E2.1), (E2.2), (E6.1)–(E6.6) |
| `angular.py` | 角度依存 | (E7.1), (E7.2) |
| `pipeline.py` | 解析の流れ | §5–§7 |
| `report.py`, `plots.py` | CSV とグラフ | §10.2, §10.3 |
