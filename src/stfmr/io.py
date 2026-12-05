"""生データの読み込みと、実行前のファイル検査（仕様書 §10.1）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_UNIT = {"GHz": 1e9, "MHz": 1e6, "Hz": 1.0, "mW": 1e-3, "W": 1.0, "deg": 1.0,
         "mA": 1e-3, "A": 1.0, "V": 1.0, "s": 1.0, "PLC": 1.0}


@dataclass
class Measurement:
    """1 つの CSV ファイル。params はヘッダの測定条件（文字列のまま）。"""

    path: Path
    procedure: str
    params: dict[str, str]
    columns: list[str]
    data: np.ndarray

    def col(self, name: str) -> np.ndarray:
        return self.data[:, self.columns.index(name)]

    def param(self, key: str) -> float:
        """ヘッダの値を SI 単位の数値で返す（例: '11 GHz' → 1.1e10、'135 deg' → 135）。"""
        text = self.params[key].strip()
        m = re.match(r"^([-+0-9.eE]+)\s*(\S*)$", text)
        if not m:
            raise ValueError(f"{self.path.name}: '{key}: {text}' を数値として読めない")
        return float(m.group(1)) * _UNIT.get(m.group(2), 1.0)


def read_measurement(path: str | Path) -> Measurement:
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    params: dict[str, str] = {}
    procedure = ""
    body: list[str] = []
    for line in lines:
        if line.startswith("#"):
            s = line[1:].strip()
            if s.startswith("Procedure:"):
                procedure = s.split("<__main__.")[-1].rstrip(">")
            elif ":" in s and not s.endswith(":"):
                k, v = s.split(":", 1)
                params[k.strip()] = v.strip()
        elif line.strip():
            body.append(line)
    if len(body) < 2:
        raise EmptyFileError(path)
    columns = [c.strip() for c in body[0].split(",")]
    data = np.array([[float(x) for x in row.split(",")] for row in body[1:]])
    return Measurement(path, procedure, params, columns, data)


class EmptyFileError(Exception):
    def __init__(self, path: Path):
        super().__init__(f"空のファイル（ヘッダのみ）: {path}")
        self.path = path


def is_empty(path: Path) -> bool:
    try:
        read_measurement(path)
        return False
    except EmptyFileError:
        return True


# ---------------------------------------------------------------- manifest

def manifest_files(man: dict) -> list[str]:
    """マニフェストに書かれたファイル（data_root からの相対パス）をすべて返す。"""
    out: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and node.endswith(".csv"):
            out.append(node)

    walk(man.get("stacks", {}))
    walk(man.get("dependence", {}))
    return out


@dataclass
class FileCheck:
    missing: list[str]
    empty: list[str]
    unlisted: list[str]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.empty


def check_files(man: dict, root: Path) -> FileCheck:
    """実行前のファイル検査（§10.1）。

    1. マニフェストのファイルが存在しない・空 → missing / empty
    2. data_root 以下の CSV でマニフェストにないもの → unlisted
    """
    listed = manifest_files(man)
    missing = [f for f in listed if not (root / f).exists()]
    empty = [f for f in listed if (root / f).exists() and is_empty(root / f)]
    all_csv = sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*.csv")
                     if ".git" not in p.parts)
    unlisted = sorted(set(all_csv) - set(listed))
    return FileCheck(missing, empty, unlisted)


def format_unlisted(unlisted: list[str]) -> str:
    """マニフェストにないファイルを、フォルダごとにまとめた文字列にする。"""
    by_dir: dict[str, list[str]] = {}
    for f in unlisted:
        d, _, n = f.rpartition("/")
        by_dir.setdefault(d, []).append(n)
    lines = [f"マニフェストに書かれていないファイル: {len(unlisted)} 個"]
    for d in sorted(by_dir):
        lines.append(f"  [{d}]")
        lines += [f"    {n}" for n in by_dir[d]]
    return "\n".join(lines)
