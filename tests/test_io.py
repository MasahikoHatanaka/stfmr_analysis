"""データ読み込みと実行前のファイル検査（§10.1）。"""

from stfmr import io

HEADER = "#Procedure: <__main__.AMRProcedure>\n#Parameters:\n#\tCurrent: 0.1 mA\n#Data:\n"


def _write(p, body):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HEADER + body, encoding="utf-8")


def test_read_and_param(tmp_path):
    _write(tmp_path / "a.csv", "Degree/deg,Resistance/Ohm\n0,10\n10,11\n")
    m = io.read_measurement(tmp_path / "a.csv")
    assert m.procedure == "AMRProcedure"
    assert m.param("Current") == 1e-4
    assert list(m.col("Resistance/Ohm")) == [10, 11]


def test_file_check(tmp_path):
    _write(tmp_path / "x" / "used.csv", "Degree/deg,Resistance/Ohm\n0,10\n10,11\n")
    _write(tmp_path / "x" / "empty.csv", "")
    _write(tmp_path / "x" / "other.csv", "Degree/deg,Resistance/Ohm\n0,10\n10,11\n")
    man = {"stacks": {"A": {"bars": {1: {"amr": "x/used.csv", "jhdc": "x/empty.csv", "jhrf": "x/missing.csv"}}}}}
    chk = io.check_files(man, tmp_path)
    assert chk.missing == ["x/missing.csv"]
    assert chk.empty == ["x/empty.csv"]
    assert chk.unlisted == ["x/other.csv"]
    assert not chk.ok
