"""compare_env: cổng 1–4 trên bảng giả, và tự so reports/ đã commit rồi sửa giả từng loại."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import compare_env as ce

KEYS = ["episode", "method", "leiden_seed"]
REPORTS = ce.ROOT / "reports"


def table(path, edit=None, episodes=40):
    rows = []
    for episode in range(1, episodes + 1):
        rows += [dict(episode=episode, method="B1_chuan", leiden_seed=seed, f1_star=0.5, auc=np.nan, beta_retweet=1.0, runtime_s=1.0) for seed in (42, 43, 44)]
        rows.append(dict(episode=episode, method="TRIV_LOCO", leiden_seed=np.nan, f1_star=0.5, auc=0.7, beta_retweet=np.nan, runtime_s=1.0))
    frame = pd.DataFrame(rows)
    if edit:
        edit(frame)
    frame.to_csv(path, index=False)
    return path


def test_doi_beta_khong_doi_f1(tmp_path):
    def edit(frame):
        frame.loc[frame["episode"].eq(3) & frame["method"].eq("B1_chuan"), "beta_retweet"] = 1.001
        frame["runtime_s"] = 9.0
    old, new = table(tmp_path / "a.csv"), table(tmp_path / "b.csv", edit)
    found = ce.cross_env(new, old, KEYS)
    assert (found["units"], found["beta"], found["f1"], found["status"]) == (40, 1, 0, "ĐẠT")
    with pytest.raises(SystemExit, match="beta_retweet"):
        ce.must_match(new, old, KEYS)


def test_dong_khong_dung_beta_bi_chan(tmp_path):
    def edit(frame):
        frame.loc[frame["method"].eq("TRIV_LOCO") & frame["episode"].eq(5), "auc"] += 1e-6
    with pytest.raises(SystemExit, match="auc"):
        ce.cross_env(table(tmp_path / "b.csv", edit), table(tmp_path / "a.csv"), KEYS)


@pytest.mark.parametrize("n, with_beta, status", [(2, True, "ĐẠT"), (3, True, "XEM LẠI"), (1, False, "XEM LẠI")])
def test_nguong_doi_f1(tmp_path, n, with_beta, status):
    def edit(frame):
        here = frame["episode"].le(n) & frame["method"].eq("B1_chuan")
        frame.loc[here, "f1_star"] = 0.6
        if with_beta:
            frame.loc[here, "beta_retweet"] = 1.001
    assert ce.cross_env(table(tmp_path / "b.csv", edit), table(tmp_path / "a.csv"), KEYS)["status"] == status


# --- Trên bản đã commit ---
@pytest.fixture
def copies(tmp_path):
    """copies(tên tệp): (thư mục mới, thư mục cũ), mỗi bên một bản chép của tệp đó."""
    def make(name):
        for side in ("new", "old"):
            (tmp_path / side / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPORTS / name, tmp_path / side / name)
        return tmp_path / "new", tmp_path / "old"
    return make


def change(path, where, column, edit):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    row = frame.index[where(frame)][0]
    frame.loc[row, column] = edit(frame.loc[row, column])
    frame.to_csv(path, index=False)


def status_of(folders, name):
    found = ce.compare_tables(*folders).set_index("file")
    return found.loc[name]


def test_tu_so_bang_ket_luan_khong_doi_o_nao():
    found, errors = ce.compare_verdicts(REPORTS, REPORTS)
    assert not errors and not found["changed"].any() and set(ce.VERDICTS) <= set(found["file"])


@pytest.mark.parametrize("pattern, keys, has_beta", [item for item in ce.TABLES if item[0] != ce.T13_RESULTS])
def test_tu_so_bang_so_khong_lech(pattern, keys, has_beta):
    paths = sorted(REPORTS.glob(pattern))
    assert paths
    for path in paths:
        if has_beta:
            found = ce.cross_env(path, path, keys)
            assert (found["beta"], found["f1"], found["unexplained"], found["max_dev"], found["status"]) == (0, 0, 0, 0.0, "ĐẠT")
        else:
            assert ce.must_match(path, path, keys, ce.ATOL)["max_dev"] == 0.0


def test_sua_auc_triv_truot_cong_2(copies):
    name = "VC/results_Catalonia.csv"
    folders = copies(name)
    column = next(c for c in ("auc", "auc_mean", "f1_mean20") if c in pd.read_csv(REPORTS / name, nrows=0))
    change(folders[0] / name, lambda f: f["method"].str.contains("TRIV|days|actions") & f[column].ne(""), column, lambda value: str(float(value) + 1e-6))
    assert status_of(folders, name)["status"].startswith("TRƯỢT") and column in status_of(folders, name)["status"]


def test_sua_f1_cua_b1_bi_bat_o_cong_3(copies):
    name = "W1/w1_real_per_day.csv"
    folders = copies(name)
    change(folders[0] / name, lambda f: f["method"].eq("B1_chuan") & f["f1_star"].ne(""), "f1_star", lambda value: str(float(value) + 0.01))
    found = status_of(folders, name)
    assert (found["status"], found["f1"], found["unexplained"]) == ("XEM LẠI", 1, 1)


def test_sua_verdict_bi_bat_o_cong_4(copies):
    name = "W1/w1_compare.csv"
    folders = copies(name)
    change(folders[0] / name, lambda f: f["verdict"].ne("vượt"), "verdict", lambda value: "vượt")
    found = pd.DataFrame(ce.table_verdicts(name, folders[0] / name, folders[1] / name))
    assert found["changed"].sum() == 1 and found.loc[found["changed"], ["column", "new"]].values.tolist() == [["verdict", "vượt"]]


def test_doi_cot_tu_chon_van_giu_o_va_thieu_o_thi_loi(copies):
    name = "W1/w1_compare.csv"
    folders = copies(name)
    change(folders[0] / name, lambda f: f["ref_score"].ne(""), "ref_score", lambda value: value + "_x")
    found = pd.DataFrame(ce.table_verdicts(name, folders[0] / name, folders[1] / name))
    assert found.loc[found["changed"], "column"].tolist() == ["ref_score"] and not found["note"].any()
    pd.read_csv(folders[0] / name, dtype=str, keep_default_na=False).iloc[1:].to_csv(folders[0] / name, index=False)
    assert any(ce.MISSING_NEW in error and name in error for error in ce.compare_verdicts(*folders)[1])


def test_bang_verdict_chua_khai_thi_loi(tmp_path):
    (tmp_path / "X").mkdir()
    pd.DataFrame(dict(a=[1], verdict=["thua"])).to_csv(tmp_path / "X/x.csv", index=False)
    assert ce.undeclared(tmp_path) == ["X/x.csv: ['verdict']"]


def test_lenh_tables_so_het_roi_moi_thoat_khac_0(copies):
    name = "W1/w1_valid_days.csv"
    folders = copies(name)
    with pytest.raises(SystemExit, match="TRƯỢT"):
        ce.main(["tables", "--new", str(folders[0]), "--old", str(folders[1])])
    found = pd.read_csv(Path(folders[0]) / "env_compare.csv").set_index("file")
    assert found.loc[name, "status"] == "ĐẠT" and len(found) == len(ce.TABLES)
