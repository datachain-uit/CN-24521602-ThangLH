"""P1-extra (Review-2026-12-26 §3.2, §3.3, §A.1): hai bảng 12 ô khớp số của người review; null của điểm số khớp phép liệt kê đủ."""
import argparse
import json
import re
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from scripts import summarize_p1_extra as p1
from src.eval import w1
from src.eval.episode_rule import ABOVE, BELOW, OPEN
from src.eval.protocol_v3 import INCONCLUSIVE, LOSE, WIN, f1_floor

KEY = ["mode", "protocol", "campaign"]
# §3.2: hiệu, lo, hi, p_Holm, kết luận (3 chữ số thập phân)
TABLE1 = {
    ("v4", "GOC", "Catalonia"): (-0.036, -0.065, -0.002, 0.219, LOSE), ("v4", "GOC", "Iran_5"): (-0.084, -0.205, 0.000, 1.000, INCONCLUSIVE), ("v4", "GOC", "Russia_5"): (0.038, -0.050, 0.127, 1.000, INCONCLUSIVE),
    ("v4", "VC", "Catalonia"): (0.052, 0.012, 0.106, 0.082, WIN), ("v4", "VC", "Iran_5"): (0.131, 0.023, 0.290, 0.500, WIN), ("v4", "VC", "Russia_5"): (0.082, -0.024, 0.198, 0.938, INCONCLUSIVE),
    ("W1", "GOC", "Catalonia"): (-0.176, -0.243, -0.113, 0.000, LOSE), ("W1", "GOC", "Iran_5"): (-0.015, -0.137, 0.103, 0.750, INCONCLUSIVE), ("W1", "GOC", "Russia_5"): (0.161, 0.074, 0.259, 0.063, WIN),
    ("W1", "VC", "Catalonia"): (0.028, -0.030, 0.078, 0.693, INCONCLUSIVE), ("W1", "VC", "Iran_5"): (0.147, 0.072, 0.242, 0.010, WIN), ("W1", "VC", "Russia_5"): (0.273, 0.146, 0.398, 0.063, WIN),
}
# §3.3: G vượt null B1, TRIV, hiệu; bản chuẩn hóa B1, TRIV, hiệu; kết luận của hai hiệu
TABLE2 = {
    ("v4", "GOC", "Catalonia"): (1.123, 0.882, 0.240, 0.800, 0.980, -0.180, ABOVE, BELOW), ("v4", "GOC", "Iran_5"): (0.625, 0.853, -0.228, 0.518, 0.926, -0.409, OPEN, BELOW), ("v4", "GOC", "Russia_5"): (0.163, 0.783, -0.620, 0.179, 0.822, -0.644, BELOW, BELOW),
    ("v4", "VC", "Catalonia"): (1.239, 0.857, 0.382, 0.898, 0.953, -0.056, ABOVE, OPEN), ("v4", "VC", "Iran_5"): (1.044, 0.847, 0.197, 0.833, 0.921, -0.088, ABOVE, BELOW), ("v4", "VC", "Russia_5"): (0.278, 0.784, -0.506, 0.310, 0.823, -0.513, BELOW, BELOW),
    ("W1", "GOC", "Catalonia"): (-0.040, 0.673, -0.713, -0.004, 0.768, -0.772, BELOW, BELOW), ("W1", "GOC", "Iran_5"): (-0.095, 0.653, -0.749, -0.058, 0.692, -0.750, BELOW, BELOW), ("W1", "GOC", "Russia_5"): (0.170, 0.519, -0.349, 0.160, 0.599, -0.438, BELOW, BELOW),
    ("W1", "VC", "Catalonia"): (0.792, 0.561, 0.231, 0.506, 0.639, -0.132, ABOVE, BELOW), ("W1", "VC", "Iran_5"): (0.177, 0.519, -0.342, 0.128, 0.550, -0.422, OPEN, BELOW), ("W1", "VC", "Russia_5"): (0.350, 0.513, -0.163, 0.330, 0.592, -0.262, BELOW, BELOW),
}


@pytest.fixture(scope="module")
def tables():
    table1, table2, _ = p1.build(strict=False)  # commit của P5 khác HEAD ở tests: tests sửa sau lượt chạy
    return table1.set_index(KEY), table2.set_index(KEY)


def test_bang_1_khop_review(tables):
    table = tables[0]
    assert set(table.index) == set(TABLE1) and table["holm_m"].eq(6).all()
    for key, (*numbers, verdict) in TABLE1.items():
        row = table.loc[key]
        assert row["verdict"] == verdict, key
        assert np.abs(row[["mean_d", "lo", "hi", "p_holm"]].astype(float) - numbers).max() <= 6e-4, key
    assert table["verdict"].value_counts().to_dict() == {WIN: 5, INCONCLUSIVE: 5, LOSE: 2}
    assert set(table.index[table["p_holm"] < 0.05]) == {("W1", "GOC", "Catalonia"), ("W1", "VC", "Iran_5")}


def test_bang_2_gan_review(tables):
    """Null của TRIV là Monte Carlo nên cho lệch 0,005; vế B1 không có ngẫu nhiên mới nên khớp đến số làm tròn."""
    table = tables[1]
    assert set(table.index) == set(TABLE2) and table["holm_m"].eq(6).all()
    b1 = ["g_exc_b1", "g_norm_b1"]
    rest = ["g_exc_triv", "g_exc_diff", "g_norm_triv", "g_norm_diff"]
    for key, (xb, xt, xd, nb, nt, nd, x_read, n_read) in TABLE2.items():
        row = table.loc[key]
        assert np.abs(row[b1].astype(float) - [xb, nb]).max() <= 6e-4, key
        assert np.abs(row[rest].astype(float) - [xt, xd, nt, nd]).max() <= 5e-3, key
        assert (row["g_exc_reading"], row["g_norm_reading"]) == (x_read, n_read), key
    assert int((table["g_norm_p_holm"] < 0.05).sum()) == 3


def test_g_vuot_null_cua_b1_trung_bang_4(tables):
    """Vế B1 của bảng 2 dựng lại đúng G vượt null, CI, p đã commit."""
    ref = pd.read_csv(p1.ROOT / "reports/G_v4b/g_v4b_table4.csv").set_index(KEY).loc[tables[1].index]
    ours = tables[1][["g_exc_b1", "b1_g_exc_vs0_lo", "b1_g_exc_vs0_hi", "b1_g_exc_vs0_p", "b1_g_exc_vs0_p_holm"]]
    assert np.allclose(ours.to_numpy(float), ref[["mean", "lo", "hi", "p", "p_holm"]].to_numpy(float), rtol=0, atol=1e-9)
    assert (tables[1]["b1_g_exc_vs0_reading"] == ref["verdict"]).all()


def test_moi_o_du_ba_leiden_seed(tables):
    assert tables[1]["leiden_seeds"].eq("42;43;44").all()


def test_run_json_khong_co_duong_dan():
    text = (p1.ROOT / "reports/P1_extra/run.json").read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:[\\/]|Users|/home/", text)


ROOTS = ("D:\\Ca nhan\\repo", "/local/home/ai/repo")


@pytest.mark.parametrize("root", ROOTS)
@pytest.mark.parametrize("inside, outside", [("{root}\\reports\\X", "D:\\Ca nhan\\ai\\X"), ("{root}/reports/X/", "/home/ai/X"), ("{root}/tam/../reports/X", "C:/Users/ai/X"), ("{root}/reports/X", "\\\\may\\chung\\ai\\X"), ("{root}/reports/X", "{root}2/X"), ("{root}/reports/X", "{root}/../X")])
def test_repo_path_hai_kieu_duong_dan(root, inside, outside):
    """So bằng chữ nên không phụ thuộc hệ điều hành chạy test."""
    assert w1.repo_path(inside.format(root=root), root) == "reports/X"
    assert w1.repo_path(outside.format(root=root), root) == "X"


def test_repo_path_tuong_doi_theo_thu_muc_hien_tai(monkeypatch):
    monkeypatch.chdir(w1.ROOT / "scripts")
    assert w1.repo_path("../reports/X") == w1.repo_path("..\\reports\\X") == w1.repo_path(w1.ROOT / "reports" / "X") == "reports/X"


@pytest.mark.parametrize("path", ["..\\..\\Users\\ten\\out", "../../home/ten/out", "../../../../../../../../home/ten/out", "reports/../../out", "..\\out"])
def test_repo_path_tuong_doi_ra_ngoai_repo_chi_giu_ten_cuoi(monkeypatch, path):
    monkeypatch.chdir(w1.ROOT)
    assert w1.repo_path(path) == "out"


@pytest.mark.parametrize("folder", ["D:\\Ca nhan\\ai\\X", "/home/ai/X", w1.ROOT / "reports/X"])
def test_write_run_json_khong_ghi_duong_dan(tmp_path, folder):
    args = argparse.Namespace(output_dir=str(folder), input_dir=folder, output_root=None, seed=3)
    w1.write_run_json(tmp_path / "run.json", "p", dict(interpreter="python 3"), args, {}, "2026-12-27T00:00:00+00:00")
    text = (tmp_path / "run.json").read_text(encoding="utf-8")
    found = json.loads(text)["parts"]["p"]["invocations"][0]["args"]
    want = "reports/X" if str(folder).startswith(str(w1.ROOT)) else "X"
    assert found == dict(output_dir=want, input_dir=want, output_root=None, seed=3)
    assert not re.search(r"[A-Za-z]:[\\/]|Users|/home/", text)


@pytest.mark.parametrize("name", ["summarize_qt19", "summarize_qt20", "summarize_nh23", "summarize_null_t13", "run_null_t13"])
def test_script_khong_ghi_duong_dan_trinh_thong_dich(name):
    text = (p1.ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
    assert "sys.executable" not in text and 'interpreter=f"python {platform.python_version()}"' in text and "import platform\n" in text


def exact_null(n_io, n_ctrl):
    floor = f1_floor(n_io, n_ctrl)
    best = [max(2 * (i + 1) / (rank + 1 + n_io) for i, rank in enumerate(pos)) for pos in combinations(range(n_io + n_ctrl), n_io)]
    return (np.mean(best) - floor) / (1 - floor)


@pytest.mark.parametrize("n_io, n_ctrl", [(5, 5), (6, 9)])
def test_null_cua_diem_so_khop_liet_ke_du(n_io, n_ctrl):
    assert abs(p1.null_gain_of_score(n_io, n_ctrl, n_perm=20000) - exact_null(n_io, n_ctrl)) < 5e-3


def test_chuan_hoa_theo_ngay_roi_moi_theo_dot():
    units = pd.DataFrame(dict(episode=[1, 1, 2], g=[1.0, 0.0, 0.5], g_null=[-1.0, 0.0, 0.5]))
    table = p1.episode_stats(units)
    assert table["g_norm"].tolist() == [0.5, 0.0] and table["g_exc"].tolist() == [1.0, 0.0] and table["ceiling"].tolist() == [1.5, 0.5]
