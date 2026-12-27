"""P1-extra (Review-2026-12-26 §3.2, §3.3, §A.1): hai bảng 12 ô khớp số của người review; null của điểm số khớp phép liệt kê đủ."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from scripts import summarize_p1_extra as p1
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
    ("v4", "GOC", "Catalonia"): (1.123, 0.882, 0.240, 0.800, 0.980, -0.180, ABOVE, BELOW), ("v4", "GOC", "Iran_5"): (0.627, 0.853, -0.225, 0.519, 0.926, -0.407, OPEN, BELOW), ("v4", "GOC", "Russia_5"): (0.163, 0.783, -0.620, 0.179, 0.822, -0.644, BELOW, BELOW),
    ("v4", "VC", "Catalonia"): (1.239, 0.857, 0.382, 0.898, 0.953, -0.056, ABOVE, OPEN), ("v4", "VC", "Iran_5"): (1.044, 0.847, 0.197, 0.833, 0.921, -0.088, ABOVE, BELOW), ("v4", "VC", "Russia_5"): (0.278, 0.784, -0.506, 0.310, 0.823, -0.513, BELOW, BELOW),
    ("W1", "GOC", "Catalonia"): (-0.040, 0.673, -0.713, -0.004, 0.768, -0.772, BELOW, BELOW), ("W1", "GOC", "Iran_5"): (-0.095, 0.653, -0.749, -0.058, 0.692, -0.750, BELOW, BELOW), ("W1", "GOC", "Russia_5"): (0.170, 0.519, -0.349, 0.160, 0.599, -0.438, BELOW, BELOW),
    ("W1", "VC", "Catalonia"): (0.792, 0.561, 0.231, 0.506, 0.639, -0.132, ABOVE, BELOW), ("W1", "VC", "Iran_5"): (0.177, 0.519, -0.342, 0.128, 0.550, -0.422, OPEN, BELOW), ("W1", "VC", "Russia_5"): (0.350, 0.513, -0.163, 0.330, 0.592, -0.262, BELOW, BELOW),
}


@pytest.fixture(scope="module")
def tables():
    table1, table2, _ = p1.build()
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
    ref = pd.read_csv(p1.ROOT / "reports/G_v4/g_v4_table4.csv").set_index(KEY).loc[tables[1].index]
    ours = tables[1][["g_exc_b1", "b1_g_exc_vs0_lo", "b1_g_exc_vs0_hi", "b1_g_exc_vs0_p", "b1_g_exc_vs0_p_holm"]]
    assert np.allclose(ours.to_numpy(float), ref[["mean", "lo", "hi", "p", "p_holm"]].to_numpy(float), rtol=0, atol=1e-9)
    assert (tables[1]["b1_g_exc_vs0_reading"] == ref["verdict"]).all()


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
