"""NH30 (Review-2026-12-20 §4 NH30, §6.1 C1): B0 không dùng hành động nên dưới W1 hai giao thức GOC và VC cho cùng kết quả.

Kiểm ở ba mức: chạy run_episode trên luồng giả; từng dòng B0 đã commit; bảng QT20 (12 dòng B0 của 3 chiến dịch chính = 6 ô khác nhau). Bản trùng không được vào họ Holm.
"""
import pandas as pd
import pytest

from scripts.run_w1_real import run_episode
from scripts.summarize_qt19 import PATHS, ROOT
from scripts.summarize_qt20 import load_config as load_qt20, load_null_real, source_paths
from src.eval.p6_variants import vc_stream
from src.eval.t7_checkpoints import load_config as load_t7
from src.eval.w1 import covered_days, load_w1_config
from test_w1_real import data  # noqa: F401  (fixture luồng giả)

W1, T7, QT20 = load_w1_config(), load_t7(), load_qt20()
SRC = source_paths(QT20)
B0, MAIN = W1["methods"]["b0"], W1["campaigns_main"]
UNIT = ["campaign", "method", "episode", "day", "leiden_seed"]
DAY_VALUES = ["n_io", "n_ctrl", "floor", "f1_star", "precision_star", "recall_star", "g", "nmi", "n_clusters_ge2", "n_io_clusters_ge2", "largest_io_cluster_share", "g_null_mean", "g_null_p95", "above_p95"]
NULL_VALUES = ["n_io", "n_eval", "g_observed", "g_null_mean", "g_null_p95", "above_p95"]
EPISODE_VALUES = ["g_observed_episode", "g_null_mean_episode", "g_null_p95_episode", "above_p95_episode", "n_days"]


def sides(frame, keys, values, methods):
    """Bảng GOC và VC của các phương pháp, cùng khóa, cùng thứ tự; khóa phải duy nhất trong từng giao thức."""
    part = frame.loc[frame["method"].isin(methods)]
    found = [part.loc[part["protocol"].eq(protocol)].set_index(keys)[values].sort_index() for protocol in ("GOC", "VC")]
    assert all(len(side) and side.index.is_unique for side in found)
    return found


def assert_same(frame, keys, values, methods=tuple(B0)):
    goc, vc = sides(frame, keys, values, methods)
    pd.testing.assert_frame_equal(goc, vc, check_exact=True)


# 1. Mã: chạy cùng đợt trên luồng gốc và luồng đã cap
def test_run_episode_b0_khong_phu_thuoc_giao_thuc(data):  # noqa: F811
    stream, daily, episodes, rules = data
    capped = vc_stream(stream, daily, episodes, 2, rules, 1)
    assert len(capped) < len(stream)
    days = covered_days(daily, episodes, 1)
    runs = {name: run_episode(source, days, "Catalonia", name, "tau_end", W1, T7) for name, source in (("GOC", stream), ("VC", capped))}
    per_day, null, per_episode = (pd.DataFrame([row for run in runs.values() for row in run[index]]) for index in range(3))
    null = null.rename(columns={"scenario": "campaign", "mode": "protocol"})
    assert_same(per_day.loc[per_day["eligible"]], UNIT, DAY_VALUES)
    assert_same(null, UNIT, NULL_VALUES)
    assert_same(per_episode, ["campaign", "method", "episode", "leiden_seed"], EPISODE_VALUES)
    actions = per_day.loc[per_day["method"].eq(B0[0]) & per_day["eligible"]].groupby("protocol")["io_actions"].sum()
    assert actions["VC"] < actions["GOC"]  # VC có cắt hành động, nên phép so ở trên không hiển nhiên


# 2. Kết quả W1-real đã commit, từng (chiến dịch, đợt, ngày, seed)
def test_w1_da_commit_b0_trung_nhau():
    null = load_null_real(SRC["null_g"], QT20, W1["methods"]["leiden_seeds"])
    assert set(null.loc[null["method"].isin(B0), "campaign"]) >= set(MAIN)
    assert_same(null, UNIT, NULL_VALUES)
    goc, vc = sides(null, UNIT, NULL_VALUES, [W1["methods"]["b1"]])
    assert not goc["g_observed"].equals(vc["g_observed"])  # đối chứng: B1 có dùng hành động nên hai giao thức khác nhau


# 3. Bảng QT20: 12 dòng B0 của tập chính chỉ là 6 ô
def test_qt20_b0_chi_co_6_o():
    table = pd.read_csv(ROOT / PATHS["qt20_output_dir"] / "qt20_w1_g_excess.csv")
    values = [column for column in table.columns if column not in ("campaign", "protocol", "method")]
    assert_same(table, ["campaign", "method"], values)
    main = table.loc[table["method"].isin(B0) & table["campaign"].isin(MAIN)]
    once = main.drop(columns="protocol").drop_duplicates()
    assert (len(main), len(once)) == (12, 6)
    assert not once["verdict"].eq("vượt").any()
    below = once.loc[once["verdict"].eq("dưới")]
    assert below[["campaign", "method"]].values.tolist() == [["Russia_5", "B0_K3"]]
    assert below["p_sign_flip"].item() == pytest.approx(0.078125, abs=1e-12)


# 4. Không bảng nào đưa B0 vào họ Holm
def test_b0_khong_nam_trong_ho_holm():
    checked = 0
    for path in sorted((ROOT / "reports").rglob("*.csv")):
        header = pd.read_csv(path, nrows=0).columns
        if "p_holm" not in header:
            continue
        table = pd.read_csv(path, low_memory=False)
        names = table[[column for column in ("method", "m", "r", "method_m", "method_r", "ref") if column in header]].astype(str)
        in_family = names.loc[table["p_holm"].notna()]
        assert not in_family.apply(lambda column: column.str.startswith("B0")).to_numpy().any(), path.name
        checked += 1
    assert checked >= 5
