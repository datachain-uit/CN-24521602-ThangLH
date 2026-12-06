"""W1-real (Review-2026-12-05 §6.2, §6.3): ngày phủ, cắt DW1, VC, τq50, TTD, tỷ lệ cạnh hashtag, null đợt, F, R3, ghi w1_null_g.csv, chạy tiếp, tính tất định."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from scripts.run_t13 import append_rows
from scripts.run_w1_real import DAY_COLUMNS, EPISODE_COLUMNS, NULL_COLUMNS, SIM_NULL_COLUMNS, TRIV_NAMES, done_episodes, ds2_digest, ensure_null_schema, run_episode
from src.eval.p6_variants import vc_stream
from src.eval.presence import presence_baseline_scores
from src.eval.protocol_v3 import INCONCLUSIVE, LOSE, WIN
from src.eval.seckin_protocol import MODEL_COLUMNS, EpisodeRules, build_events, daily_coverage, harmonize_time, make_episodes
from src.eval.t7_checkpoints import TRIV_METHODS, iter_campaign_rows, load_config, observe, result_key
from src.eval.w1 import R3_NA, R3_REJECT, R3_SUPPORT, W1_SCORES, assert_w1_cut, covered_days, day_window, episode_null, f_verdict, hashtag_edge_share, load_w1_config, r3_verdict, tau_end, tau_q50, ttd_hit, w1_day_units, w1_trivial_table

W1 = load_w1_config()
T7 = load_config()
START = pd.Timestamp("2026-01-01", tz="UTC")
PLAN = {0: (6, 8), 1: (6, 8), 2: (6, 3), 10: (3, 6), 20: (1, 1)}  # ngày: (số IO, số control)


def make_frame(seed=0):
    """Luồng giả: đợt 1 = ngày 0–2 (ngày 2 chỉ 3 control, không hợp lệ), đợt 2 = ngày 10 (3 IO, không đạt), ngày 20 không phủ (1 IO). IO đăng lại cùng bài và cùng hashtag."""
    rng = np.random.default_rng(seed)
    rows = []
    for offset, (n_io, n_ctrl) in PLAN.items():
        day = START + pd.Timedelta(days=offset)
        for k in range(n_io):
            for j in range(4):
                rows.append(dict(accountid=f"i{k}", post_time=day + pd.Timedelta(hours=8 + j, minutes=k), is_control=False, is_repost=True, reposted_postid=f"p{offset}_{j}", in_reply_to_postid=None, hashtags=[f"io{j}"], account_mentions=[], urls=[]))
        for k in range(n_ctrl):
            for _ in range(2 + k % 3):
                rows.append(dict(accountid=f"c{k}", post_time=day + pd.Timedelta(hours=int(rng.integers(0, 23)), minutes=int(rng.integers(0, 59))), is_control=True, is_repost=False, reposted_postid=None, in_reply_to_postid=None, hashtags=[f"io{int(rng.integers(0, 4))}", f"x{int(rng.integers(0, 5))}"], account_mentions=[], urls=[]))
    return harmonize_time(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def data():
    rules = EpisodeRules()
    frame = make_frame()
    daily = daily_coverage(frame, rules)
    stream, episodes = make_episodes(frame, daily, rules, 1)
    return stream, daily, episodes, rules


def day(offset):
    return START + pd.Timedelta(days=offset)


# 1. Ngày phủ thuộc đợt đạt
def test_covered_days_chi_ngay_phu_cua_dot_dat(data):
    stream, daily, episodes, _ = data
    assert episodes["qualified"].tolist() == [True, False]
    units = covered_days(daily, episodes, 1)
    assert units["day"].tolist() == [day(0), day(1), day(2)]
    assert units["episode"].tolist() == [1, 1, 1]
    assert units["day_index_in_episode"].tolist() == [1, 2, 3]


# 2. Cắt DW1
def test_cat_dw1_khong_con_ngay_khac_va_auc_days_bang_nua(data):
    stream = data[0]
    stream_d = day_window(stream, day(1))
    tau = tau_end(stream_d)
    history, current = observe(stream_d, tau, 1)
    assert_w1_cut(history, current, day(1), tau)
    assert current["day"].eq(day(1)).all() and len(current) == len(stream.loc[stream["day"].eq(day(1))])
    ts = W1["trivial_scores"]
    table = w1_trivial_table(current, lambda cur: presence_baseline_scores(cur, cur, tau)[list(W1_SCORES)], ts["tiebreak"]["permutation_seeds"])
    half = table.loc[table["method"].isin(["days_episode", "days_history"]), "auc"]
    assert len(half) == 4 and np.allclose(half, 0.5, atol=1e-12)


def test_cat_dw1_dua_dong_ngay_truoc_vao_thi_raise(data):
    stream = data[0]
    stream_d = day_window(stream, day(1))
    tau = tau_end(stream_d)
    bad = pd.concat([stream.loc[stream["day"].eq(day(0))].head(1), stream_d])
    with pytest.raises(AssertionError):
        assert_w1_cut(bad, bad, day(1), tau)


# 3. VC
def test_vc_cung_tai_khoan_cung_ngay_hop_le_tau_vc_nho_hon(data):
    stream, daily, episodes, rules = data
    capped = vc_stream(stream, daily, episodes, 2, rules, 1)
    assert len(capped) < len(stream)
    units = covered_days(daily, episodes, 1)
    goc, vc = (w1_day_units(s, units, 5, 5) for s in (stream, capped))
    assert goc[["episode", "day", "n_io", "n_ctrl", "valid"]].equals(vc[["episode", "day", "n_io", "n_ctrl", "valid"]])
    assert goc["valid"].tolist() == [True, True, False]
    assert (vc["tau"] <= goc["tau"]).all() and (vc["tau"] < goc["tau"]).any()
    for d in units["day"]:
        assert set(day_window(stream, d)["accountid"]) == set(day_window(capped, d)["accountid"])


# 4. τq50
def test_tau_q50_cong_thuc_chi_so():
    times = pd.to_datetime(["2026-01-01 10:00", "2026-01-01 08:00", "2026-01-01 09:00", "2026-01-01 07:00", "2026-01-01 11:00"], utc=True)
    frame = pd.DataFrame({"t_min": times, "is_control": [False] * 5})
    for n in (1, 2, 3, 5):
        part = frame.head(n)
        expected = part["t_min"].sort_values().iloc[(50 * n + 99) // 100 - 1]
        assert tau_q50(part) == expected
    assert tau_q50(frame) == pd.Timestamp("2026-01-01 09:00", tz="UTC")


def test_tau_q50_tren_luong(data):
    stream_d = day_window(data[0], day(0))
    io = stream_d.loc[~stream_d["is_control"], "t_min"].sort_values()
    assert tau_q50(stream_d) == io.iloc[(50 * len(io) + 99) // 100 - 1]


# 5. TTD
def test_ttd_hit_bien_precision_recall():
    io = {f"i{k}" for k in range(8)}
    ctrl = {f"c{k}" for k in range(4)}
    pop = io | ctrl
    four = {"i0", "i1", "i2", "i3"}
    rest = [{a} for a in sorted(io - four)]
    assert ttd_hit([four | {"c0"}, *rest, ctrl - {"c0"}], pop, io, 0.8, 0.5)
    assert not ttd_hit([four | {"c0", "c1"}, *rest, ctrl - {"c0", "c1"}], pop, io, 0.8, 0.5)
    assert not ttd_hit([{"i0", "i1", "i2"}, *[{a} for a in sorted(io - {"i0", "i1", "i2"})], ctrl], pop, io, 0.8, 0.5)


# 6. Tỷ lệ cạnh hashtag
def test_hashtag_edge_share_do_thi_gia():
    graph = nx.Graph()
    graph.add_weighted_edges_from([("i0", "i1", 1.0), ("i0", "c0", 2.0), ("i1", "c1", 3.0), ("c0", "c1", 4.0)])
    found = hashtag_edge_share(graph, {"i0", "i1"})
    assert found["unweighted"] == pytest.approx(2 / 3) and found["weighted"] == pytest.approx(5 / 6) and found["n_edges_io"] == 3
    assert np.isnan(hashtag_edge_share(nx.Graph([("c0", "c1")]), {"i0"})["unweighted"])


# 7. Null cấp đợt
def test_episode_null_trung_binh_theo_chi_so():
    a, b = np.array([0.0, 1.0, 2.0]), np.array([2.0, 3.0, 4.0])
    assert np.allclose(episode_null([a, b]), [1.0, 2.0, 3.0])
    assert np.array_equal(episode_null([a]), a)
    with pytest.raises(ValueError):
        episode_null([a, np.zeros(2)])


# 8. F
def test_f_verdict():
    ok = {"Catalonia": 33, "Iran_5": 11, "Russia_5": 4}
    assert f_verdict({"GOC": ok, "VC": ok}, W1)["passed"]
    assert not f_verdict({"GOC": ok, "VC": {"Catalonia": 33, "Iran_5": 4, "Russia_5": 4}}, W1)["passed"]
    assert not f_verdict({"GOC": {"Catalonia": 5, "Iran_5": 4, "Russia_5": 4}, "VC": ok}, W1)["passed"]


# 9. R3
def r3(goc, vc, eligible=("Catalonia", "Iran_5", "Russia_5"), f_passed=True):
    names = ["Catalonia", "Iran_5", "Russia_5"]
    verdicts = {"GOC": dict(zip(names, goc)), "VC": dict(zip(names, vc))}
    return r3_verdict(verdicts, {"GOC": list(eligible), "VC": list(eligible)}, W1, f_passed)["verdict"]


def test_r3_verdict():
    assert r3([WIN, WIN, INCONCLUSIVE], [WIN, WIN, INCONCLUSIVE]) == R3_SUPPORT
    assert r3([WIN, WIN, LOSE], [WIN, WIN, WIN]) == R3_REJECT
    assert r3([WIN, INCONCLUSIVE, None], [WIN, INCONCLUSIVE, None], eligible=("Catalonia", "Iran_5")) == R3_REJECT
    assert r3([WIN, WIN, None], [WIN, WIN, None], eligible=("Catalonia", "Iran_5")) == R3_SUPPORT
    assert r3([WIN, WIN, WIN], [WIN, INCONCLUSIVE, INCONCLUSIVE]) == R3_REJECT
    assert r3([WIN, WIN, WIN], [WIN, WIN, WIN], f_passed=False) == R3_NA


# 10. w1_null_g.csv: dòng DS2-v2 không đổi
def test_ghi_null_csv_giu_nguyen_dong_ds2(tmp_path):
    path = tmp_path / "w1_null_g.csv"
    old = [dict(zip(SIM_NULL_COLUMNS, ["DS2-v2", "sim0", "clean", "on", "20261108", "B0_K2", str(seed), "tau_end", "6", "46", "0.0", "0.0567", "0.1875", "False", "1000", "0"])) for seed in (42, 43)]
    pd.DataFrame(old).to_csv(path, index=False)
    before = ds2_digest(path)
    ensure_null_schema(path)
    real = dict.fromkeys(NULL_COLUMNS, np.nan)
    real.update(dataset="real", scenario="Catalonia", mode="GOC", method="B1_chuan", leiden_seed=42, mark="tau_end", n_io=5, n_eval=12, g_observed=0.3, g_null_mean=0.1, g_null_p95=0.2, above_p95=True, n_perm=1000, perm_seed=0, episode=3, day="2026-01-01")
    append_rows(path, [real], NULL_COLUMNS)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(frame.columns) == NULL_COLUMNS and ds2_digest(path) == before
    assert frame.loc[frame["dataset"].eq("DS2-v2"), ["episode", "day"]].eq("").all().all()
    assert frame.loc[frame["dataset"].eq("real"), ["p1_methods", "data_seed"]].eq("").all().all()


# graphs_fn của iter_campaign_rows không đổi dòng kết quả
def test_graphs_fn_khong_doi_dong_ket_qua(data):
    stream_d = day_window(data[0], day(0))
    tau = tau_end(stream_d)
    _, current = observe(stream_d, tau, 1)
    marks = pd.DataFrame([dict(episode=1, q=np.nan, tau=tau, n_io=current.loc[~current["is_control"], "accountid"].nunique(), n_ctrl=current.loc[current["is_control"], "accountid"].nunique(), eligible=True)])
    layers = tuple(T7["ds1_layers"])
    events_fn = lambda history: build_events(history[MODEL_COLUMNS], layers)  # noqa: E731
    seen = []
    run = lambda **extra: [{k: v for k, v in row.items() if k != "runtime_s"} for row in iter_campaign_rows(stream_d, marks, events_fn, "x", T7, layers, [42, 43], progress=lambda _: None, **extra)]  # noqa: E731
    plain, hooked = run(), run(graphs_fn=lambda base, method, graphs, info: seen.append((method, len(graphs), sorted(info))))
    assert len(plain) == len(hooked) and all(a.keys() == b.keys() and all((pd.isna(a[k]) and pd.isna(b[k])) or a[k] == b[k] for k in a) for a, b in zip(plain, hooked))
    assert sorted(item[0] for item in seen) == ["B1_chuan", "B1_goc"] and all(item[1] == len(layers) and item[2] == sorted(layers) for item in seen)


# 11. Tính tất định, cấu trúc dòng
def test_run_episode_tat_dinh_va_cau_truc(data):
    stream, daily, episodes, _ = data
    days = covered_days(daily, episodes, 1)
    first = run_episode(stream, days, "Catalonia", "GOC", "tau_end", W1, T7)
    second = run_episode(stream, days, "Catalonia", "GOC", "tau_end", W1, T7)
    drop = ["runtime_s", "day_wall_s"]
    for a, b in zip(first[:3], second[:3]):
        assert pd.DataFrame(a).drop(columns=[c for c in drop if c in pd.DataFrame(a)]).equals(pd.DataFrame(b).drop(columns=[c for c in drop if c in pd.DataFrame(b)]))
    rows, nulls, episode_rows, _ = first
    frame = pd.DataFrame(rows)
    assert set(frame.columns) == set(DAY_COLUMNS)
    sizes = frame.groupby("day").size().to_dict()
    assert sizes == {"2026-01-01": 9 + len(TRIV_NAMES), "2026-01-02": 9 + len(TRIV_NAMES), "2026-01-03": 3 + len(TRIV_NAMES)}
    assert len(nulls) == 18 and len(episode_rows) == 9 and all(row["n_days"] == 2 for row in episode_rows)
    ok = frame.loc[frame["eligible"]]
    assert np.allclose(ok.loc[ok["method"].str.startswith("TRIV_days"), "auc"], 0.5)
    b1 = ok.loc[ok["method"].eq("B1_chuan")]
    assert b1["ttd_hit"].isin([True, False]).all() and b1["hashtag_io_ctrl_share_unw"].between(0, 1).all()
    assert not frame["method"].isin(["B1_goc", *TRIV_METHODS[:-1]]).any()


def test_done_episodes_xoa_dot_do_dang(tmp_path, data):
    stream, daily, episodes, _ = data
    days = covered_days(daily, episodes, 1)
    files = dict(per_day=tmp_path / "d.csv", null=tmp_path / "n.csv", per_episode=tmp_path / "e.csv")
    rows, nulls, episode_rows, _ = run_episode(stream, days, "Catalonia", "GOC", "tau_end", W1, T7)
    append_rows(files["per_day"], rows, DAY_COLUMNS)
    append_rows(files["null"], nulls, NULL_COLUMNS)
    append_rows(files["per_episode"], episode_rows, EPISODE_COLUMNS)
    plan = {("Catalonia", "GOC", "tau_end", "1"): {"2026-01-01", "2026-01-02", "2026-01-03"}}
    assert done_episodes(files, plan, W1) == (set(plan), 0)
    pd.read_csv(files["per_episode"], dtype=str, keep_default_na=False).iloc[:-1].to_csv(files["per_episode"], index=False)
    assert done_episodes(files, plan, W1) == (set(), 1)
    assert pd.read_csv(files["per_day"]).empty and pd.read_csv(files["null"]).empty


# R3: ngưỡng 2/3 đọc từ config, tách chuỗi chặt
def test_r3_share_bang_hai_phan_ba_va_raise_khi_sai():
    from fractions import Fraction
    from src.eval.w1 import r3_share
    assert r3_share(W1) == Fraction(2, 3) and isinstance(r3_share(W1), Fraction)
    for bad in ("hai phần ba", "", "2/0 chiến dịch", "3/2 chiến dịch", "/3", None, 0.66):
        with pytest.raises(ValueError):
            r3_share({"r3": {"win_share_min": bad}})
    with pytest.raises(ValueError):
        r3_share({"r3": {}})


# AUC v4: đủ 5 điểm × 2 chiều, Russia_5 từ russia5_summary.json, trùng d1_auc_q25.csv ở ô days_*
def test_v4_auc_du_10_o_va_nguon_russia5():
    from scripts.run_w1_real import load_setup
    from scripts.summarize_w1_real import d1_table, v4_auc
    w1, _, data_paths, _ = load_setup()
    table = v4_auc(w1, data_paths)
    assert table.groupby(["protocol", "campaign"]).size().to_dict() == {(p, c): 10 for p in ("GOC", "VC") for c in ("Catalonia", "Iran_5", "Russia_5", "Thailand")}
    sources = table.groupby("campaign")["v4_source"].unique().map(list).to_dict()
    assert sources["Russia_5"] == ["reports/T9c/russia5_summary.json (auc_q25)"]
    assert all(source[0].startswith("reports/D1/d1_p5_summary.csv") for campaign, source in sources.items() if campaign != "Russia_5")
    russia = table.loc[table["campaign"].eq("Russia_5")]
    assert russia["n_episodes"].eq(6).all() and russia["auc_mean"].between(0, 1).all()
    check = d1_table("d1_auc_q25.csv", data_paths).merge(table, on=["protocol", "campaign", "triv_method"], suffixes=("_d1", ""))
    assert len(check) == 2 * 4 * 4 and np.allclose(check["auc_mean_d1"], check["auc_mean"], atol=1e-12, rtol=0)


# summarize: chỉ ghi lại w1_real_per_episode.csv (giữ cột null cấp đợt), không đụng w1_null_g.csv
def test_summarize_giu_null_dot_va_khong_doi_null_csv(tmp_path, data):
    import hashlib
    from scripts.run_w1_real import VALID_COLUMNS
    from scripts.summarize_w1_real import main as summarize
    stream, daily, episodes, rules = data
    streams = {"GOC": stream, "VC": vc_stream(stream, daily, episodes, 2, rules, 1)}
    units = covered_days(daily, episodes, 1)
    null_path, day_path, ep_path = tmp_path / "w1_null_g.csv", tmp_path / "w1_real_per_day.csv", tmp_path / "w1_real_per_episode.csv"
    pd.DataFrame([dict(zip(SIM_NULL_COLUMNS, ["DS2-v2", "sim0", "clean", "on", "1", "B0_K2", "42", "tau_end", "6", "46", "0.0", "0.05", "0.18", "False", "1000", "0"]))]).to_csv(null_path, index=False)
    ensure_null_schema(null_path)
    valid = []
    for campaign in ("Catalonia", "Iran_5"):
        for protocol, source in streams.items():
            rows, nulls, episode_rows, _ = run_episode(source, units, campaign, protocol, "tau_end", W1, T7)
            append_rows(day_path, rows, DAY_COLUMNS)
            append_rows(null_path, nulls, NULL_COLUMNS)
            append_rows(ep_path, episode_rows, EPISODE_COLUMNS)
            found = w1_day_units(source, units, 5, 5)
            valid.append(found.assign(campaign=campaign, protocol=protocol, role="main", day=found["day"].dt.strftime("%Y-%m-%d"), tau_end=found["tau"].astype(str), floor=0.5))
    pd.concat(valid)[VALID_COLUMNS].to_csv(tmp_path / "w1_valid_days.csv", index=False)
    before = hashlib.sha256(null_path.read_bytes()).hexdigest()
    seeds_before = pd.read_csv(ep_path)
    summarize(["--output-dir", str(tmp_path)])
    assert hashlib.sha256(null_path.read_bytes()).hexdigest() == before
    after = pd.read_csv(ep_path)
    assert list(after.columns) == EPISODE_COLUMNS and set(after["row_kind"]) == {"seed", "seed_mean", "triv"}
    null_cols = ["campaign", "protocol", "episode", "method", "leiden_seed", "g_observed_episode", "g_null_mean_episode", "g_null_p95_episode", "above_p95_episode", "n_days"]
    keep = after.loc[after["row_kind"].eq("seed"), null_cols].sort_values(null_cols[:5]).reset_index(drop=True)
    expected = seeds_before[null_cols].sort_values(null_cols[:5]).reset_index(drop=True)
    pd.testing.assert_frame_equal(keep.astype({"above_p95_episode": str}), expected.astype({"above_p95_episode": str}), check_dtype=False, check_exact=True)
    assert after.loc[after["row_kind"].ne("seed"), null_cols[5:]].isna().all().all()
    assert {"w1_compare.csv", "w1_auc.csv", "w1_loco_choice.csv", "w1_f_r3.json"} <= {p.name for p in tmp_path.iterdir()}
