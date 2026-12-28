"""W1-ext, W1-drop, W1-sim mở rộng: móc, biến thể, B1-score, recall theo mức, chạy tiếp, hash, run.json, LOCO, họ Holm, dòng đọc, điều kiện chạy. Không cần data/."""
import argparse
import copy
import importlib.util
import json
import subprocess

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from test_w1_real import day, make_frame

from scripts import run_w1_ext as re1, run_w1_real as rw, run_w1_sim as rs, run_w1_sim_ext as rx, summarize_w1_ext as sx
from scripts.run_t13 import load_config as load_t13
from src.eval import t7_checkpoints as t7c, w1_extras as wx
from src.eval.p6_variants import vc_stream
from src.eval.protocol_v3 import DESCRIPTIVE, INCONCLUSIVE, LOSE, WIN
from src.eval.seckin_protocol import MODEL_COLUMNS, EpisodeRules, build_events, daily_coverage, make_episodes
from src.eval.t7_checkpoints import iter_campaign_rows, load_config
from src.eval.w1 import covered_days, day_window, load_w1_config, tau_end
from src.graph.time_aware import EdgePairs, prepare_action_pairs

W1, T7, T13 = load_w1_config(), load_config(), load_t13()
CFGS, SIM = re1.load_cfgs(), rx.load_cfg()
COMMON = re1.common_of(CFGS)
BINS = CFGS["ext"]["common"]["extras"]["recall_by_activity"]["bins"]
TIME = ["runtime_s", "day_wall_s"]
MAIN = ["Catalonia", "Iran_5", "Russia_5"]


@pytest.fixture(scope="module")
def data():
    rules, frame = EpisodeRules(), make_frame()
    daily = daily_coverage(frame, rules)
    stream, episodes = make_episodes(frame, daily, rules, 1)
    streams = dict(GOC=stream, VC=vc_stream(stream, daily, episodes, 2, rules, 1))
    return dict(streams=streams, units=covered_days(daily, episodes, 1), source=None)


def run_variant(data, variant, protocol="GOC", hook=None, campaign="Catalonia"):
    w1, t7 = re1.variant_setup(variant, W1, T7, CFGS)
    return rw.run_episode(data["streams"][protocol], data["units"], campaign, protocol, "tau_end", w1, t7, hook)


@pytest.fixture(scope="module")
def full(data):
    return run_variant(data, "full")


@pytest.fixture(scope="module")
def drop_hashtag(data):
    return run_variant(data, "drop_hashtag")


def same_rows(a, b, drop=TIME):
    x, y = (pd.DataFrame(rows).drop(columns=drop, errors="ignore").reset_index(drop=True) for rows in (a, b))
    pd.testing.assert_frame_equal(x, y, check_exact=True)


# 1. Móc không đổi kết quả
@pytest.mark.parametrize("protocol", ["GOC", "VC"])
def test_day_hook_khong_doi_ket_qua(data, protocol):
    rows = dict(b1_score=[], recall=[])
    hook = re1.extras_hook(rows, "full", data["streams"]["GOC"], W1, COMMON)
    for a, b in zip(run_variant(data, "full", protocol)[:3], run_variant(data, "full", protocol, hook)[:3]):
        same_rows(a, b)
    assert len(rows["b1_score"]) == 2 and len(rows["recall"]) == 2 * 3 * 2


@pytest.fixture(scope="module")
def sim_jobs():
    """Data seed 1 nằm ngoài danh sách chính thức, để test không sinh kết quả của W1-sim trước tag."""
    assert 1 not in T13["data_seeds"]
    seed, mean = 1, float(T13["world"]["mean_actions_per_day"])
    specs = [spec for spec in rx.new_specs(SIM) if spec[1] == "sim3" and spec[2] == "seckin_u0"]
    return seed, mean, specs


def test_unit_hook_khong_doi_ket_qua(sim_jobs):
    seed, mean, specs = sim_jobs
    rows = dict(b1_score=[], recall=[])
    plain = rs.run_seed(seed, specs[:1], W1, T13, mean)[0]
    hooked = rs.run_seed(seed, specs[:1], W1, T13, mean, rx.extras_hook(rows, W1, COMMON), rs.NULL_COLUMNS_DAY)[0]
    same_rows(plain[1], hooked[1])
    same_rows(plain[2], [{k: v for k, v in row.items() if k != "window_day_index"} for row in hooked[2]])
    assert list(hooked[2][0]) == rs.NULL_COLUMNS_DAY and len(rows["b1_score"]) == 1 and len(rows["recall"]) == 3


# 2. Biến thể
def test_drop_hashtag_chay_duoc_va_triv_trung_ban_du_lop(full, drop_hashtag):
    a, b = pd.DataFrame(full[0]), pd.DataFrame(drop_hashtag[0])
    assert set(b.loc[~b["method"].str.startswith("TRIV_"), "method"]) == {"B1_chuan", "B0_K2", "B0_K3"}
    b1 = b.loc[b["method"].eq("B1_chuan")]
    assert b1[["hashtag_io_ctrl_share_unw", "hashtag_io_ctrl_share_w", "beta_hashtag"]].isna().all().all()
    pick = lambda frame: frame.loc[frame["method"].str.startswith(("TRIV_", "B0_"))].to_dict("records")  # noqa: E731
    same_rows(pick(a), pick(b))
    assert a.loc[a["method"].eq("B1_chuan") & a["eligible"], "hashtag_io_ctrl_share_unw"].notna().all()


def test_goc_trung_iter_campaign_rows(data):
    rows = pd.DataFrame(run_variant(data, "goc")[0])
    rows = rows.loc[rows["method"].eq("B1_goc") & rows["eligible"]]
    layers = tuple(T7["ds1_layers"])
    columns = ["f1_star", "precision_star", "recall_star", "nmi", "beta_retweet", "beta_hashtag", "beta_mention", "beta_url"]
    for offset in (0, 1):
        part = day_window(data["streams"]["GOC"], day(offset))
        users = part.groupby("accountid")["is_control"].first()
        marks = pd.DataFrame([dict(episode=1, q=np.nan, tau=tau_end(part), n_io=int((~users).sum()), n_ctrl=int(users.sum()), eligible=True)])
        direct = pd.DataFrame(iter_campaign_rows(part, marks, lambda h: build_events(h[MODEL_COLUMNS], layers), "x", T7, layers, [42, 43, 44], progress=lambda _: None))
        direct = direct.loc[direct["method"].eq("B1_goc"), columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows.loc[rows["day"].eq(str(day(offset).date())), columns].reset_index(drop=True), direct, check_dtype=False, check_exact=True)


def test_ngay_khong_con_su_kien_o_lop_con_lai(data):
    """IO và control chỉ dùng hashtag: bỏ lớp hashtag và retweet vẫn chạy, toàn cụm đơn, B1-score bằng 0."""
    stream = data["streams"]["GOC"].copy()
    w1, t7 = re1.variant_setup("drop_hashtag", W1, T7, CFGS)
    t7["ds1_layers"] = ["mention", "url"]
    rows = dict(b1_score=[], recall=[])
    found = rw.run_episode(stream, data["units"], "Catalonia", "GOC", "tau_end", w1, t7, re1.extras_hook(rows, "x", stream, w1, COMMON))
    b1 = pd.DataFrame(found[0]).loc[lambda f: f["method"].eq("B1_chuan") & f["eligible"]]
    assert b1["n_clusters_ge2"].eq(0).all() and all(row["share_zero"] == 1.0 and row["auc"] == 0.5 for row in rows["b1_score"])


# 3. B1-score
def small_graphs():
    a, b, c = nx.Graph(), nx.Graph(), nx.Graph()
    for graph in (a, b, c):
        graph.add_nodes_from(["x", "y", "z", "w"])
    a.add_weighted_edges_from([("x", "y", 2.0), ("y", "z", 1.0)])
    b.add_weighted_edges_from([("x", "z", 4.0)])
    return [a, b, c], dict(a=dict(edges_author=3), b=dict(edges_author=1), c=dict(edges_author=0))


def test_multiplex_strength_tinh_tay_va_doi_thu_tu_lop():
    graphs, info = small_graphs()
    score = wx.multiplex_strength(graphs, info, ["a", "b", "c"])
    assert score.to_dict() == {"x": 2.5, "y": 2.25, "z": 1.75, "w": 0.0}
    turned = wx.multiplex_strength(graphs[::-1], info, ["c", "b", "a"])
    assert turned.reindex(score.index).equals(score)
    empty = wx.multiplex_strength(graphs[2:], info, ["c"])
    assert empty.eq(0).all() and len(empty) == 4


def test_lam_tron_giu_hoa():
    values = pd.Series([0.1 + 0.2, 0.3, 0.0, 1234567.8901234])
    found = wx.round_significant(values, 12)
    assert found[0] == found[1] and found[2] == 0.0 and found[3] == 1234567.89012


def test_b1_score_chi_chieu_high():
    current = pd.DataFrame(dict(accountid=list("abcdefgh"), is_control=[False] * 4 + [True] * 4))
    row = wx.b1_score_row(pd.Series(range(8, 0, -1), index=list("abcdefgh"), dtype=float), current, range(20))
    assert set(row) == set(wx.SCORE_FIELDS) and row["auc"] == 1.0 and row["f1_mean20"] == 1.0 and row["share_zero"] == 0.0
    low = wx.b1_score_row(pd.Series(range(8), index=list("abcdefgh"), dtype=float), current, range(20))
    assert low["auc"] == 0.0 and low["share_zero"] == 1 / 8


# 4. Recall theo mức
def test_recall_theo_muc_bien_va_tong():
    counts = pd.Series({"i1": 1, "i2": 2, "i3": 3, "i4": 4, "i9": 9, "i10": 10, "c1": 5})
    truth = {name for name in counts.index if name.startswith("i")}
    current = pd.DataFrame(dict(accountid=list(counts.index)))
    partition = [{"i1", "i3", "i4", "i10"}, {"i2", "c1"}, {"i9"}]
    row = wx.recall_row(partition, current, truth, counts, BINS, 4 / 6)
    assert [row[key] for key in wx.recall_fields(BINS)] == [1, 2, 2, 1, 1, 1, 1, 1]
    with pytest.raises(AssertionError):
        wx.recall_row(partition, current, truth, counts, BINS, 0.5)


def test_recall_own_goc_khac_nhau_duoi_vc(data):
    rows = dict(b1_score=[], recall=[])
    run_variant(data, "full", "VC", re1.extras_hook(rows, "full", data["streams"]["GOC"], W1, COMMON))
    frame = pd.DataFrame(rows["recall"])
    own, goc = (frame.loc[frame["count_by"].eq(name)] for name in ("own", "goc"))
    assert own["n_io_4_9"].eq(0).all() and own["n_io_2_3"].eq(6).all() and goc["n_io_4_9"].eq(6).all()
    hits = [column for column in frame if column.startswith("n_hit_")]
    assert (own[hits].sum(axis=1).to_numpy() == goc[hits].sum(axis=1).to_numpy()).all()


def test_recall_summary_trung_binh_seed_roi_dot():
    zero = dict.fromkeys(wx.recall_fields(BINS), 0)
    rows = [dict(zero, c="A", episode=1, day=d, leiden_seed=s, n_io_1=2, n_hit_1=h) for d, s, h in (("a", 42, 2), ("b", 42, 1), ("a", 43, 0), ("b", 43, 1))]
    rows.append(dict(zero, c="A", episode=2, day="c", leiden_seed=42, n_io_1=1, n_hit_1=1))
    found = wx.recall_summary(pd.DataFrame(rows), ["c"], "episode", "leiden_seed", BINS)
    assert len(found) == 1 and found.iloc[0][["activity", "recall", "n_units", "n_io_total"]].tolist() == ["1", 0.75, 2, 5]


# 5. Mô phỏng nhiều ngày
def test_sim3_ngat_roi_chay_tiep(tmp_path, sim_jobs):
    seed, _, specs = sim_jobs
    quiet = dict(progress=lambda _: None)
    rx.run_units(tmp_path / "a", specs, [seed], W1, T13, SIM, rs.NULL_COLUMNS_DAY, True, **quiet)
    rx.run_units(tmp_path / "b", specs[:2], [seed], W1, T13, SIM, rs.NULL_COLUMNS_DAY, True, **quiet)
    a, b = rx.files_of(tmp_path / "a"), rx.files_of(tmp_path / "b")
    first = {name: b[name].read_bytes() for name in b}
    for name in ("null_g", "b1_score", "recall"):
        torn = pd.read_csv(a[name], dtype=str, keep_default_na=False).loc[lambda f: f["window_day_index"].eq("5")].head(1)
        torn.to_csv(b[name], mode="a", header=False, index=False)
    rx.run_units(tmp_path / "b", specs, [seed], W1, T13, SIM, rs.NULL_COLUMNS_DAY, True, **quiet)
    for name in a:
        x, y = (pd.read_csv(files[name], dtype=str, keep_default_na=False).drop(columns="runtime_s", errors="ignore") for files in (a, b))
        assert x.equals(y) and set(x["window_day_index"]) == {"1", "3", "5"}
    old = pd.read_csv(pd.io.common.BytesIO(first["per_seed"]), dtype=str)
    now = pd.read_csv(b["per_seed"], dtype=str)
    assert old["runtime_s"].dropna().tolist() == now["runtime_s"].head(len(old)).dropna().tolist()


def test_schema_cu_nhieu_ngay_thi_loi(tmp_path, sim_jobs):
    with pytest.raises(ValueError, match="nhiều ngày"):
        rs.done_units(tmp_path / "p.csv", tmp_path / "n.csv", sim_jobs[2], W1)
    assert rs.done_units(tmp_path / "p.csv", tmp_path / "n.csv", rs.run_specs(W1, T13), W1) == set()
    assert rs.check_null_schema(rx.new_specs(SIM), rs.NULL_COLUMNS_DAY) == rs.UNIT


def test_null_da_commit_van_doc_duoc():
    frame = rw.read_table(re1.ROOT / "reports/W1/w1_null_g.csv", rw.NULL_COLUMNS)
    assert frame["dataset"].eq("DS2-v2").sum() == 1863
    assert (frame["dataset"].eq("real") & frame["mark"].eq("tau_end")).sum() == 11880


# 6. Hash config
def test_hash_config_lf_crlf(tmp_path):
    text = '{\n  "a": 1,\n  "b": {"c": "ô", "d": [1, 2]}\n}\n'
    bodies = dict(lf=text, crlf=text.replace("\n", "\r\n"), gon='{"a":1,"b":{"c":"ô","d":[1,2]}}', thu_tu='{"b": {"d": [1, 2], "c": "ô"}, "a": 1}', khac=text.replace('"a": 1', '"a": 2'), khac_mang=text.replace("[1, 2]", "[2, 1]"))
    for name, body in bodies.items():
        (tmp_path / name).write_bytes(body.encode())
    found = {name: wx.config_sha256(tmp_path / name) for name in bodies}
    assert len({found[name] for name in ("lf", "crlf", "gon", "thu_tu")}) == 1 and len(set(found.values())) == 3
    (tmp_path / "trung").write_text('{"b": {"x": 1, "x": 1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="trùng.*x"):
        wx.config_sha256(tmp_path / "trung")


# 7. run.json
@pytest.mark.parametrize("env", [dict(COMPUTERNAME="MAY-TINH-A", USERNAME="nguoidung"), dict(HOSTNAME="may-chu-b", USER="nguoidung", LOGNAME="nguoidung")])
def test_run_json_khong_lo_thong_tin(tmp_path, env):
    args = argparse.Namespace(command="merge", output_dir=r"D:\Ca nhan\nguoidung\W1_ext", work_dir="C:/w/w1_work")
    payload = dict(args={k: str(v) for k, v in wx.clean_args(args).items()}, created="2026-12-27T10:00:00+00:00")
    wx.write_json(tmp_path / "ok.json", payload, env)
    assert "nguoidung" not in (tmp_path / "ok.json").read_text(encoding="utf-8")
    bad = [r"D:\x", "C:/x", "/home/ai/x", "/Users/ai", env.get("COMPUTERNAME") or env["HOSTNAME"], "NguoiDung"]
    for value in bad:
        with pytest.raises(SystemExit):
            wx.write_json(tmp_path / "bad.json", dict(x=value), env)
    assert not (tmp_path / "bad.json").exists()


def test_run_json_cua_phan_va_moi_truong(tmp_path):
    store = wx.PartStore(tmp_path / "p", {"t": ("b1", ["episode", "v"])}, dict(commit="c"))
    store.save(info=wx.environment(), complete=True)
    text = (tmp_path / "p" / "run.json").read_text(encoding="utf-8")
    assert "executable" not in text and str(tmp_path) not in text


# 8. LOCO
def test_loco_tinh_lai_trung_config():
    pool = set(COMMON and wx.resolve_refs(CFGS["ext"]["triv_loco"]["pool"]))
    assert not pool & set(re1.new_campaigns(CFGS))
    choices = re1.triv_choice(CFGS)
    assert len(choices) == 8 and set(choices.values()) == {("actions_per_active_day", "low")}


def test_thu_tu_b2_loco_trung_config_va_ung_vien_ke_tiep():
    orders = re1.b2_orders(CFGS)
    assert {key: tuple(value) for key, value in orders.items()} == {(loco, protocol): tuple(order) for loco, item in CFGS["ext"]["b2"]["fallback_order"].items() for protocol, order in item.items()}
    applicable = dict.fromkeys(orders[("B2_LOCO", "GOC")], True)
    assert re1.b2_choice(orders, applicable, "B2_LOCO", "GOC") == "hseq_L6"
    assert re1.b2_choice(orders, dict(applicable, hseq_L6=False, hseq_L5=False), "B2_hseq_LOCO", "GOC") == "hseq_L3"
    assert re1.b2_choice(orders, dict.fromkeys(applicable, False), "B2_LOCO", "GOC") is None


# 9. Họ Holm
def ext_table(verdicts=None, na=()):
    """Bảng so sánh giả của W1-ext: verdicts {(pair, chiến dịch, giao thức): verdict}, mặc định 'thua'."""
    rows = []
    for family in ("H1", "H2"):
        for method, ref in CFGS["ext"]["holm"][family]["pairs"]:
            for campaign in re1.new_campaigns(CFGS):
                for protocol in re1.PROTOCOLS:
                    pair, main = f"{method} - {ref}", campaign in CFGS["ext"]["campaigns"]["verdict"]
                    ok = (pair, campaign, protocol) not in na
                    row = sx.blank([*sx.REAL_KEY, *sx.STATS], family=sx.holm_family(family, campaign, CFGS["ext"]["campaigns"]["verdict"]), pair=pair, method=method, ref=ref, campaign=campaign, protocol=protocol, applicable=ok, verdict=(verdicts or {}).get((pair, campaign, protocol), LOSE) if ok else sx.NA, p=0.01 if ok else np.nan)
                    rows.append(row if main else sx.describe_only(row, True))
    return sx.with_holm(rows, [*sx.REAL_KEY, *sx.STATS], ["family", "pair"])


def test_holm_ext_so_o_va_o_khong_ap_dung():
    pair = "B2_hseq_LOCO - TRIV_LOCO"
    table = ext_table(na={(pair, "Bangladesh", "VC")})
    inside = table.loc[table["family"].ne("")]
    assert inside.groupby(["family", "pair"]).size().eq(4).all() and inside.groupby("family")["pair"].nunique().to_dict() == {"H1": 1, "H2": 5}
    sizes = inside.dropna(subset=["p_holm"]).groupby("pair")["holm_m"].first()
    assert sizes[pair] == 3 and sizes.drop(pair).eq(4).all()
    assert table.loc[table["family"].eq(""), ["p", "p_holm", "holm_m"]].isna().all().all()


def test_holm_drop_so_o():
    table = drop_table()
    inside = table.loc[table["family"].eq("H4")]
    assert inside.groupby("pair")["holm_m"].agg(["size", "first"]).eq(6).all().all() and inside["pair"].nunique() == 10
    assert table.loc[table["campaign"].eq("Thailand"), "p_holm"].isna().all()


def test_ho_mo_phong():
    counts, outside = {}, 0
    for _, scenario, mode, _, day_index in rx.new_specs(SIM):
        for name in ("H6", "H7", "H8"):
            for method in ("B1_chuan", "B1_goc", "B0_K2"):
                for leiden in (42, 43):
                    family = sx.sim_family(name, scenario, mode, day_index, leiden, 42, method, SIM)
                    counts[family] = counts.get(family, 0) + 1
                    outside += family == "" and method != "B1_chuan"
    assert {name: counts[name] for name in ("H6", "H7", "H8")} == {name: SIM["holm"][name]["cells"] for name in ("H6", "H7", "H8")} and outside == 13 * 3 * 2 * 2


# 10. Dòng đọc
def config_ids():
    drop, sim = CFGS["drop"]["readings"], SIM["readings"]
    rows = [*CFGS["ext"]["readings"]["b1"], *drop["drop_hashtag"], *drop["drop_other"]["rows"], *drop["goc"]["rows"], *sim["sim1_sim2"], *sim["sim3"]["rows"]]
    return [row["id"] for row in rows]


def test_moi_id_co_dung_mot_nhanh():
    ids = config_ids()
    assert len(ids) == len(set(ids)) and set(ids) == set(sx.RULES)


def test_doc_w1_ext():
    pair, key = "B1_chuan - TRIV_LOCO", lambda c, p: ("B1_chuan - TRIV_LOCO", c, p)
    read = lambda **kw: sx.reading_ext(ext_table(**kw), CFGS["ext"])  # noqa: E731
    assert read()["b1"]["id"] == "ext_all_lose"
    assert read(verdicts={key("Bangladesh", "VC"): INCONCLUSIVE})["b1"]["id"] == "ext_mixed"
    won = read(verdicts={key("Bangladesh", "VC"): WIN})
    assert won["b1"]["id"] == "ext_win" and won["b1"]["report_gvhd"] and set(won["b1"]["cells"]) == {"Ghana_Nigeria GOC", "Ghana_Nigeria VC", "Bangladesh GOC", "Bangladesh VC"}
    b2 = "B2_coRT_LOCO - TRIV_LOCO"
    found = read(verdicts={(b2, "Ghana_Nigeria", "GOC"): INCONCLUSIVE}, na={(b2, "Bangladesh", "VC")})["b2"]["B2_coRT_LOCO"]
    assert found["read"] == "B2_coRT_LOCO thua TRIV ở 2/3 ô có áp dụng; 1 ô không áp dụng." and found["n_inconclusive"] == 1 and not found["if_win"]
    assert read(verdicts={(b2, "Ghana_Nigeria", "GOC"): WIN})["b2"]["B2_coRT_LOCO"]["if_win"] and pair


def drop_table(verdicts=None, variants=None, weak=()):
    """Bảng so sánh giả của W1-drop; mặc định thua TRIV và không kết luận so với B1 đủ lớp. weak: {(biến thể, chiến dịch, giao thức): cột đổi} làm ô không đủ điều kiện NH45."""
    rows = []
    for variant in variants or CFGS["drop"]["run_order"]:
        for ref in ("TRIV_LOCO", "B1_full"):
            for campaign in [*MAIN, "Thailand"]:
                for protocol in re1.PROTOCOLS:
                    verdict = (verdicts or {}).get((variant, ref, campaign, protocol), LOSE if ref == "TRIV_LOCO" else INCONCLUSIVE)
                    row = sx.blank([*sx.REAL_KEY, *sx.STATS], family=sx.holm_family("H4", campaign, MAIN), pair=f"{variant} - {ref}", method=variant, ref=ref, campaign=campaign, protocol=protocol, applicable=True, verdict=verdict, p=0.01)
                    rows.append(row if campaign in MAIN else sx.describe_only(row, False))
    table = sx.with_holm(rows, [*sx.REAL_KEY, *sx.STATS], ["family", "pair"]).assign(p_holm=lambda f: f["p_holm"].where(f["p_holm"].isna(), 0.03), ci_dependent=False)
    for (variant, campaign, protocol), change in dict(weak).items():
        table.loc[table["pair"].eq(f"{variant} - B1_full") & table["campaign"].eq(campaign) & table["protocol"].eq(protocol), list(change)] = list(change.values())
    return table


@pytest.mark.parametrize("variant,prefix", [("drop_hashtag", "hashtag"), ("drop_retweet", "layer"), ("drop_mention", "layer"), ("drop_url", "layer")])
def test_doc_w1_drop(variant, prefix):
    read = lambda verdicts=None: sx.reading_drop(drop_table(verdicts), CFGS["drop"])  # noqa: E731
    full_win = {(variant, "B1_full", "Iran_5", "VC"): WIN}
    assert read()[variant]["id"] == f"{prefix}_not_cause"
    found = read(full_win)[variant]
    assert found["id"] == f"{prefix}_beats_full" and (prefix == "hashtag" or found["read"] == f"Lớp {variant[5:]} làm giảm điểm của B1 ở ô Iran_5 VC.")
    both = read({**full_win, (variant, "TRIV_LOCO", "Catalonia", "GOC"): INCONCLUSIVE})
    assert both[variant]["id"] == f"{prefix}_not_lose" and both["layer_summary"]["layers"] == [variant]


@pytest.mark.parametrize("change", [dict(p_holm=0.05), dict(p_holm=0.0625), dict(ci_dependent=True)])
@pytest.mark.parametrize("variant,prefix", [("drop_hashtag", "hashtag"), ("drop_url", "layer")])
def test_nh45_o_vuot_khong_du_dieu_kien(variant, prefix, change):
    won = {(variant, "B1_full", "Russia_5", protocol): WIN for protocol in re1.PROTOCOLS}
    found = sx.reading_drop(drop_table(won, weak={(variant, "Russia_5", protocol): change for protocol in re1.PROTOCOLS}), CFGS["drop"])[variant]
    assert found["id"] == f"{prefix}_weak" and not found["report_gvhd"]
    assert found["read"] == f"Có dấu hiệu lớp {variant[5:]} làm giảm điểm ở ô Russia_5 GOC, Russia_5 VC, chưa đủ bằng chứng."
    assert (found["cells_qualified"], found["cells_weak"]) == ([], ["Russia_5 GOC", "Russia_5 VC"]) and "có dấu hiệu, chưa đủ bằng chứng" in found["lists"]["cells_weak"]


@pytest.mark.parametrize("variant,prefix", [("drop_hashtag", "hashtag"), ("drop_url", "layer")])
def test_nh45_co_ca_hai_loai_o(variant, prefix):
    """Câu đọc chỉ nêu ô đủ điều kiện; ô còn lại chỉ ở cells_weak."""
    won = {(variant, "B1_full", campaign, "GOC"): WIN for campaign in ("Iran_5", "Russia_5")}
    found = sx.reading_drop(drop_table(won, weak={(variant, "Russia_5", "GOC"): dict(p_holm=0.0625)}), CFGS["drop"])[variant]
    assert found["id"] == f"{prefix}_beats_full" and "Russia_5" not in found["read"] and (prefix == "hashtag" or "ở ô Iran_5 GOC." in found["read"])
    assert (found["cells_qualified"], found["cells_weak"]) == (["Iran_5 GOC"], ["Russia_5 GOC"])
    none = sx.reading_drop(drop_table(), CFGS["drop"])[variant]
    assert none["id"] == f"{prefix}_not_cause" and none["cells_qualified"] == none["cells_weak"] == []


def test_nh45_ci_check_giu_hai_dieu_kien():
    """Thay bằng verdict_t: ô ci_dependent vẫn không đủ điều kiện, nên chỉ có thể rơi vào dòng 'weak'."""
    table = drop_table()
    here = table["pair"].eq("drop_hashtag - B1_full") & table["campaign"].eq("Iran_5") & table["protocol"].eq("GOC")
    line = sx.checked_drop(table.assign(verdict_t=table["verdict"].mask(here, WIN), ci_dependent=here), CFGS["drop"])["drop_hashtag"]
    assert line["id"] == "hashtag_not_cause" and line["ci_check"]["id_t"] == "hashtag_weak" and line["ci_check"]["changed"]


def test_doc_goc_va_cau_khong_lop_don_le():
    found = sx.reading_drop(drop_table(), CFGS["drop"])
    assert found["goc"]["id"] == "goc_all_lose" and "không lớp đơn lẻ nào" in found["layer_summary"]["read"]
    assert sx.reading_drop(drop_table({("goc", "TRIV_LOCO", "Iran_5", "GOC"): WIN}), CFGS["drop"])["goc"]["id"] == "goc_mixed"
    only = sx.reading_drop(drop_table(variants=["drop_hashtag"]), CFGS["drop"])
    assert set(only) == {"drop_hashtag"}


def sim_tables(u0=WIN, h0=WIN, short=(), g_u0="vượt", g_h0="vượt", g_clean="vượt", g_short=False):
    rows = [dict(family="H6", scenario=scenario, mode=mode, verdict=verdict, n_valid_seeds=12 if (scenario, mode) in short else 30, insufficient_seeds=(scenario, mode) in short) for scenario in ("sim1", "sim2") for mode, verdict in (("seckin_u0", u0), ("seckin_h0", h0))]
    gx = [dict(family="H8", scenario="sim3", mode=mode, verdict=verdict, insufficient_seeds=g_short and mode == "clean") for mode, verdict in (("clean", g_clean), ("seckin_u0", g_u0), ("seckin_h0", g_h0))]
    return pd.DataFrame(rows), pd.DataFrame(gx)


def test_doc_sim1_sim2():
    read = lambda **kw: {name: item["id"] for name, item in sx.reading_sim(*sim_tables(**kw), SIM).items()}  # noqa: E731
    assert read()["sim1"] == "sim_both"
    assert read(h0=INCONCLUSIVE)["sim1"] == "sim_uniform_only"
    assert read(u0=LOSE)["sim2"] == "sim_hashtag_only"
    assert read(u0=INCONCLUSIVE, h0=LOSE)["sim1"] == "sim_none"
    short = read(short={("sim1", "seckin_h0")})
    assert short["sim1"] == "sim_insufficient" and short["sim2"] == "sim_both"


def test_du_30_seed_ma_khong_ket_luan_thi_doc_sim_none():
    found = sx.reading_sim(*sim_tables(u0=INCONCLUSIVE, h0=INCONCLUSIVE), SIM)
    assert found["sim1"]["id"] == found["sim2"]["id"] == "sim_none" and found["sim1"]["report_gvhd"]


def test_doc_sim3():
    read = lambda **kw: sx.reading_sim(*sim_tables(**kw), SIM)["sim3"]  # noqa: E731
    assert read()["id"] == "sim3_both"
    one = read(g_h0="chưa kết luận")
    assert one["id"] == "sim3_one" and "rút đều theo ngày" in one["read"]
    none = read(g_u0="dưới", g_h0="chưa kết luận")
    assert none["id"] == "sim3_none" and none["note"] and not read(g_u0="dưới", g_h0="dưới", g_clean="dưới")["note"]
    assert read(g_short=True)["id"] == "sim3_insufficient"


def test_hieu_duoi_1e12_khong_doi_verdict():
    rule = COMMON["compare"]
    base = pd.Series(np.linspace(0.2, 0.6, 8), index=range(8))
    noise = sx.snap_compare(base + 5e-13, base, rule)
    assert noise["mean_d"] == 0.0 and noise["verdict"] == INCONCLUSIVE and noise["n_zero"] == 8 and noise["p"] == 1.0
    assert sx.excess_row(pd.Series([5e-13] * 8), COMMON)["verdict"] == "chưa kết luận"
    assert sx.snap_compare(base + 0.1, base, rule)["verdict"] == WIN and sx.snap_compare(base[:4] - 0.1, base[:4], rule)["verdict"] == DESCRIPTIVE


@pytest.fixture(scope="module")
def sim_out(tmp_path_factory):
    """W1-sim giả: 30 data seed (sim1 seckin_h0 chỉ 12 seed hợp lệ), B1 hơn TRIV rõ ở seckin_u0."""
    out, rng, per, null = tmp_path_factory.mktemp("sim"), np.random.default_rng(0), [], []
    for _, scenario, mode, p1, d in rx.new_specs(SIM):
        for i, seed in enumerate(T13["data_seeds"]):
            ok = not (scenario == "sim1" and mode == "seckin_h0" and i >= 12)
            unit = dict(scenario=scenario, mode=mode, p1_methods=p1, window_day_index=d, data_seed=seed, eligible=ok)
            level = 0.8 if mode == "seckin_u0" else 0.4
            for method in ("B1_goc", "B1_chuan", "B0_K2", "B0_K3"):
                for leiden in (42, 43, 44):
                    per.append(sx.blank(rs.PER_SEED_COLUMNS, **unit, method=method, leiden_seed=leiden, f1_star=level + rng.normal(0, 0.02) if ok else np.nan))
                    if ok and method != "B1_goc":
                        null.append(sx.blank(rs.NULL_COLUMNS_DAY, **{k: v for k, v in unit.items() if k != "eligible"}, dataset="DS2-v2", method=method, leiden_seed=leiden, g_observed=0.5 + rng.normal(0, 0.02), g_null_mean=0.1))
            per += [sx.blank(rs.PER_SEED_COLUMNS, **unit, method=method, f1_star=0.4 if ok else np.nan) for method in rs.TRIV_W1]
    pd.DataFrame(per).to_csv(out / SIM["outputs"]["per_seed"], index=False)
    pd.DataFrame(null).to_csv(out / SIM["outputs"]["null_g"], index=False)
    recall = [dict(dict.fromkeys(rx.recall_columns(SIM), 0), scenario="sim1", mode="seckin_u0", p1_methods="on", window_day_index=1, data_seed=1, leiden_seed=42, count_by="own", n_io_1=2, n_hit_1=1)]
    pd.DataFrame(recall).to_csv(out / SIM["outputs"]["recall"], index=False)
    return out


@pytest.fixture(scope="module")
def sim_result(sim_out):
    return sx.summarize_sim(sim_out, SIM)


def test_tong_hop_sim_co_thieu_seed_va_sim3(sim_result):
    tables, reading = sim_result
    table, gx = tables["compare"], tables["g_excess"]
    assert {"n_valid_seeds", "insufficient_seeds"} <= set(table) & set(gx)
    short = table.loc[table["scenario"].eq("sim1") & table["mode"].eq("seckin_h0")]
    assert short["n_valid_seeds"].eq(12).all() and short["insufficient_seeds"].all()
    assert table.loc[table["family"].eq("H6"), "holm_m"].tolist() == [4] * 4 and gx.loc[gx["family"].eq("H7"), "holm_m"].tolist() == [4] * 4 and gx.loc[gx["family"].eq("H8"), "holm_m"].tolist() == [3] * 3
    sim3 = table.loc[table["scenario"].eq("sim3")]
    assert sim3["verdict"].eq(DESCRIPTIVE).all() and sim3["p_holm"].isna().all()
    assert gx.loc[gx["method"].str.startswith("B0"), "p_holm"].isna().all()
    assert reading["sim1"]["id"] == "sim_insufficient" and reading["sim2"]["id"] == "sim_uniform_only" and reading["sim3"]["id"] == "sim3_both"


def test_f1_theo_dot_trung_ban_da_commit():
    day_table = re1.read_day(re1.ROOT / "reports/W1/w1_real_per_day.csv")
    day_table = day_table.loc[day_table["mark"].eq("tau_end")]
    old = pd.read_csv(re1.ROOT / "reports/W1/w1_real_per_episode.csv").loc[lambda f: f["mark"].eq("tau_end")]
    for campaign in MAIN:
        for protocol in re1.PROTOCOLS:
            new = sx.episode_f1(sx.cell(day_table, campaign, protocol), "B1_chuan")
            ref = sx.episode_series(sx.cell(old, campaign, protocol), "B1_chuan", "seed_mean").sort_index()
            assert list(new.index) == list(ref.index) and np.allclose(new, ref, atol=1e-12, rtol=0)


# 11. Điều kiện chạy, chạy tiếp, merge
PART = {"t": ("b1", ["episode", "v"])}


def make_part(directory, identity, episodes=(1, 2), complete=True):
    store = wx.PartStore(directory, PART, identity)
    for episode in episodes:
        store.add("b1", episode, dict(t=[dict(episode=episode, v=0.5), dict(episode=episode, v=0.25)]), 1.0)
    store.save(complete=complete, gates=dict(G=dict(passed=True)))
    return store


def test_part_store_chay_tiep(tmp_path):
    ident = dict(commit="c", config_sha256=dict(a="1"))
    make_part(tmp_path / "p", ident, complete=False)
    with (tmp_path / "p" / "t.csv").open("a", newline="") as handle:
        handle.write("3,0.1\r\n4,")
    store = wx.PartStore(tmp_path / "p", PART, ident)
    assert store.done == {("b1", "1"), ("b1", "2")} and store.read("t")["episode"].tolist() == ["1", "1", "2", "2"]
    store.read("t").iloc[:-1].to_csv(tmp_path / "p" / "t.csv", index=False)
    assert wx.PartStore(tmp_path / "p", PART, ident).done == {("b1", "1")}
    for wrong in (dict(ident, commit="d"), dict(ident, config_sha256=dict(a="2"))):
        with pytest.raises(SystemExit, match="TỪ CHỐI chạy tiếp"):
            wx.PartStore(tmp_path / "p", PART, wrong)


def test_merge_tu_choi(tmp_path):
    ident = dict(commit="c", config_sha256=dict(a="1"))
    merge = lambda *names, identity=ident: wx.merge_parts([tmp_path / name for name in names], {"t": PART["t"][1]}, {"t": ["episode", "v"]}, identity)  # noqa: E731
    make_part(tmp_path / "a", ident)
    make_part(tmp_path / "b", ident, episodes=(3,))
    frames, runs = merge("a", "b")
    assert len(frames["t"]) == 6 and len(runs) == 2
    for identity in (dict(ident, commit="d"), dict(ident, config_sha256=dict(a="2"))):
        with pytest.raises(SystemExit, match="khác"):
            merge("a", identity=identity)
    make_part(tmp_path / "dup", ident, episodes=(2,))
    with pytest.raises(SystemExit, match="trùng khóa"):
        merge("a", "dup")
    with pytest.raises(SystemExit, match="thiếu phần"):
        merge("a", "khong_co")
    make_part(tmp_path / "half", ident, complete=False)
    with pytest.raises(SystemExit, match="chưa xong"):
        merge("half")
    make_part(tmp_path / "gate", ident).save(gates=dict(G=dict(passed=False)))
    with pytest.raises(SystemExit, match="cổng chưa đạt"):
        merge("gate")
    frame = pd.read_csv(tmp_path / "b" / "t.csv", dtype=str)
    frame.iloc[:1].to_csv(tmp_path / "b" / "t.csv", index=False)
    with pytest.raises(SystemExit, match="dòng"):
        merge("a", "b")
    with pytest.raises(SystemExit, match="số dòng"):
        wx.check_counts(dict(per_day=5), dict(per_day=6))


def test_ghep_nhieu_bien_the_khong_trung_khoa(tmp_path, monkeypatch, data, full):
    """Hai biến thể của cùng chiến dịch × giao thức ghép được: mọi bảng phân biệt biến thể, valid_days chỉ có ở chiến dịch mới."""
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: committed_like(full))
    ident, tables = dict(commit="c"), re1.tables_of(CFGS)
    for variant in ("drop_hashtag", "goc"):
        w1, t7 = re1.variant_setup(variant, W1, T7, CFGS)
        store = wx.PartStore(tmp_path / variant, tables, ident)
        valid = re1.valid_table(data["streams"]["GOC"], data["units"], "Catalonia", "GOC", w1)
        re1.run_b1_part(store, variant, "Catalonia", "GOC", data, valid, w1, t7, COMMON, True)
        store.save(complete=True, gates=re1.finish_gates(store, variant, "Catalonia", "GOC", valid, {}, CFGS, 1e-9))
    frames, _ = wx.merge_parts([tmp_path / "drop_hashtag", tmp_path / "goc"], {name: columns for name, (_, columns) in tables.items()}, re1.MERGE_KEYS, ident)
    assert {name: len(frame) for name, frame in frames.items()} == dict(per_day=14, null_g=12, per_episode=6, valid_days=0, b1_score=4, recall=24, b2_per_unit=0, b2_null_g=0)


def test_gate_compare_bao_rieng_beta():
    old = pd.DataFrame(dict(k=["1.0", "2.0"], f1_star=["0.5", ""], beta_url=["1.0", "2.0"], name=["a", "b"]))
    new = pd.DataFrame(dict(k=["2", "1"], f1_star=["", "0.5"], beta_url=["2.0", "1.0"], name=["b", "a"]))
    columns = ["f1_star", "beta_url", "name"]
    compare = lambda frame: wx.gate_compare(frame, old, ["k"], columns, 1e-9)  # noqa: E731
    assert compare(new)["passed"]
    beta = compare(new.assign(beta_url=["2.0", "1.1"]))
    assert not beta["passed"] and beta["note"] == "chỉ lệch beta" and beta["failed"] == {"beta_url": 1}
    assert compare(new.assign(f1_star=["0.1", "0.5"]))["note"] == "lệch cả cột khác beta"
    assert compare(new.head(1))["note"] == "tập khóa khác" and compare(new.assign(name=["x", "a"]))["failed"] == {"name": 1}


def test_bang_doi_chieu_g4_g2_du_dong_va_khoa_duy_nhat(tmp_path):
    """So CSV đã commit với chính nó qua mã của cổng: đúng số dòng của config, khóa duy nhất, đủ cột."""
    total = dict(per_day=0, per_episode=0, null_g=0)
    for campaign in CFGS["ext"]["campaigns"]["gate"]:
        for protocol in re1.PROTOCOLS:
            found = re1.gate_full(re1.reference(campaign, protocol), campaign, protocol, 1e-9)
            assert all(item["passed"] for item in found.values())
            for name in total:
                total[name] += found[name]["n_rows"]
    assert list(total.values()) == list(CFGS["ext"]["gates"]["G4"]["rows"].values()) and "G1" not in CFGS["ext"]["gates"]
    null = pd.read_csv(re1.ROOT / "reports/W1/w1_null_g.csv", dtype=str, keep_default_na=False)
    null.loc[null["dataset"].eq("DS2-v2"), rs.NULL_COLUMNS].to_csv(tmp_path / "null_g.csv", index=False)
    (tmp_path / "per_seed.csv").write_bytes((re1.ROOT / "reports/W1/w1_sim_per_seed.csv").read_bytes())
    found = rx.gate_old(tmp_path, 1e-9)
    assert all(item["passed"] for item in found.values()) and [item["n_rows"] for item in found.values()] == list(SIM["gates"]["G2"]["rows"].values())


def committed_like(result):
    """Ba bảng dạng chuỗi như reference(), từ một lượt run_episode của bản đủ lớp."""
    return dict(per_day=wx.as_text(result[0], rw.DAY_COLUMNS), null_g=wx.as_text(result[1], rw.NULL_COLUMNS), per_episode=wx.as_text(result[2], rw.EPISODE_COLUMNS))


@pytest.mark.parametrize("variant", ["drop_hashtag", "drop_retweet", "goc"])
def test_cong_g5(monkeypatch, data, full, variant):
    found = run_variant(data, variant)[:3]
    gate = lambda: re1.gate_drop(*found, "Catalonia", "GOC", 1, 1e-9)  # noqa: E731
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: committed_like(full))
    assert all(item["passed"] and item["n_rows"] > 0 for item in gate().values())
    for table, method, column in (("per_day", "TRIV_first_seen", "auc"), ("per_day", "TRIV_first_seen", "role"), ("per_day", "B0_K2", "f1_star"), ("null_g", "B0_K3", "g_null_p95"), ("per_episode", "B0_K2", "g_null_mean_episode")):
        old = committed_like(full)
        old[table].loc[old[table].index[old[table]["method"].eq(method)][0], column] = "0.123"
        monkeypatch.setattr(re1, "reference", lambda campaign, protocol, old=old: old)
        result = gate()
        assert result.pop(table)["failed"] == {column: 1} and all(item["passed"] for item in result.values())
    assert {row["method"] for rows in found for row in re1.without_gate_rows(rows)} == {"B1_goc" if variant == "goc" else "B1_chuan"}


def test_cong_g5_dot_khong_co_ngay_hop_le(monkeypatch, full):
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: {name: frame.iloc[:0] for name, frame in committed_like(full).items()})
    assert all(item["passed"] for item in re1.gate_drop([], [], [], "Catalonia", "GOC", 1, 1e-9).values())


def test_b2_day_dung_tap_cau_hinh():
    setup, specs = re1.b2_setup(CFGS)
    assert len(specs) == 9 and all(spec["clusterings"] == ("leiden",) for spec in specs.values()) and "coRT_repo" not in specs


# 12. Config
def test_tham_chieu_phan_giai_duoc():
    for cfg in (*CFGS.values(), SIM):
        text = json.dumps(wx.resolve_refs(cfg))
        assert '"file": "configs/w1.json", "key"' not in text
        assert all((wx.ROOT / name).is_file() for name in wx.referenced_configs(cfg))
    assert COMMON["compare"]["delta"] == 0.03 and COMMON["compare"]["zero_tol"] == 1e-12 and COMMON["compare"]["min_valid_seeds"] == 20
    assert COMMON["g_excess"]["rule"] == dict(n_boot=2000, bootstrap_seed=42, ci=0.95, min_episodes=5)


def test_khoi_common_giong_nhau_va_duong_dan():
    commons = [cfg["common"] for cfg in (*CFGS.values(), SIM)]
    assert commons[0] == commons[1] == commons[2]
    assert commons[0]["gates"]["machine"]["labels"] == ["may_khoa"] and {"revision", "revision_2", "seen", "not_seen"} <= set(commons[0]["locked"]) and "ci_t" in commons[0]["tests"]
    assert wx.resolve_refs(CFGS["drop"]["b0"]) == W1["methods"]["b0"]
    for cfg in (*CFGS.values(), SIM):
        assert cfg["outputs"]["dir_key"] in re1.PATHS


def test_so_dong_ky_vong_khop_cong_thuc():
    days, seeds = CFGS["ext"]["expected_days"], 3
    rows = [days[name] for name in re1.new_campaigns(CFGS)]
    covered, valid, episodes = (2 * sum(row[i] for row in rows) for i in range(3))
    expected = CFGS["ext"]["expected_rows"]
    assert expected["per_day"] == valid * 20 + (covered - valid) * 14 and expected["null_g"] == valid * 9 and expected["per_episode_seed"] == episodes * 9
    assert expected["b2_per_unit"] == valid * 9 * seeds and expected["b1_score"]["new"] == valid and expected["recall"]["new"] == valid * seeds * 2
    assert SIM["expected_rows"]["cells"] == len(rx.new_specs(SIM)) and SIM["expected_rows"]["per_seed_if_all_valid"] == 390 * 23


# 13. Cách lưu cặp (pair_store)
def day_events(data, protocol="GOC"):
    stream = day_window(data["streams"][protocol], data["units"]["day"].iloc[0])
    return build_events(stream[MODEL_COLUMNS], tuple(T7["ds1_layers"])), tau_end(stream)


@pytest.mark.parametrize("protocol", ["GOC", "VC"])
def test_pair_store_table_trung_prepare_action_pairs(data, protocol):
    events, tau = day_events(data, protocol)
    found = t7c.checkpoint_pairs(events, T7["ds1_layers"], tau, "table")
    assert list(found) == list(T7["ds1_layers"]) and sum(map(len, found.values())) > 0
    for layer, pairs in found.items():
        pd.testing.assert_frame_equal(pairs, prepare_action_pairs(events, layer, keep_zero=True, with_time=True), check_exact=True)


@pytest.mark.parametrize("value", ["bang", "", None, "EDGES", True])
def test_pair_store_la_thi_loi(data, value):
    events, tau = day_events(data)
    with pytest.raises(ValueError, match="pair_store"):
        t7c.checkpoint_pairs(events, T7["ds1_layers"], tau, value)
    with pytest.raises(ValueError, match="pair_store"):
        rw.run_episode(data["streams"]["GOC"], data["units"], "Catalonia", "GOC", "tau_end", W1, T7, pair_store=value)


def old_code(path, name, folder, commit="304dd138f868a249e2e937ff53377c05e73bbb6e"):
    """Tệp mã tại một commit cũ (mặc định: trước khi thêm pair_store), nạp thành module riêng."""
    text = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=re1.ROOT, capture_output=True, check=True).stdout
    (folder / f"{name}.py").write_bytes(text)
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("protocol", ["GOC", "VC"])
def test_pair_store_mac_dinh_trung_truoc_khi_sua(tmp_path, monkeypatch, data, protocol):
    folder = tmp_path / "a" / "b"
    folder.mkdir(parents=True)
    old_t7, old_real = old_code("src/eval/t7_checkpoints.py", "t7_old", folder), old_code("scripts/run_w1_real.py", "w1_real_old", folder)
    monkeypatch.setattr(old_real, "iter_campaign_rows", old_t7.iter_campaign_rows)
    args = (data["streams"][protocol], data["units"], "Catalonia", protocol, "tau_end", W1, T7)
    for before, default, named in zip(old_real.run_episode(*args)[:3], rw.run_episode(*args)[:3], rw.run_episode(*args, pair_store="edges")[:3]):
        same_rows(before, default)
        same_rows(before, named)
    events, tau = day_events(data, protocol)
    assert all(isinstance(pairs, EdgePairs) for pairs in t7c.checkpoint_pairs(events, T7["ds1_layers"], tau).values())


@pytest.mark.parametrize("deltas", [[0, 3, 11], [7], [0, 0], [1, 60, 61, 400, 401, 1200]])
def test_pair_store_lop_mot_canh_cung_canh_va_phan_hoach(deltas):
    """Không so β: β có thể khác, và khác hay không phụ thuộc hệ điều hành."""
    rows = [dict(user_id=user, timestamp=time, action_type="url", content_id=f"c{index}") for index, delta in enumerate(deltas) for user, time in (("a", 10), ("b", 10 + delta))]
    events, nodes, tau = pd.DataFrame(rows), ["a", "b", "c", "d"], pd.Timestamp("1970-01-02", tz="UTC")
    found = {}
    for store in t7c.PAIR_STORES:
        pairs = t7c.checkpoint_pairs(events, ["url"], tau, store)
        graphs, info = t7c.build_b1_graphs(pairs, nodes, True, tau, tuple(T7["beta_bounds"]), T7["community_seeds"][0], T7["edge_tolerance"], T7["brent_xatol"])
        partitions = [{frozenset(group) for group in t7c.leiden_multiplex(graphs, nodes, seed, [info["url"]["edges_author"]])} for seed in (42, 43, 44)]
        found[store] = ([set(map(frozenset, graph.edges)) for graph in graphs], info["url"]["edges_author"], partitions)
    assert found["edges"] == found["table"] and found["table"][0] == [{frozenset("ab")}]


@pytest.fixture
def stores(monkeypatch):
    """Ghi lại pair_store mà checkpoint_pairs nhận được."""
    seen, original = [], t7c.checkpoint_pairs

    def spy(events, layers, tau, pair_store="edges"):
        seen.append(pair_store)
        return original(events, layers, tau, pair_store)

    monkeypatch.setattr(t7c, "checkpoint_pairs", spy)
    return seen


@pytest.mark.parametrize("variant", re1.variants_of(CFGS))
def test_run_w1_ext_truyen_pair_store(tmp_path, monkeypatch, data, full, stores, variant):
    assert len(re1.variants_of(CFGS)) == 6
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: committed_like(full))
    monkeypatch.setattr(re1, "gate_full", lambda *_: dict(per_day=dict(passed=True, n_rows=0)))
    base = dict(w1=W1, t7=T7, k_c={})
    store = re1.run_part(tmp_path, variant, "Catalonia", "GOC", data, base, CFGS, dict(commit="c"))
    assert stores and set(stores) == {"edges"}
    assert wx.read_json(store.dir / "run.json")["pair_store"] == "edges"


def test_estimate_truyen_pair_store(monkeypatch, capsys, data, stores):
    original = re1.valid_table
    monkeypatch.setattr(re1, "load_data", lambda *_: data)
    monkeypatch.setattr(re1, "valid_table", lambda *args: original(*args).assign(io_actions=lambda frame: frame["io_actions"] + range(len(frame))))  # hai ngày giả có cùng số dòng
    base = dict(w1=W1, t7=T7, k_c={})
    for variant, campaign in (("full", "Spain"), ("drop_hashtag", "Catalonia"), ("goc", "Catalonia")):
        stores.clear()
        re1.cmd_estimate(argparse.Namespace(variant=[variant], campaign=[campaign], protocol=["GOC"], sample_quantiles=[0.0, 1.0]), base, CFGS)
        assert stores and set(stores) == {"edges"}
    capsys.readouterr()


def test_pair_store_khac_nhau_thi_tu_choi(tmp_path):
    ident = re1.identity_of("full", "Catalonia", "GOC", dict(commit="c"), CFGS)
    assert ident["pair_store"] == "edges"
    make_part(tmp_path / "a", ident)
    make_part(tmp_path / "b", dict(ident, pair_store="table"), episodes=(3, 4))
    keys = {key: ident[key] for key in ("experiment", "kind", "official", "pair_store", "commit", "config_sha256")}
    with pytest.raises(SystemExit, match="pair_store"):
        wx.merge_parts([tmp_path / "a", tmp_path / "b"], {"t": PART["t"][1]}, {"t": ["episode", "v"]}, keys)
    with pytest.raises(SystemExit, match="pair_store"):
        wx.PartStore(tmp_path / "b", PART, ident)


def test_mo_phong_giu_edges(monkeypatch, sim_jobs, stores):
    seed, mean, specs = sim_jobs
    rs.run_seed(seed, specs[:1], W1, T13, mean, null_columns=rs.NULL_COLUMNS_DAY)
    assert stores and set(stores) == {"edges"}
    assert rx.identity_of("run", dict(commit="c"))["pair_store"] == "edges"
    changed = json.loads(json.dumps(SIM))
    changed["common"]["pair_store"]["sim"] = "table"
    monkeypatch.setattr(rx, "load_cfg", lambda: changed)
    with pytest.raises(SystemExit, match="pair_store"):
        rx.identity_of("run", dict(commit="c"))


# 14. CI theo t (NH43)
def committed_excess(campaign, protocol):
    null = sx.read_null(re1.ROOT / "reports/W1/w1_null_g.csv")
    null = null.loc[null["dataset"].eq("real") & null["mark"].eq("tau_end") & null["method"].eq("B1_chuan")]
    return sx.excess_row(sx.excess_by_episode(sx.cell(null, campaign, protocol), 1e-12), COMMON)


def near(row, names, values):
    assert np.abs(np.array([row[name] for name in names], dtype=float) - values).max() <= 6e-4


def test_ci_t_g_vuot_null_w1():
    row = committed_excess("Russia_5", "GOC")
    near(row, ["mean", "lo", "hi", "lo_t", "hi_t"], [0.170, 0.034, 0.317, -0.020, 0.361])
    assert row["ci_dependent"] is True and (row["verdict"], row["verdict_t"]) == ("vượt", "chưa kết luận") and (row["n"], row["n_same_sign"], row["n_neg"]) == (7, 5, 2) and row["p_min"] == 2.0**-6
    assert committed_excess("Russia_5", "VC")["ci_dependent"] is False


def test_ci_t_g_vuot_null_v4():
    frame = pd.concat([pd.read_csv(re1.ROOT / name) for name in ("reports/G_v4b/g_v4b_null_g.csv", "reports/T9c/B1/r5_null_g.csv")])
    frame = frame.loc[frame["method"].eq("B1_chuan")].assign(gx=lambda f: f["g"] - f["g_null_mean"])
    found = {key: sx.excess_row(part.groupby("episode")["gx"].mean(), COMMON) for key, part in frame.groupby(["campaign", "protocol"])}
    want = {("Catalonia", "GOC"): (1.005, 1.242), ("Catalonia", "VC"): (1.118, 1.361), ("Iran_5", "GOC"): (0.222, 1.028), ("Iran_5", "VC"): (0.722, 1.366), ("Russia_5", "GOC"): (-0.041, 0.367), ("Russia_5", "VC"): (0.096, 0.459)}
    assert set(found) == set(want)
    for key, values in want.items():
        near(found[key], ["lo_t", "hi_t"], values)
        assert found[key]["ci_dependent"] is (key == ("Russia_5", "GOC"))


def test_ci_t_mot_don_vi_va_phuong_sai_0():
    rule = COMMON["compare"]
    one = sx.snap_compare(pd.Series([0.5]), pd.Series([0.1]), rule)
    assert np.isnan(one["lo_t"]) and np.isnan(one["hi_t"]) and one["verdict_t"] == DESCRIPTIVE and np.isnan(one["ci_dependent"])
    flat = sx.excess_row(pd.Series([0.25] * 6), COMMON)
    assert (flat["lo_t"], flat["hi_t"], flat["verdict_t"], flat["ci_dependent"], flat["n_same_sign"]) == (0.25, 0.25, "vượt", False, 6)
    zero = sx.excess_row(pd.Series([0.0] * 6), COMMON)
    assert zero["n_same_sign"] == 0 and zero["n_zero"] == 6 and zero["p_min"] == 1.0 and zero["ci_dependent"] is False
    assert sx.snap_compare(pd.Series([-0.1, 0.1] * 3), pd.Series([0.0] * 6), rule)["n_same_sign"] == 0


def test_o_mo_ta_de_trong_ci_dependent():
    row = dict(sx.snap_compare(pd.Series(np.linspace(0.1, 0.3, 8)), pd.Series([0.0] * 8), COMMON["compare"]))
    assert row["ci_dependent"] is False
    kept, dropped = sx.describe_only(dict(row), False), sx.describe_only(dict(row), True)
    assert kept["verdict_t"] == dropped["verdict_t"] == DESCRIPTIVE and np.isnan(kept["ci_dependent"]) and not np.isnan(kept["p_min"])
    assert np.isnan(dropped["p"]) and np.isnan(dropped["p_min"])


@pytest.mark.parametrize("p_min, want", [([2.0**-5] * 2 + [2.0**-27] * 2, 0.0625), ([2.0**-6] * 2 + [2.0**-32] * 4, 0.03125)])
def test_p_holm_min(p_min, want):
    table = sx.with_holm([dict(family="H", p=0.5, p_min=value) for value in p_min] + [dict(family="", p=0.5, p_min=0.5)], ["family", "p", "p_min", "p_holm", "holm_m", "p_holm_min"], ["family"])
    assert table["p_holm_min"].head(2).tolist() == [want] * 2 and np.isnan(table["p_holm_min"].iloc[-1])


NEW_OF_OLD = dict(Catalonia="Ghana_Nigeria", Iran_5="Bangladesh", Russia_5="Spain", Thailand="Armenia")


@pytest.fixture(scope="module")
def fake_out(tmp_path_factory):
    """Thư mục kết quả giả của W1-ext, W1-drop dựng từ CSV đã commit của W1, B2 (chiến dịch cũ đổi tên thành chiến dịch mới), nên số đã biết trước."""
    folder, root = tmp_path_factory.mktemp("tong_hop"), re1.ROOT / "reports"
    day = pd.read_csv(root / "W1/w1_real_per_day.csv", dtype=str, keep_default_na=False).loc[lambda f: f["mark"].eq("tau_end")]
    episode = pd.read_csv(root / "W1/w1_real_per_episode.csv", dtype=str, keep_default_na=False).loc[lambda f: f["mark"].eq("tau_end") & f["row_kind"].eq("seed")]
    null = pd.read_csv(root / "W1/w1_null_g.csv", dtype=str, keep_default_na=False).loc[lambda f: f["dataset"].eq("real") & f["mark"].eq("tau_end")]
    b2 = {name: pd.read_csv(root / "B2" / f"b2_{name}.csv", dtype=str, keep_default_na=False).loc[lambda f: f["mode"].eq("W1")] for name in ("per_unit", "null_g", "na_cells")}
    b2.update({name: b2[name].loc[lambda f: f["clustering"].eq("leiden")] for name in ("per_unit", "null_g")})
    for name in ("ext", "drop"):
        names = CFGS[name]["outputs"]
        out = folder / names["dir_key"]
        out.mkdir()
        for key, frame, column in (("per_day", day, "campaign"), ("per_episode", episode, "campaign"), ("null_g", null, "scenario")):
            frame = frame.assign(**{column: frame[column].map(NEW_OF_OLD)}, variant="full") if name == "ext" else frame.loc[frame["method"].eq("B1_chuan")].assign(variant="drop_hashtag")
            frame.to_csv(out / names[key], index=False)
        recall = dict(dict.fromkeys(wx.recall_fields(BINS), 0), variant="x", campaign="A", protocol="GOC", episode=1, day="a", leiden_seed=42, count_by="own", n_io_1=2, n_hit_1=1)
        pd.DataFrame([recall]).to_csv(out / names["recall"], index=False)
        if name == "ext":
            for key, frame in b2.items():
                frame.assign(campaign=frame["campaign"].map(NEW_OF_OLD)).to_csv(out / names[f"b2_{key}"], index=False)
    return {name: folder / CFGS[name]["outputs"]["dir_key"] for name in ("ext", "drop")}


BASE = dict(w1=W1, t7=T7)


def committed_refs():
    refs = pd.read_csv(re1.ROOT / "reports/W1/w1_real_per_episode.csv", dtype={"row_kind": str})
    return refs.loc[refs["mark"].eq("tau_end")]


@pytest.fixture(scope="module")
def results(fake_out):
    return dict(ext=sx.summarize_ext(fake_out["ext"], CFGS, BASE), drop=sx.summarize_drop(fake_out["drop"], CFGS, BASE))


def test_b1_thua_triv_6_o_voi_ca_hai_loai_ci(results):
    tables, reading = results["drop"]
    table = tables["compare"]
    rows = table.loc[table["family"].eq("H4") & table["ref"].eq("TRIV_LOCO")]
    assert len(rows) == 6 and rows["verdict"].eq(LOSE).all() and rows["verdict_t"].eq(LOSE).all() and not rows["ci_dependent"].astype(bool).any()
    assert np.allclose(rows.loc[rows["campaign"].eq("Russia_5"), "p_holm_min"], 0.03125, atol=0, rtol=0)
    outside = table.loc[table["campaign"].eq("Thailand")]
    assert outside["verdict_t"].eq(DESCRIPTIVE).all() and outside["ci_dependent"].isna().all() and outside["p_holm_min"].isna().all()
    gx = tables["g_excess"].set_index(["campaign", "protocol"])
    assert gx.loc[("Russia_5", "GOC"), "ci_dependent"] == True and gx.loc[("Russia_5", "VC"), "ci_dependent"] == False  # noqa: E712
    assert not reading["drop_hashtag"]["ci_check"]["changed"] and reading["drop_hashtag"]["ci_check"]["cells"] == []


def test_tong_hop_ext_co_cot_moi(results):
    tables, reading = results["ext"]
    for name, extra in (("compare", sx.CI_COLUMNS), ("g_excess", sx.GX_CI_COLUMNS)):
        table = tables[name]
        assert list(table.columns)[-len(extra):] == extra
        blank = table["verdict"].isin([DESCRIPTIVE, sx.NA])
        assert table.loc[blank, "ci_dependent"].isna().all() and table.loc[~blank, "ci_dependent"].notna().all()
        assert table.loc[blank, "verdict_t"].eq(table.loc[blank, "verdict"]).all() and table.loc[blank, "p_min"].isna().all()
        assert table["verdict"].eq(sx.NA).any() and table["verdict"].eq(DESCRIPTIVE).any()
    assert reading["b1"]["id"] == reading["b1"]["ci_check"]["id_t"] == "ext_all_lose" and not reading["b1"]["ci_check"]["changed"]
    assert all({"cells", "read_t", "changed"} <= set(line["ci_check"]) and "id_t" not in line["ci_check"] for line in reading["b2"].values())


def without_check(node):
    return {key: without_check(value) for key, value in node.items() if key not in ("ci_check", "cells_qualified", "cells_weak", "lists")} if isinstance(node, dict) else node


def test_cot_cu_va_dong_doc_chinh_khong_doi(tmp_path, fake_out, results, sim_out, sim_result):
    folder = tmp_path / "a" / "b"
    folder.mkdir(parents=True)
    old = old_code("scripts/summarize_w1_ext.py", "summarize_old", folder, "3a82bd306a0bff0632c2d21742c01ecb558eac9b")
    text = {name: subprocess.run(["git", "show", f"3a82bd306a0bff0632c2d21742c01ecb558eac9b:configs/w1_{name}.json"], cwd=re1.ROOT, capture_output=True, check=True).stdout for name in ("ext", "drop", "sim_ext")}
    ext, drop, sim = (json.loads(text[name]) for name in ("ext", "drop", "sim_ext"))
    cfgs = dict(ext=ext, drop=drop)
    before = dict(ext=old.summarize_ext(fake_out["ext"], cfgs, BASE), drop=old.summarize_drop(fake_out["drop"], cfgs, BASE, committed_refs()), sim=old.summarize_sim(sim_out, sim))
    for name, (tables, reading) in dict(results, sim=sim_result).items():
        assert set(tables) == set(before[name][0])
        for key, table in before[name][0].items():
            assert list(tables[key].columns)[: len(table.columns)] == list(table.columns)
            pd.testing.assert_frame_equal(tables[key][table.columns], table, check_exact=True)
        assert without_check(reading) == before[name][1] and reading != before[name][1]


def with_t(table, changes):
    """changes: {(pair, chiến dịch, giao thức): verdict_t}; ô khác giữ verdict."""
    key = list(zip(table["pair"], table["campaign"], table["protocol"]))
    return table.assign(verdict_t=[changes.get(k, v) for k, v in zip(key, table["verdict"])], ci_dependent=[k in changes for k in key])


def test_ci_check_doi_va_khong_doi():
    pair = "B1_chuan - TRIV_LOCO"
    line = sx.checked_ext(with_t(ext_table(), {(pair, "Bangladesh", "GOC"): INCONCLUSIVE}), CFGS["ext"])["b1"]
    assert line["id"] == "ext_all_lose" and line["ci_check"]["id_t"] == "ext_mixed" and line["ci_check"]["changed"]
    assert line["ci_check"]["note"] == "Cách đọc này phụ thuộc loại CI ở ô Bangladesh GOC; không dùng một mình làm bằng chứng."
    mixed = ext_table(verdicts={(pair, "Bangladesh", "VC"): INCONCLUSIVE})
    line = sx.checked_ext(with_t(mixed, {(pair, "Bangladesh", "GOC"): INCONCLUSIVE}), CFGS["ext"])["b1"]
    assert line["ci_check"]["cells"] == ["Bangladesh GOC"] and not line["ci_check"]["changed"] and "note" not in line["ci_check"]
    b2 = "B2_coRT_LOCO - TRIV_LOCO"
    line = sx.checked_ext(with_t(ext_table(), {(b2, "Bangladesh", "GOC"): INCONCLUSIVE}), CFGS["ext"])["b2"]["B2_coRT_LOCO"]
    assert line["ci_check"]["changed"] and "3/4" in line["ci_check"]["read_t"]


@pytest.mark.parametrize("variant, prefix", [("drop_hashtag", "hashtag"), ("drop_url", "layer")])
def test_ci_check_o_vuot_duy_nhat_phu_thuoc_loai_ci(variant, prefix):
    """NH45: ô duy nhất vượt theo bootstrap nhưng verdict_t không kết luận: câu chính là 'weak', theo verdict_t là 'not_cause', nên changed = True."""
    won = drop_table({(variant, "B1_full", "Iran_5", "GOC"): WIN})
    line = sx.checked_drop(with_t(won, {(f"{variant} - B1_full", "Iran_5", "GOC"): INCONCLUSIVE}), CFGS["drop"])[variant]
    assert (line["id"], line["cells_qualified"], line["cells_weak"]) == (f"{prefix}_weak", [], ["Iran_5 GOC"])
    check = line["ci_check"]
    assert check["id_t"] == f"{prefix}_not_cause" and check["changed"] is True and check["cells"] == [f"{variant} - B1_full: Iran_5 GOC"]
    assert "Iran_5 GOC" in check["note"]


def test_ci_check_o_phu_thuoc_loai_ci_khong_vao_cau_doc():
    """NH45: ô ci_dependent đã bị loại khỏi câu đọc chính, nên thay verdict bằng verdict_t không đổi câu."""
    won = {("drop_url", "B1_full", campaign, "GOC"): WIN for campaign in ("Catalonia", "Iran_5")}
    found = sx.checked_drop(with_t(drop_table(won), {("drop_url - B1_full", "Iran_5", "GOC"): INCONCLUSIVE}), CFGS["drop"])
    line = found["drop_url"]
    assert line["id"] == line["ci_check"]["id_t"] == "layer_beats_full" and not line["ci_check"]["changed"] and "Iran_5" not in line["read"]
    assert (line["cells_qualified"], line["cells_weak"]) == (["Catalonia GOC"], ["Iran_5 GOC"]) and line["ci_check"]["cells"] == ["drop_url - B1_full: Iran_5 GOC"]
    assert not found["layer_summary"]["ci_check"]["changed"] and not found["goc"]["ci_check"]["changed"]
    lost = sx.checked_drop(with_t(drop_table(), {("drop_url - TRIV_LOCO", "Iran_5", "GOC"): INCONCLUSIVE}), CFGS["drop"])["layer_summary"]["ci_check"]
    assert lost["changed"] and lost["cells"] == ["drop_url - TRIV_LOCO: Iran_5 GOC"]


def test_ci_check_sim():
    table, excess = sim_tables()
    table, excess = (frame.assign(verdict_t=frame["verdict"], ci_dependent=False) for frame in (table, excess))
    excess.loc[excess["mode"].eq("seckin_h0"), ["verdict_t", "ci_dependent"]] = ["chưa kết luận", True]
    found = sx.checked_sim(table, excess, SIM)
    assert found["sim3"]["ci_check"]["id_t"] == "sim3_one" and found["sim3"]["ci_check"]["changed"] and not found["sim1"]["ci_check"]["changed"]


def test_thieu_seed_de_trong_ci_dependent(sim_result):
    for table in (sim_result[0]["compare"], sim_result[0]["g_excess"]):
        short = table["insufficient_seeds"].astype(bool)
        assert short.any() and table.loc[short, "ci_dependent"].isna().all() and table.loc[short, "verdict_t"].eq(table.loc[short, "verdict"]).all()


# 15. Cổng G5 khi chạy
def drop_part(tmp_path, data, env=None):
    return re1.run_part(tmp_path, "drop_hashtag", "Catalonia", "GOC", data, dict(w1=W1, t7=T7, k_c={}), CFGS, dict(commit="c"), env)


def test_g5_truot_roi_dat(tmp_path, monkeypatch, data, full):
    good, bad = committed_like(full), committed_like(full)
    index = bad["null_g"].index[bad["null_g"]["method"].eq("B0_K2")][0]
    bad["null_g"].loc[index, "g_null_mean"] = "0.123"
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: bad)
    with pytest.raises(SystemExit, match="Cổng G5 trượt"):
        drop_part(tmp_path, data)
    path = re1.part_dir(tmp_path, "drop_hashtag", "Catalonia", "GOC")
    run = wx.read_json(path / "run.json")
    gate = run["gates"]["G5"]
    assert not run["complete"] and not gate["passed"] and gate["tables"]["null_g"]["failed"] == {"g_null_mean": 1} and gate["tables"]["per_day"]["passed"]
    assert all(set(item) == {"passed", "n_rows", "n_expected", "max_diff", "failed", "note"} for item in gate["tables"].values())
    assert not (path / "per_day.csv").exists()
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: good)
    store = drop_part(tmp_path, data)
    gate = wx.read_json(path / "run.json")["gates"]["G5"]
    assert gate["passed"] and "episode" not in gate and all(item["passed"] and not item["failed"] and item["n_rows"] > 0 for item in gate["tables"].values())
    for name in ("per_day", "null_g", "per_episode"):
        assert set(store.read(name)["method"]) == {"B1_chuan"}
    assert drop_part(tmp_path, data).run["complete"]


def test_phan_truot_cong_goi_lai_thi_thoat_khac_0(tmp_path, monkeypatch, data, full):
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: committed_like(full))
    drop_part(tmp_path, data).save(gates=dict(G5=dict(passed=False)))
    with pytest.raises(SystemExit, match="TRƯỢT") as error:
        drop_part(tmp_path, data)
    assert error.value.code not in (0, None)


# 16. Một máy
STATE = dict(commit="c", tags=["t"], run_tag="t", code_dirty=False)
ENV = dict(machine="may_khoa", python="3.13.14", system="Ubuntu 24.04", cpu="B", packages=dict(numpy="2"))
REST = ["drop_retweet", "drop_mention", "drop_url", "goc"]


@pytest.fixture
def small(monkeypatch):
    """Config thật nhưng mỗi phần chỉ một dòng mỗi bảng; không kiểm tag."""
    cfgs = copy.deepcopy(CFGS)
    cfgs["drop"]["expected_rows_per_variant"] = dict.fromkeys(cfgs["drop"]["expected_rows_per_variant"], 8)
    monkeypatch.setattr(wx, "code_state", lambda: dict(STATE))
    monkeypatch.setattr(wx, "require_official", lambda *_: None)
    monkeypatch.setattr(wx, "config_hashes", lambda *_: dict(a="0"))
    monkeypatch.setenv("KLTN_MACHINE", "may_khoa")
    return cfgs


def make_tree(work, variants, env, cfgs, state=STATE, campaigns=(*MAIN, "Thailand")):
    totals = dict(zip(("per_day", "per_episode", "null_g"), CFGS["ext"]["gates"]["G4"]["rows"].values()))
    tables = re1.tables_of(cfgs)
    for variant in variants:
        for i, (campaign, protocol) in enumerate((c, p) for c in campaigns for p in re1.PROTOCOLS):
            store = wx.PartStore(re1.part_dir(work, variant, campaign, protocol), tables, re1.identity_of(variant, campaign, protocol, state, cfgs), env)
            rows = {name: [sx.blank(tables[name][1], variant=variant, campaign=campaign, protocol=protocol, scenario=campaign, mode=protocol, episode=1, day="2020-01-01")] for name in ("per_day", "null_g", "per_episode", "b1_score", "recall")}
            store.add("b1", 1, {name: [{key: row[key] for key in tables[name][1]} for row in found] for name, found in rows.items()}, 1.0)
            gate = dict(passed=True, tables={name: dict(passed=True, n_rows=total if i == 0 else 0, max_diff=0.0, failed={}) for name, total in totals.items()})
            store.save(complete=True, gates={"G4" if variant == "full" else "G5": gate})


def merge(cfgs, out, work, variant=None):
    re1.cmd_merge(argparse.Namespace(command="merge", experiment="drop", variant=variant, work_dir=str(work), output_dir=str(out)), cfgs)
    return wx.read_json(out / "run.json")


def test_merge_mot_may(tmp_path, small):
    work, out = tmp_path / "w1_run", tmp_path / "W1_drop"
    make_tree(work, ["full", "drop_hashtag"], ENV, small)
    merge(small, out, work, variant=["drop_hashtag"])
    before = pd.read_csv(out / "w1_drop_per_day.csv", dtype=str, keep_default_na=False)
    make_tree(work, REST, ENV, small)
    run = merge(small, out, work)
    after = pd.read_csv(out / "w1_drop_per_day.csv", dtype=str, keep_default_na=False)
    assert len(before) == 8 and len(after) == 40 and after.loc[after["variant"].eq("drop_hashtag")].reset_index(drop=True).equals(before)
    assert run["machines"] == dict(may_khoa=ENV) and run["merge_environment"]["machine"] == "may_khoa" and run["run_tag"] == "t"
    assert run["g4"]["passed"] and "g1_before_tag" not in run and len(run["peak_rss_mb"]) == 40
    assert run["args"]["work_dir"] == "w1_run" and str(tmp_path) not in json.dumps(run)


@pytest.mark.parametrize("case, match", [("thieu_full", "G4 chưa đạt"), ("thieu_bien_the", "thiếu phần"), ("tron_moi_truong", "khác môi trường"), ("full_tron", "không cùng một môi trường"), ("khac_commit", "G4 chưa đạt"), ("bien_the_khac_commit", "commit"), ("khac_hash", "config_sha256")])
def test_merge_tu_choi_khi_khong_cung_moi_truong_hoac_commit(tmp_path, small, case, match):
    work, other = tmp_path / "a", dict(STATE, commit="d")
    if case != "thieu_full":
        make_tree(work, ["full"], ENV, small, other if case == "khac_commit" else STATE, campaigns=MAIN if case == "full_tron" else (*MAIN, "Thailand"))
    if case == "full_tron":
        make_tree(work, ["full"], dict(ENV, python="3.12"), small, campaigns=["Thailand"])
        path = re1.part_dir(work, "full", "Thailand", "GOC") / "run.json"
        run = wx.read_json(path)
        run["gates"]["G4"]["tables"] = {name: dict(item, n_rows=0) for name, item in run["gates"]["G4"]["tables"].items()}
        wx.write_json(path, run)
    make_tree(work, ["drop_hashtag", *REST[:-1]], ENV, small, other if case == "bien_the_khac_commit" else STATE)
    make_tree(work, REST[-1:], ENV, small, campaigns=MAIN)
    if case != "thieu_bien_the":
        make_tree(work, REST[-1:], dict(ENV, cpu="C") if case == "tron_moi_truong" else ENV, small, campaigns=["Thailand"])
    if case == "khac_hash":
        path = re1.part_dir(work, "goc", "Iran_5", "VC") / "run.json"
        wx.write_json(path, dict(wx.read_json(path), config_sha256=dict(a="1")))
    with pytest.raises(SystemExit, match=match):
        merge(small, tmp_path / "W1_drop", work)
    assert not (tmp_path / "W1_drop").exists()


def test_chi_nhan_mot_thu_muc_lam_viec_va_bo_lenh_gate():
    for argv in (["merge", "--experiment", "drop", "--work-dir", "a", "b"], ["gate", "--work-dir", "a"]):
        with pytest.raises(SystemExit):
            re1.parse_args(argv)
    assert re1.parse_args(["merge", "--experiment", "drop", "--work-dir", "a"]).work_dir == "a"


@pytest.mark.parametrize("label", [None, "", "may_la", "may_sv"])
def test_nhan_may_thieu_hoac_la_thi_tu_choi(tmp_path, monkeypatch, label):
    monkeypatch.delenv("KLTN_MACHINE", raising=False)
    if label is not None:
        monkeypatch.setenv("KLTN_MACHINE", label)
    args = argparse.Namespace(work_dir=str(tmp_path / "w"), variant=None, campaign=None, protocol=None)
    for call in (lambda: re1.cmd_parts(args, BASE, CFGS), lambda: rx.cmd_gate(args, SIM, W1, T13), lambda: rx.cmd_run(args, SIM, W1, T13)):
        with pytest.raises(SystemExit, match="KLTN_MACHINE"):
            call()
    assert not (tmp_path / "w").exists()


def test_chay_tiep_trong_moi_truong_khac_thi_tu_choi(tmp_path, small):
    make_tree(tmp_path, ["full"], ENV, small)
    assert re1.require_full(tmp_path, small, STATE, ENV)[1] == ENV
    other = dict(ENV, python="3.13.9")
    with pytest.raises(SystemExit, match="môi trường hiện tại"):
        re1.require_full(tmp_path, small, STATE, other)
    with pytest.raises(SystemExit, match="environment"):
        make_tree(tmp_path, ["full"], other, small)
    rx.open_part(tmp_path / "s", dict(commit="c"), ENV)
    assert rx.open_part(tmp_path / "s", dict(commit="c"), ENV)["environment"] == ENV
    with pytest.raises(SystemExit, match="environment"):
        rx.open_part(tmp_path / "s", dict(commit="c"), other)


@pytest.mark.parametrize("env", [dict(COMPUTERNAME="MAY-TINH-A", USERNAME="nguoidung"), dict(HOSTNAME="may-chu-b", USER="nguoidung", LOGNAME="nguoidung", HOME="/local/home/nguoidung")])
def test_moi_truong_khong_lo_thong_tin(tmp_path, monkeypatch, env):
    args = argparse.Namespace(work_dir=["D:\\Ca nhan\\nguoidung\\w1_run", "/local/home/nguoidung/data/w1_khoa"], output_dir="/local/home/nguoidung/W1_drop")
    found = {"Windows": wx.environment("may_sv")}
    monkeypatch.setattr(wx.platform, "system", lambda: "Linux")
    monkeypatch.setattr(wx.platform, "freedesktop_os_release", lambda: dict(NAME="Ubuntu", VERSION_ID="24.04"))
    found["Linux"] = wx.environment("may_khoa")
    assert found["Linux"]["system"] == "Ubuntu 24.04" and found["Linux"]["machine"] == "may_khoa" and found["Windows"]["cpu"]
    wx.write_json(tmp_path / "run.json", dict(args=wx.clean_args(args), machines=found), env)
    assert wx.read_json(tmp_path / "run.json")["args"] == dict(work_dir=["w1_run", "w1_khoa"], output_dir="W1_drop")
    for bad in ("/local/home/nguoidung/x", "/local/home/ai/x", "nguoidung"):
        with pytest.raises(SystemExit):
            wx.write_json(tmp_path / "bad.json", dict(x=bad), env)
