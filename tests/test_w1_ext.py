"""W1-ext, W1-drop, W1-sim mở rộng: móc, biến thể, B1-score, recall theo mức, chạy tiếp, hash, run.json, LOCO, họ Holm, dòng đọc, điều kiện chạy. Không cần data/."""
import argparse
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
    assert set(b.loc[~b["method"].str.startswith("TRIV_"), "method"]) == {"B1_chuan"}
    b1 = b.loc[b["method"].eq("B1_chuan")]
    assert b1[["hashtag_io_ctrl_share_unw", "hashtag_io_ctrl_share_w", "beta_hashtag"]].isna().all().all()
    pick = lambda frame: frame.loc[frame["method"].str.startswith("TRIV_")].to_dict("records")  # noqa: E731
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
    text = '{\n  "a": 1\n}\n'
    for name, body in (("lf", text), ("crlf", text.replace("\n", "\r\n")), ("khac", text.replace("1", "2"))):
        (tmp_path / name).write_bytes(body.encode())
    lf, crlf, other = (wx.config_sha256(tmp_path / name) for name in ("lf", "crlf", "khac"))
    assert lf == crlf != other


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


def drop_table(verdicts=None, variants=None):
    """Bảng so sánh giả của W1-drop; mặc định thua TRIV và không kết luận so với B1 đủ lớp."""
    rows = []
    for variant in variants or CFGS["drop"]["run_order"]:
        for ref in ("TRIV_LOCO", "B1_full"):
            for campaign in [*MAIN, "Thailand"]:
                for protocol in re1.PROTOCOLS:
                    verdict = (verdicts or {}).get((variant, ref, campaign, protocol), LOSE if ref == "TRIV_LOCO" else INCONCLUSIVE)
                    row = sx.blank([*sx.REAL_KEY, *sx.STATS], family=sx.holm_family("H4", campaign, MAIN), pair=f"{variant} - {ref}", method=variant, ref=ref, campaign=campaign, protocol=protocol, applicable=True, verdict=verdict, p=0.01)
                    rows.append(row if campaign in MAIN else sx.describe_only(row, False))
    return sx.with_holm(rows, [*sx.REAL_KEY, *sx.STATS], ["family", "pair"])


@pytest.mark.parametrize("variant,prefix", [("drop_hashtag", "hashtag"), ("drop_retweet", "layer"), ("drop_mention", "layer"), ("drop_url", "layer")])
def test_doc_w1_drop(variant, prefix):
    read = lambda verdicts=None: sx.reading_drop(drop_table(verdicts), CFGS["drop"])  # noqa: E731
    full_win = {(variant, "B1_full", "Iran_5", "VC"): WIN}
    assert read()[variant]["id"] == f"{prefix}_not_cause"
    found = read(full_win)[variant]
    assert found["id"] == f"{prefix}_beats_full" and (prefix == "hashtag" or found["read"] == f"Lớp {variant[5:]} làm giảm điểm của B1 ở ô Iran_5 VC.")
    both = read({**full_win, (variant, "TRIV_LOCO", "Catalonia", "GOC"): INCONCLUSIVE})
    assert both[variant]["id"] == f"{prefix}_not_lose" and both["layer_summary"]["layers"] == [variant]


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
def sim_result(tmp_path_factory):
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
    return sx.summarize_sim(out, SIM)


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
def git(path, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false", *args], cwd=path, check=True, capture_output=True)


def test_luot_chinh_thuc_tu_choi(tmp_path):
    for name in ("src", "scripts", "configs", "tests"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.txt").write_text("1")
    git(tmp_path, "init")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "a")
    with pytest.raises(SystemExit, match="không trỏ vào HEAD"):
        wx.check_official(wx.code_state(tmp_path), "t1", tmp_path)
    git(tmp_path, "tag", "t1")
    git(tmp_path, "tag", "t2")
    state = wx.code_state(tmp_path)
    assert state["tags"] == ["t1", "t2"] and not state["code_dirty"]
    wx.check_official(state, "t2", tmp_path)
    (tmp_path / "src" / "a.txt").write_text("2")
    with pytest.raises(SystemExit, match="code_dirty"):
        wx.check_official(wx.code_state(tmp_path), "t1", tmp_path)
    git(tmp_path, "commit", "-am", "b")
    with pytest.raises(SystemExit, match="không trỏ vào HEAD"):
        wx.check_official(wx.code_state(tmp_path), "t1", tmp_path)
    with pytest.raises(SystemExit, match="khác tag t1"):
        wx.check_official(dict(wx.code_state(tmp_path), tags=["t1"]), "t1", tmp_path)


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
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: dict(per_day=wx.as_text(full[0], rw.DAY_COLUMNS)))
    ident, tables = dict(commit="c"), re1.tables_of(CFGS)
    for variant in ("drop_hashtag", "goc"):
        w1, t7 = re1.variant_setup(variant, W1, T7, CFGS)
        store = wx.PartStore(tmp_path / variant, tables, ident)
        valid = re1.valid_table(data["streams"]["GOC"], data["units"], "Catalonia", "GOC", w1)
        re1.run_b1_part(store, variant, "Catalonia", "GOC", data, valid, w1, t7, COMMON, True)
        store.save(complete=True, gates=re1.finish_gates(store, variant, "Catalonia", "GOC", "run", valid, {}, CFGS, 1e-9))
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


def test_bang_doi_chieu_g1_g2_du_dong_va_khoa_duy_nhat(tmp_path):
    """So CSV đã commit với chính nó qua mã của cổng: đúng số dòng của config, khóa duy nhất, đủ cột."""
    total = dict(per_day=0, per_episode=0, null_g=0)
    for campaign in CFGS["ext"]["campaigns"]["gate"]:
        for protocol in re1.PROTOCOLS:
            found = re1.gate_full(re1.reference(campaign, protocol), campaign, protocol, 1e-9)
            assert all(item["passed"] for item in found.values())
            for name in total:
                total[name] += found[name]["n_rows"]
    assert list(total.values()) == list(CFGS["ext"]["gates"]["G1"]["rows"].values())
    null = pd.read_csv(re1.ROOT / "reports/W1/w1_null_g.csv", dtype=str, keep_default_na=False)
    null.loc[null["dataset"].eq("DS2-v2"), rs.NULL_COLUMNS].to_csv(tmp_path / "null_g.csv", index=False)
    (tmp_path / "per_seed.csv").write_bytes((re1.ROOT / "reports/W1/w1_sim_per_seed.csv").read_bytes())
    found = rx.gate_old(tmp_path, 1e-9)
    assert all(item["passed"] for item in found.values()) and [item["n_rows"] for item in found.values()] == list(SIM["gates"]["G2"]["rows"].values())


def test_cong_g5_triv(monkeypatch, full, drop_hashtag):
    old = wx.as_text(full[0], rw.DAY_COLUMNS)
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: dict(per_day=old))
    assert re1.gate_triv(drop_hashtag[0], "Catalonia", "GOC", 1, 1e-9)["passed"]
    index = old.index[old["method"].eq("TRIV_first_seen")][0]
    old.loc[index, "auc"] = "0.123"
    assert re1.gate_triv(drop_hashtag[0], "Catalonia", "GOC", 1, 1e-9)["failed"] == {"auc": 1}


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


def old_code(path, name, folder):
    """Tệp mã tại commit trước khi thêm pair_store, nạp thành module riêng."""
    text = subprocess.run(["git", "show", f"304dd138f868a249e2e937ff53377c05e73bbb6e:{path}"], cwd=re1.ROOT, capture_output=True, check=True).stdout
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


@pytest.mark.parametrize("kind,variant", [("gate", "full"), *[("run", variant) for variant in re1.variants_of(CFGS)]])
def test_run_w1_ext_truyen_pair_store(tmp_path, monkeypatch, data, full, stores, kind, variant):
    assert len(re1.variants_of(CFGS)) == 6
    monkeypatch.setattr(re1, "reference", lambda campaign, protocol: dict(per_day=wx.as_text(full[0], rw.DAY_COLUMNS)))
    monkeypatch.setattr(re1, "gate_full", lambda *_: dict(per_day=dict(passed=True, n_rows=0)))
    base = dict(w1=W1, t7=T7, k_c={})
    store = re1.run_part(tmp_path, kind, variant, "Catalonia", "GOC", data, base, CFGS, dict(commit="c"))
    assert stores and set(stores) == {"table"}
    assert wx.read_json(store.dir / "run.json")["pair_store"] == "table"


def test_estimate_truyen_pair_store(monkeypatch, capsys, data, stores):
    original = re1.valid_table
    monkeypatch.setattr(re1, "load_data", lambda *_: data)
    monkeypatch.setattr(re1, "valid_table", lambda *args: original(*args).assign(io_actions=lambda frame: frame["io_actions"] + range(len(frame))))  # hai ngày giả có cùng số dòng
    base = dict(w1=W1, t7=T7, k_c={})
    for variant, campaign in (("full", "Spain"), ("drop_hashtag", "Catalonia"), ("goc", "Catalonia")):
        stores.clear()
        re1.cmd_estimate(argparse.Namespace(variant=[variant], campaign=[campaign], protocol=["GOC"], sample_quantiles=[0.0, 1.0]), base, CFGS)
        assert stores and set(stores) == {"table"}
    capsys.readouterr()


def test_pair_store_khac_nhau_thi_tu_choi(tmp_path):
    ident = re1.identity_of("full", "Catalonia", "GOC", "run", dict(commit="c"), CFGS)
    assert ident["pair_store"] == "table"
    make_part(tmp_path / "a", ident)
    make_part(tmp_path / "b", dict(ident, pair_store="edges"), episodes=(3, 4))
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
