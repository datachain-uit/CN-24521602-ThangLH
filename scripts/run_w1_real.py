"""W1-real (Review-2026-12-05 §6.2, §6.3, §6.6): giao thức W1 (configs/w1.json, tag w1-v1) trên Catalonia, Iran_5, Russia_5 (chính) và Thailand (mô tả), ở GOC và VC.

Lệnh con:
- count: đếm ngày phủ, ngày hợp lệ tại τend (không chạy mô hình), ghi w1_valid_days.csv và khóa f của w1_f_r3.json (F không đạt: ghi luôn r3 = "không áp dụng" và conclusion).
- estimate: chạy đủ một số ngày hợp lệ mẫu mỗi chiến dịch × giao thức (không ghi reports/), khớp runtime theo số dòng DW1 (runtime_fit của T9c), in giờ dự kiến τend và τq50.
- run --mark tau_end|tau_q50: mỗi ngày phủ của đợt đạt: DW1(τ), B1_chuan (Leiden 42–44), B0_K2/K3, TRIV 5 điểm × 2 chiều (20 hoán vị); tại τend thêm null hoán vị G, ttd_hit, tỷ lệ cạnh hashtag. Đơn vị chạy tiếp là đợt (đợt dở dang bị xóa khỏi các CSV rồi chạy lại).
Phân hoạch, đồ thị, accountid chỉ giữ trong bộ nhớ; CSV chỉ chứa số tổng hợp (CC BY-NC-ND).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_p6_vc import P2_FILE, load_campaign  # noqa: E402
from scripts.run_t13 import PATHS, append_rows  # noqa: E402
from scripts.run_t7 import git_info  # noqa: E402
from scripts.run_w1_sim import NULL_COLUMNS as SIM_NULL_COLUMNS  # noqa: E402
from src.eval.p6_variants import ceil_k, vc_stream  # noqa: E402
from src.eval.presence import presence_baseline_scores  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.seckin_protocol import MODEL_COLUMNS, build_events  # noqa: E402
from src.eval.t7_checkpoints import B1_VARIANTS, TRIV_METHODS as T7_TRIV_METHODS, format_tau, iter_campaign_rows, load_config, observe, result_key  # noqa: E402
from src.eval.t9c import predict_hours, runtime_fit  # noqa: E402
from src.eval.w1 import R3_NA, W1_SCORES, assert_w1_cut, config_matches_tag, covered_days, day_window, episode_null, f_verdict, g_observed, g_permutation_null, git_tag, hashtag_edge_share, load_w1_config, null_summary, r3_verdict, tau_end, tau_q50, ttd_hit, valid_day, w1_day_units, w1_trivial_table, write_run_json  # noqa: E402

W1_CONFIG_TAG = "w1-v1"
W1_REAL_TAG = "w1-real-v1"
DATASET = "real"
PROTOCOLS = ("GOC", "VC")
MARKS = ("tau_end", "tau_q50")
DECIDED = "2026-12-06"
STATUS = "chốt trước mọi kết quả W1-real; chờ GVHD xác nhận 12/12"
CONCLUSION_PASS = "W1 khả thi; đề xuất v5 = v4 + W1 làm giao thức chính của RQ2, chờ GVHD quyết ở review 07"
CONCLUSION_FAIL = "W1 không khả thi; RQ2 trên Seckin ghi 'không đo được' (NT9)"
TRIV_NAMES = [(f"TRIV_{score}", direction) for score in W1_SCORES for direction in ("high", "low")] + [("TRIV_best", np.nan)]
DAY_KEY = ["campaign", "protocol", "mark", "episode"]
DAY_COLUMNS = ["campaign", "protocol", "role", "mark", "episode", "day", "day_index_in_episode", "method", "direction", "leiden_seed", "tau", "n_io", "n_ctrl", "io_actions", "eligible", "f1_star", "precision_star", "recall_star", "floor", "g", "g_null_mean", "g_null_p95", "above_p95", "nmi", "n_clusters_ge2", "n_io_clusters_ge2", "largest_io_cluster_share", "ttd_hit", "auc", "f1_mean20", "f1_min", "f1_max", "f1_std", "best_of", "beta_retweet", "beta_hashtag", "beta_mention", "beta_url", "hashtag_io_ctrl_share_unw", "hashtag_io_ctrl_share_w", "runtime_s", "day_wall_s"]
NULL_COLUMNS = [*SIM_NULL_COLUMNS, "episode", "day"]
EPISODE_COLUMNS = ["campaign", "protocol", "role", "mark", "episode", "method", "leiden_seed", "row_kind", "n_valid_days", "f1", "g", "floor", "io_actions_valid_days", "g_observed_episode", "g_null_mean_episode", "g_null_p95_episode", "above_p95_episode", "n_days", "ttd_day", "n_seeds", "f1_seed_std", "triv_choice"]
VALID_COLUMNS = ["campaign", "protocol", "role", "episode", "day", "day_index_in_episode", "tau_end", "n_io", "n_ctrl", "io_actions", "ctrl_actions", "valid", "floor"]
SV_DECISIONS_POST_TAG = {
    "D1_episode_value": "Chỉ tính ngày hợp lệ tại τend; đợt không có ngày hợp lệ bị loại khỏi so sánh. B1_chuan: trung bình 3 seed Leiden trong từng ngày (seed_average), rồi trung bình các ngày trong đợt. TRIV: f1_mean20 mỗi ngày, rồi trung bình các ngày.",
    "D2_io_actions_valid_days": "Trọng số độ nhạy = tổng số hành động IO trong DW1(τend) qua các ngày hợp lệ của đợt, đếm trên luồng của chính giao thức (VC: luồng đã cap).",
    "D3_triv_loco_w1": "loco_choice(p5_w1, campaign, score_col='f1_mean20') trên dòng TRIV theo ngày (τend, ngày hợp lệ) của các chiến dịch còn lại trong pool 4 chiến dịch, cùng giao thức; loco_choice lấy trung bình theo ngày (mỗi ngày một dòng), như v4 lấy trung bình theo mốc.",
    "D4_r3_reading": "Chiến dịch đủ điều kiện = chiến dịch chính có ≥ 5 đợt có ngày hợp lệ trong giao thức đó. Ủng hộ ở một giao thức khi n_vượt / n_đủ_điều_kiện ≥ 2/3 (phân số chính xác) và n_thua = 0. R3 = ủng hộ chỉ khi ủng hộ ở cả GOC và VC; bác khi có thua hoặc tỷ lệ vượt < 2/3 ở bất kỳ giao thức nào. Thailand không tính vào R3. F không đạt: R3 = không áp dụng.",
    "D5_null_episode": "Mỗi ngày hợp lệ: g_permutation_null (1.000 hoán vị, seed 0) cho B1_chuan (Leiden 42, 43, 44), B0_K2, B0_K3. Null của đợt = trung bình theo chỉ số hoán vị các vector null của các ngày hợp lệ; G đợt = trung bình G các ngày; đợt vượt p95 khi G đợt > p95 null đợt. Báo tỷ lệ ngày và đợt vượt p95, g_null_mean và G_excess = G − g_null_mean. Chỉ mô tả.",
    "D6_tau_q50": "Tại τq50 (tau_q50_index, luồng của chính giao thức) áp lại valid_day trên DW1(τq50), chạy B1_chuan (42–44), B0_K2/K3, TRIV; chỉ sau τend và khi SV đồng ý; không dùng cho F, R3, LOCO; không null, TTD, tỷ lệ cạnh hashtag (các mục này chốt ở τend).",
    "D7_ttd_day": "ttd_hit mỗi (ngày, seed Leiden) = tồn tại cụm có Precision ≥ 0,8 và Recall ≥ 0,5 so với toàn bộ IO trong tập đánh giá; TTD của đợt = chỉ số ngày hợp lệ đầu tiên (thứ tự thời gian trong đợt, từ 1) có ttd_hit ở seed 42; NaN nếu không có. Seed 43–44 báo kèm.",
    "D8_auc": "w1_auc.csv: mỗi (chiến dịch, giao thức, điểm, chiều): trung vị và trung bình AUC qua ngày hợp lệ tại τend, trung bình theo đợt; cột AUC v4 ở q = 25% (auc_mean của d1_p5_summary.csv, io_pct, q_main: trung bình AUC qua đợt eligible), đủ 5 điểm × 2 chiều: Catalonia, Iran_5, Thailand từ reports/D1/d1_p5_summary.csv; Russia_5 từ reports/T9c/russia5_summary.json khóa auc_q25 (cùng định nghĩa, sinh từ reports/T9c/D1/d1_p5_summary.csv); cột v4_source ghi nguồn (SV chọn 2026-12-06).",
    "a_graphs_fn": "Đồ thị lớp hashtag lấy qua tham số tùy chọn graphs_fn=None mới của iter_campaign_rows (mặc định giữ hành vi cũ; test so dòng kết quả có/không graphs_fn).",
    "b_null_files": "w1_null_g.csv chỉ chứa dòng cấp ngày (thêm cột episode, day ở cuối, để trống ở dòng DS2-v2); null cấp đợt ghi vào w1_real_per_episode.csv theo (method, leiden_seed): g_observed_episode, g_null_mean_episode, g_null_p95_episode, above_p95_episode, n_days. Đơn vị chạy tiếp là đợt; đợt dở dang xóa rồi chạy lại, số đợt chạy lại ghi log.",
    "c_null_real_columns": "Dòng dataset = real của w1_null_g.csv: scenario = chiến dịch, mode = giao thức, p1_methods và data_seed để trống.",
    "d_k_c_check": "count/run kiểm lại k_c = ceil(P90) hành động/tài khoản/ngày của IO trên covered_c1 (p2_account_day_activity.csv của T9c), như check_k; lệch thì dừng.",
    "e_loco_descriptive": "w1_loco_choice.csv thêm phần chỉ mô tả: n_days theo từng chiến dịch trong pool, lựa chọn khi mỗi chiến dịch pool có trọng số bằng nhau (choice_campaign_equal) và cờ same_choice; không dùng cho compare hay R3.",
    "runtime": "Ngoài runtime_s, ghi day_wall_s = thời gian thực của cả ngày (ghép cặp, B1, B0, TRIV, null).",
}
DEVIATIONS = [
    "src/eval/t7_checkpoints.py: iter_campaign_rows thêm tham số tùy chọn graphs_fn=None (gọi sau build_b1_graphs, trước Leiden); mặc định hành vi cũ giữ nguyên (test tests/test_w1_real.py so dòng có/không graphs_fn).",
    "runtime_s của B1_chuan bị ghi thấp: iter_campaign_rows chia thời gian ghép cặp cho 2 biến thể B1 × số seed, còn W1-real bỏ B1_goc (configs/w1.json chỉ yêu cầu B1_chuan, B0_K2, B0_K3). Dùng day_wall_s (thời gian thực cả ngày) cho runtime.",
    "B1_goc và TRIV 3 điểm của T7 được bỏ qua bằng tập done của iter_campaign_rows (như W1-sim); TRIV của W1 là 5 điểm × 2 chiều (w1_trivial_table, mới, cùng assert AUC 0,5 như w1_trivial_rows).",
    "run_w1_sim.py không chạy tiếp được trên w1_null_g.csv đã mở rộng cột; W1-sim đã xong, tái lập W1-sim dùng --output-dir mới.",
    "Null cấp đợt chỉ tính được lúc chạy (phân hoạch không lưu): run_w1_real.py ghi dòng row_kind = seed (null cấp đợt theo method × Leiden seed) thẳng vào w1_real_per_episode.csv, không có tệp trung gian; summarize_w1_real.py đọc lại các dòng seed đó và ghi lại chính w1_real_per_episode.csv (giữ nguyên cột null, thêm F1, G theo seed, dòng seed_mean và triv). summarize không đọc, không ghi w1_null_g.csv (test kiểm byte không đổi); w1_null_g.csv chỉ có dòng cấp ngày.",
    "Số dòng theo ngày trong w1_real_per_day.csv: ngày hợp lệ 20 dòng = B1_chuan, B0_K2, B0_K3 × Leiden seed 42–44 (9) + TRIV 5 điểm × 2 chiều (10) + TRIV_best (1); ngày không hợp lệ 14 dòng = B1_chuan, B0_K2, B0_K3 với leiden_seed trống (3, không chạy mô hình, như quy ước ngày/mốc không đạt của iter_campaign_rows và VC) + cùng 11 dòng TRIV (đã tách chiều, chỉ số trống). Khóa (campaign, protocol, mark, episode, day, method, direction, leiden_seed) duy nhất ở mọi dòng; TRIV_best mang chiều của điểm thắng ở ngày hợp lệ, trống ở ngày không hợp lệ.",
    "AUC v4 trong w1_auc.csv: d1_auc_q25.csv chỉ có days_* (run_d1.auc_q25 lọc PRESENCE) cho mọi chiến dịch, nên đọc auc_mean của d1_p5_summary.csv (io_pct, q = 0,25) cho Catalonia, Iran_5, Thailand và russia5_summary.json (auc_q25) cho Russia_5; đã đối chiếu: trùng d1_auc_q25.csv ở mọi ô days_* (chênh 0,0), summarize assert lại mỗi lần chạy (SV chọn 2026-12-06).",
    "Luồng dữ liệu: thư mục config dữ liệu = thư mục chứa data_source.stream_config (configs/t9c); dùng configs/t9c/paths.json (assert t9_config = configs/t9c/t9.json) cho load_campaign, như run_t9c --config-dir configs/t9c.",
    "Điểm TRIV: presence_baseline_scores(DW1, DW1, τ); baseline_scores đếm theo bài đăng (không theo sự kiện của lớp) và zero_delta_repost chỉ dùng lớp retweet, nên không có trùng sự kiện giữa các lớp; giống D1.",
    "Tỷ lệ cạnh hashtag tính trên đồ thị lớp hashtag của B1_chuan sau khi chọn β (seed community_seeds[0]), trước Leiden, chỉ gồm cạnh có trọng số > edge_tolerance; không phụ thuộc seed Leiden nên tính một lần mỗi ngày, ghi trên các dòng B1_chuan.",
    "estimate: khớp runtime_fit (T9c) trên day_wall_s của các ngày mẫu W1 theo số dòng DW1(τend), gộp mọi chiến dịch × giao thức; τq50 dự báo bằng cùng hàm khớp với số dòng DW1(τq50).",
    "Ngưỡng 2/3 của R3 đọc từ chuỗi r3.win_share_min của configs/w1.json (phần đầu '2/3'), so sánh bằng Fraction.",
    "Chạy chính thức vào reports/W1 (không --output-dir) đòi code_dirty = False và HEAD có tag w1-real-v1.",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def day_text(day):
    return pd.Timestamp(day).strftime("%Y-%m-%d")


# --- Config ---
def load_setup():
    """configs/w1.json, configs/t7.json, paths.json của thư mục config dữ liệu (thư mục chứa data_source.stream_config) và k_c (data_source.k_c); kiểm khớp các khóa."""
    w1, t7 = load_w1_config(), load_config()
    source = w1["data_source"]
    data_paths = json.loads((ROOT / Path(source["stream_config"]).parent / "paths.json").read_text(encoding="utf-8"))
    if data_paths["t9_config"] != source["stream_config"]:
        raise ValueError(f"t9_config của paths.json ({data_paths['t9_config']}) khác data_source.stream_config.")
    k_c = json.loads((ROOT / source["k_c"]["file"]).read_text(encoding="utf-8"))[source["k_c"]["key"]]
    methods = w1["methods"]
    if t7["control_min"] != w1["unit"]["control_min"] or [f"B0_K{k}" for k in t7["b0_clusters"]] != methods["b0"] or methods["b1"] != "B1_chuan":
        raise ValueError("configs/t7.json không khớp unit/methods của configs/w1.json.")
    if w1["sv_decisions"]["hashtag_edge_share"]["params"]["layer"] not in t7["ds1_layers"]:
        raise ValueError("Lớp hashtag không có trong ds1_layers.")
    return w1, t7, data_paths, k_c


def campaigns_of(w1):
    return [*w1["campaigns_main"], *w1["campaigns_descriptive"]]


def role_of(w1, campaign):
    return "main" if campaign in w1["campaigns_main"] else "descriptive"


def check_kc(data_paths, k_c, campaigns, control_min):
    """(d) k_c = ceil(P90) của IO trên covered_c{control_min} (p2_account_day_activity.csv), như check_k; lệch thì dừng."""
    table = pd.read_csv(ROOT / data_paths["t9_output_dir"] / P2_FILE)
    table = table.loc[table["scope"].eq(f"covered_c{control_min}") & table["label"].eq("IO")].set_index("campaign")
    for campaign in campaigns:
        if campaign not in k_c or campaign not in table.index:
            raise SystemExit(f"Thiếu k_c hoặc dòng p2 cho {campaign}. DỪNG.")
        if int(k_c[campaign]) != ceil_k(table.loc[campaign, "p90"]):
            raise SystemExit(f"k_c[{campaign}] = {k_c[campaign]} khác ceil(P90) = {ceil_k(table.loc[campaign, 'p90'])}. DỪNG.")


def load_streams(campaign, data_paths, t7, k_c):
    """Luồng D′ GOC (load_campaign, P1–P4 của T9) và VC (vc_stream với k_c), cùng danh sách (đợt, ngày phủ c = 1) của đợt đạt."""
    stream, daily, episodes, _, rules = load_campaign(campaign, data_paths, t7)
    capped = vc_stream(stream, daily, episodes, int(k_c[campaign]), rules, t7["control_min"])
    return {"GOC": stream, "VC": capped}, covered_days(daily, episodes, t7["control_min"])


# --- Một ngày ---
def blank_day_row(base, method, direction=np.nan, leiden_seed=np.nan):
    row = dict.fromkeys(DAY_COLUMNS, np.nan)
    row.update(base, method=method, direction=direction, leiden_seed=leiden_seed)
    return row


def run_day(stream, unit, campaign, protocol, mark, w1, t7, day_hook=None, pair_store="edges"):
    """Một (đợt, ngày) tại mốc mark trên luồng của giao thức: trả dict(rows, nulls, vectors {(method, seed): null}, g {(method, seed): G}, ttd {seed: bool}, eligible, x = số dòng DW1, wall).

    day_hook (tùy chọn, mặc định None; W1-ext, W1-drop): gọi một lần sau mỗi ngày hợp lệ với dict(base, day, tau, current, truth, layers, graphs, info, partitions, rows); không ảnh hưởng dòng kết quả, không tính vào day_wall_s.
    pair_store (tùy chọn, mặc định "edges"): cách lưu cặp của B1, xem t7_checkpoints.checkpoint_pairs. reports/W1 (tag w1-real-v1) sinh bằng cách lưu "table".
    """
    clock = perf_counter()
    day, episode = unit["day"], int(unit["episode"])
    stream_d = day_window(stream, day)
    if stream_d.empty or not stream_d["episode"].eq(episode).all():
        raise AssertionError(f"Ngày {day} không thuộc trọn đợt {episode}.")
    tau = tau_end(stream_d) if mark == "tau_end" else tau_q50(stream_d)
    history, current = observe(stream_d, tau, episode)
    assert_w1_cut(history, current, day, tau)
    if len(current) != len(history):
        raise AssertionError("W1: current khác history.")
    vd, nf, methods = w1["valid_day"], w1["null_g"], w1["methods"]
    check = valid_day(current, vd["min_io"], vd["min_ctrl"])
    floor = float(f1_floor(check["n_io"], check["n_ctrl"]))
    base = dict(campaign=campaign, protocol=protocol, role=role_of(w1, campaign), mark=mark, episode=episode, day=day_text(day), day_index_in_episode=int(unit["day_index_in_episode"]), tau=format_tau(tau), n_io=check["n_io"], n_ctrl=check["n_ctrl"], io_actions=int((~current["is_control"]).sum()), eligible=check["eligible"], floor=floor)
    out = dict(rows=[], nulls=[], vectors={}, g={}, ttd={}, eligible=check["eligible"], x=len(current))
    model_methods = [methods["b1"], *methods["b0"]]
    if not check["eligible"]:
        out["rows"] = [blank_day_row(base, method) for method in model_methods] + [blank_day_row(base, method, direction) for method, direction in TRIV_NAMES]
        wall = perf_counter() - clock
        for row in out["rows"]:
            row["day_wall_s"] = wall
        out["wall"] = wall
        return out
    seeds, layers = methods["leiden_seeds"], tuple(t7["ds1_layers"])
    at_end = mark == w1["marks"]["main"]
    key = f"W1_{campaign}_{protocol}_{mark}_{base['day']}"
    marks = pd.DataFrame([dict(episode=episode, q=np.nan, tau=tau, n_io=check["n_io"], n_ctrl=check["n_ctrl"], eligible=True)])
    skip = {result_key(dict(campaign=key, episode=episode, q=np.nan, tau=tau, method=method, seed=np.nan)) for method in T7_TRIV_METHODS}
    skip |= {result_key(dict(campaign=key, episode=episode, q=np.nan, tau=tau, method=name, seed=seed)) for name, _ in B1_VARIANTS if name != methods["b1"] for seed in seeds}
    share_layer = w1["sv_decisions"]["hashtag_edge_share"]["params"]["layer"]
    has_share = share_layer in layers
    partitions, graphs_hashtag, built = {}, {}, {}

    def keep(_, records):
        for record in records:
            partitions.setdefault((record["method"], record["seed"]), {}).setdefault(record["cluster"], set()).add(record["accountid"])

    def keep_graphs(_, method, graphs, info):
        if method == methods["b1"]:
            if has_share:
                graphs_hashtag["graph"] = graphs[layers.index(share_layer)]
            if day_hook is not None:
                built.update(graphs=graphs, info=info)

    events_fn = lambda history: build_events(history[MODEL_COLUMNS], layers)  # noqa: E731
    model_rows = list(iter_campaign_rows(stream_d, marks, events_fn, key, t7, layers, seeds, done=skip, progress=lambda _: None, partition_fn=keep, graphs_fn=keep_graphs, pair_store=pair_store))
    if sorted((row["method"], row["seed"]) for row in model_rows) != sorted((method, seed) for method in model_methods for seed in seeds):
        raise AssertionError(f"Dòng mô hình của iter_campaign_rows khác {model_methods} × seed.")
    population = set(current["accountid"])
    truth = set(current.loc[~current["is_control"], "accountid"])
    share = hashtag_edge_share(graphs_hashtag["graph"], truth) if at_end and has_share else dict(unweighted=np.nan, weighted=np.nan)
    ttd_cfg = w1["marks"]["ttd_day"]
    for model in model_rows:
        row = blank_day_row(base, model["method"], leiden_seed=int(model["seed"]))
        row.update({column: model[column] for column in ("f1_star", "precision_star", "recall_star", "nmi", "n_clusters_ge2", "n_io_clusters_ge2", "largest_io_cluster_share", "beta_retweet", "beta_hashtag", "beta_mention", "beta_url", "runtime_s")})
        row["g"] = float(normalized_gain(model["f1_star"], floor))
        clusters = partitions[(model["method"], model["seed"])]
        partition = [clusters[index] for index in sorted(clusters)]
        if at_end:
            g_obs, f1, _ = g_observed(partition, population, truth)
            if abs(f1 - model["f1_star"]) > 1e-12 or abs(g_obs - row["g"]) > 1e-12:
                raise AssertionError(f"G quan sát của null khác f1_star của {model['method']}/{model['seed']}.")
            null = g_permutation_null(partition, population, truth, nf["n_perm"], nf["seed"])
            if len(null) != nf["n_perm"]:
                raise AssertionError("Null không đủ số hoán vị.")
            summary = null_summary(g_obs, null, nf["quantile"])
            row.update(summary)
            out["vectors"][(model["method"], int(model["seed"]))] = null
            out["g"][(model["method"], int(model["seed"]))] = g_obs
            out["nulls"].append(dict(dataset=DATASET, scenario=campaign, mode=protocol, p1_methods=np.nan, data_seed=np.nan, method=model["method"], leiden_seed=int(model["seed"]), mark=mark, n_io=check["n_io"], n_eval=len(population), g_observed=g_obs, **summary, n_perm=nf["n_perm"], perm_seed=nf["seed"], episode=episode, day=base["day"]))
            if model["method"] == methods["b1"]:
                row["ttd_hit"] = ttd_hit(partition, population, truth, ttd_cfg["precision_min"], ttd_cfg["recall_min"])
                out["ttd"][int(model["seed"])] = row["ttd_hit"]
        if model["method"] == methods["b1"]:
            row.update(hashtag_io_ctrl_share_unw=share["unweighted"], hashtag_io_ctrl_share_w=share["weighted"])
        out["rows"].append(row)
    started = perf_counter()
    ts = w1["trivial_scores"]
    table = w1_trivial_table(current, lambda cur: presence_baseline_scores(cur, cur, tau)[list(W1_SCORES)], ts["tiebreak"]["permutation_seeds"], tuple(ts["assert_auc_half"]["scores"]), ts["assert_auc_half"]["value"], ts["assert_auc_half"]["tolerance"])
    each = (perf_counter() - started) / (len(table) + 1)
    triv = []
    for found in table.to_dict("records"):
        row = blank_day_row(base, f"TRIV_{found['method']}", found["direction"])
        row.update(auc=found["auc"], f1_star=found["f1_mean20"], f1_mean20=found["f1_mean20"], f1_min=found["f1_min"], f1_max=found["f1_max"], f1_std=found["f1_std"], g=float(normalized_gain(found["f1_mean20"], floor)), runtime_s=each)
        triv.append(row)
    best = max(triv, key=lambda row: row["f1_mean20"])
    triv.append({**best, "method": "TRIV_best", "best_of": f"{best['method']}_{best['direction']}"})
    out["rows"].extend(triv)
    wall = perf_counter() - clock
    for row in out["rows"]:
        row["day_wall_s"] = wall
    out["wall"] = wall
    if day_hook is not None:
        ordered = {name: [clusters[index] for index in sorted(clusters)] for name, clusters in partitions.items()}
        day_hook(dict(base=base, day=day, tau=tau, current=current, truth=truth, layers=layers, graphs=built["graphs"], info=built["info"], partitions=ordered, rows=out["rows"]))
    return out


def run_episode(stream, days, campaign, protocol, mark, w1, t7, day_hook=None, pair_store="edges"):
    """Mọi ngày phủ của một đợt; tại τend thêm null cấp đợt (D5) theo (method, seed) và TTD. Trả (dòng ngày, dòng null, dòng đợt row_kind = seed, giây). day_hook, pair_store: xem run_day."""
    clock = perf_counter()
    rows, nulls, vectors, gains = [], [], {}, {}
    for unit in days.sort_values("day").to_dict("records"):
        found = run_day(stream, unit, campaign, protocol, mark, w1, t7, day_hook, pair_store)
        rows += found["rows"]
        nulls += found["nulls"]
        for key, null in found["vectors"].items():
            vectors.setdefault(key, []).append(null)
            gains.setdefault(key, []).append(found["g"][key])
    episode_rows = []
    nf = w1["null_g"]
    for (method, seed), arrays in sorted(vectors.items()):
        g_episode = float(np.mean(gains[(method, seed)]))
        summary = null_summary(g_episode, episode_null(arrays), nf["quantile"])
        row = dict.fromkeys(EPISODE_COLUMNS, np.nan)
        row.update(campaign=campaign, protocol=protocol, role=role_of(w1, campaign), mark=mark, episode=int(days["episode"].iloc[0]), method=method, leiden_seed=seed, row_kind="seed", g_observed_episode=g_episode, g_null_mean_episode=summary["g_null_mean"], g_null_p95_episode=summary["g_null_p95"], above_p95_episode=summary["above_p95"], n_days=len(arrays))
        episode_rows.append(row)
    return rows, nulls, episode_rows, perf_counter() - clock


# --- Tệp ---
def read_table(path, columns):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != list(columns):
        raise ValueError(f"{path} không đúng schema.")
    return frame


def write_table(path, frame, columns):
    temp = Path(path).with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, columns=columns)
    temp.replace(path)


def ds2_digest(path):
    """sha256 của các dòng dataset = DS2-v2 (cột W1-sim, dạng chuỗi) trong w1_null_g.csv; tệp chưa có thì băm bảng rỗng. Luôn băm với CRLF, vì giá trị đã ghi sinh trên Windows."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        frame = pd.DataFrame(columns=SIM_NULL_COLUMNS)
    else:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame = frame.loc[frame["dataset"].eq("DS2-v2"), SIM_NULL_COLUMNS]
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8")).hexdigest()


def ensure_null_schema(path):
    """w1_null_g.csv: thêm cột episode, day ở cuối (để trống ở dòng có sẵn) nếu tệp còn schema W1-sim; assert băm dòng DS2-v2 không đổi."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    header = pd.read_csv(path, dtype=str, keep_default_na=False, nrows=0).columns.tolist()
    if header == NULL_COLUMNS:
        return
    if header != SIM_NULL_COLUMNS:
        raise ValueError(f"{path} có schema lạ.")
    before = ds2_digest(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).assign(episode="", day="")
    write_table(path, frame, NULL_COLUMNS)
    if ds2_digest(path) != before:
        raise AssertionError("Dòng DS2-v2 của w1_null_g.csv bị đổi khi thêm cột.")


def episode_plan(units, args):
    if args.episodes:
        units = units.loc[units["episode"].isin(args.episodes)]
    return units


def done_episodes(files, plan, w1):
    """Đợt đã xong theo (campaign, protocol, mark, episode): đủ dòng ngày (mọi ngày của đợt, đúng số dòng theo eligible), đủ dòng null (τend) và dòng đợt row_kind = seed (τend). Đợt dở dang bị xóa khỏi cả ba tệp; trả (tập đã xong, số đợt bị xóa để chạy lại)."""
    per_day, nulls, episodes = read_table(files["per_day"], DAY_COLUMNS), read_table(files["null"], NULL_COLUMNS), read_table(files["per_episode"], EPISODE_COLUMNS)
    real = nulls.loc[nulls["dataset"].eq(DATASET)]
    methods = w1["methods"]
    n_model, n_seed = 1 + len(methods["b0"]), len(methods["leiden_seeds"])
    day_groups = {key: part for key, part in per_day.groupby(DAY_KEY, sort=False)}
    null_count = real.groupby(["scenario", "mode", "mark", "episode"]).size().to_dict() if len(real) else {}
    seed_rows = episodes.loc[episodes["row_kind"].eq("seed")]
    episode_count = seed_rows.groupby(DAY_KEY).size().to_dict() if len(seed_rows) else {}
    done = set()
    for key, days in plan.items():
        part = day_groups.get(key)
        if part is None:
            continue
        eligible = part.groupby("day")["eligible"].first().eq("True")
        expected_days = set(days)
        sizes = part.groupby("day").size()
        ok = set(sizes.index) == expected_days and all(sizes[day] == (n_model * n_seed if eligible[day] else n_model) + len(TRIV_NAMES) for day in sizes.index)
        n_eligible = int(eligible.sum())
        at_end = key[2] == w1["marks"]["main"]
        ok = ok and null_count.get(key, 0) == (n_model * n_seed * n_eligible if at_end else 0)
        ok = ok and episode_count.get(key, 0) == (n_model * n_seed if at_end and n_eligible else 0)
        if ok:
            done.add(key)
    started = {key for key in day_groups} | set(null_count) | set(episode_count)
    partial = {key for key in started if key in plan and key not in done}
    if partial:
        drop = lambda frame, columns: frame.loc[[tuple(row) not in partial for row in frame[columns].itertuples(index=False)]]  # noqa: E731
        before = ds2_digest(files["null"])
        write_table(files["per_day"], drop(per_day, DAY_KEY), DAY_COLUMNS)
        keep_null = nulls.loc[[dataset != DATASET or tuple(row) not in partial for dataset, row in zip(nulls["dataset"], nulls[["scenario", "mode", "mark", "episode"]].itertuples(index=False))]]
        write_table(files["null"], keep_null, NULL_COLUMNS)
        write_table(files["per_episode"], drop(episodes, DAY_KEY), EPISODE_COLUMNS)
        if ds2_digest(files["null"]) != before:
            raise AssertionError("Dòng DS2-v2 của w1_null_g.csv bị đổi khi xóa đợt dở dang.")
    return done, len(partial)


# --- run.json ---
def run_payload(w1, data_paths, k_c, files, extra=None):
    source = w1["data_source"]
    return dict(task="W1-real", review=w1["review"], config_w1_tag=W1_CONFIG_TAG, config_w1_matches_tag=config_matches_tag(PATHS["w1_config"], W1_CONFIG_TAG), code_tag_expected=W1_REAL_TAG, data_source=dict(stream_config=source["stream_config"], paths=str(Path(source["stream_config"]).parent / "paths.json").replace("\\", "/"), t9_output_dir=data_paths["t9_output_dir"], k_c_file=source["k_c"]["file"]), k_c_used={campaign: int(k_c[campaign]) for campaign in campaigns_of(w1)}, sv_decisions_post_tag=dict(date=DECIDED, status=STATUS, items=SV_DECISIONS_POST_TAG), deviations=DEVIATIONS, outputs={name: Path(path).name for name, path in files.items()}, **(extra or {}))


KEPT_KEYS = ("ds2_null_sha256", "rerun_episodes_by_invocation")


def kept_extra(files):
    """Khóa của parts.w1_real cần giữ qua các lần gọi write_run_json (băm dòng DS2-v2, số đợt chạy lại theo lần chạy)."""
    path = Path(files["run"])
    old = json.loads(path.read_text(encoding="utf-8")).get("parts", {}).get("w1_real", {}) if path.is_file() else {}
    return {key: old[key] for key in KEPT_KEYS if key in old}


def output_files(out_dir, w1):
    names = w1["outputs"]
    return dict(per_day=out_dir / names["w1_real"]["per_day"], per_episode=out_dir / names["w1_real"]["per_episode"], valid_days=out_dir / names["w1_real"]["valid_days"], f_r3=out_dir / names["w1_real"]["f_r3"], null=out_dir / names["null"]["null_g"], run=out_dir / names["run"])


def guard(args):
    """Chạy chính thức vào reports/W1: code sạch (src scripts configs tests) và HEAD có tag w1-real-v1. --output-dir phải nằm ngoài reports/."""
    if args.output_dir:
        out = Path(args.output_dir).resolve()
        if out == ROOT or ROOT / "reports" in [out, *out.parents]:
            raise SystemExit("--output-dir phải nằm ngoài reports/ của repo.")
        return out
    if args.command == "run" and args.episodes:
        raise SystemExit("--episodes chỉ dùng với --output-dir (chạy khói).")
    if git_info()["code_dirty"] or git_tag() != W1_REAL_TAG:
        raise SystemExit(f"TỪ CHỐI: chạy vào reports/ cần code_dirty = False và HEAD có tag {W1_REAL_TAG} (tag hiện tại: {git_tag()}).")
    return ROOT / PATHS["w1_output_dir"]


# --- Lệnh con ---
def count_units(w1, t7, data_paths, k_c, campaigns):
    """Bảng ngày phủ tại τend (VALID_COLUMNS) của mọi chiến dịch × giao thức; assert tập ngày hợp lệ GOC = VC."""
    vd = w1["valid_day"]
    tables = []
    for campaign in campaigns:
        streams, units = load_streams(campaign, data_paths, t7, k_c)
        found = {protocol: w1_day_units(streams[protocol], units, vd["min_io"], vd["min_ctrl"], "tau_end") for protocol in PROTOCOLS}
        keys = ["episode", "day", "valid"]
        if not found["GOC"][keys].equals(found["VC"][keys]):
            raise SystemExit(f"{campaign}: tập ngày hợp lệ tại τend khác giữa GOC và VC. DỪNG.")
        for protocol, frame in found.items():
            tables.append(frame.assign(campaign=campaign, protocol=protocol, role=role_of(w1, campaign), day=frame["day"].map(day_text), tau_end=frame["tau"].map(format_tau), floor=f1_floor(frame["n_io"], frame["n_ctrl"])))
        print(f"[{campaign}] {len(units)} ngày phủ, {int(found['GOC']['valid'].sum())} ngày hợp lệ.", flush=True)
    return pd.concat(tables, ignore_index=True)[VALID_COLUMNS]


def f_block(valid, w1):
    """Khóa f của w1_f_r3.json: số đếm theo chiến dịch × giao thức và f_verdict."""
    detail, counts = {}, {}
    for (protocol, campaign), part in valid.groupby(["protocol", "campaign"], sort=True):
        ok = part.loc[part["valid"].astype(str).eq("True")]
        n_ep = int(ok["episode"].nunique())
        counts.setdefault(protocol, {})[campaign] = n_ep
        detail.setdefault(protocol, {})[campaign] = dict(role=role_of(w1, campaign), n_qualified_episodes_with_covered_day=int(part["episode"].nunique()), n_covered_days=len(part), n_valid_days=len(ok), n_episodes_with_valid_day=n_ep)
    return dict(f_verdict(counts, w1), counts=detail, mark=w1["sv_decisions"]["f_counting"]["params"]["mark"])


def write_json(path, payload):
    temp = Path(path).with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def cmd_count(args, w1, t7, data_paths, k_c, files, started_utc):
    clock = perf_counter()
    campaigns = args.campaign or campaigns_of(w1)
    valid = count_units(w1, t7, data_paths, k_c, campaigns)
    valid.to_csv(files["valid_days"], index=False)
    f = f_block(valid, w1)
    old = json.loads(files["f_r3"].read_text(encoding="utf-8")) if files["f_r3"].is_file() else {}
    old["f"] = f
    if not f["passed"]:
        old["r3"] = dict(r3_verdict({}, {}, w1, f_passed=False), note="F không đạt: không chạy B1 dưới W1 (Cổng 2).")
        old["conclusion"] = CONCLUSION_FAIL
    write_json(files["f_r3"], old)
    for protocol, item in f["by_protocol"].items():
        print(f"F {protocol}: đợt có ngày hợp lệ {item['n_episodes_with_valid_day']} → {'đạt' if item['passed'] else 'không đạt'}", flush=True)
    print(f"F: {'ĐẠT' if f['passed'] else 'KHÔNG ĐẠT'} (cả GOC và VC).", flush=True)
    write_run_json(files["run"], "w1_real", run_payload(w1, data_paths, k_c, files, kept_extra(files)), args, {"count": round(perf_counter() - clock, 1)}, started_utc)


def cmd_estimate(args, w1, t7, data_paths, k_c):
    """Chạy đủ các ngày mẫu (phân vị 0, 50, 90, 100 theo số dòng DW1(τend)) mỗi chiến dịch × giao thức; khớp day_wall_s theo số dòng; in giờ τend, τq50 (không ghi tệp)."""
    vd = w1["valid_day"]
    points, plans = [], []
    for campaign in args.campaign or campaigns_of(w1):
        streams, units = load_streams(campaign, data_paths, t7, k_c)
        for protocol in args.protocol or PROTOCOLS:
            for mark in MARKS:
                found = w1_day_units(streams[protocol], units, vd["min_io"], vd["min_ctrl"], mark)
                ok = found.loc[found["valid"]].assign(x=lambda frame: frame["io_actions"] + frame["ctrl_actions"])
                plans.append(dict(campaign=campaign, protocol=protocol, mark=mark, n_days=len(ok), x=ok["x"].to_numpy()))
                if mark != "tau_end" or ok.empty:
                    continue
                ordered = ok.sort_values("x", kind="stable").reset_index(drop=True)
                picks = sorted({int(round(p * (len(ordered) - 1))) for p in args.sample_quantiles})
                for index in picks:
                    unit = ordered.iloc[index]
                    result = run_day(streams[protocol], unit, campaign, protocol, mark, w1, t7)
                    points.append(dict(campaign=campaign, protocol=protocol, x=result["x"], wall=result["wall"]))
                    print(f"[{campaign} {protocol}] mẫu x={result['x']} dòng: {result['wall']:.2f}s", flush=True)
    points = pd.DataFrame(points)
    fit = runtime_fit(points["x"], points["wall"])
    print(f"Khớp log(giây) = a + b·log(dòng): a={fit['a']:.3f} b={fit['b']:.3f} R²={fit['r2']:.3f} n={fit['n_points']} (x {int(points['x'].min())}–{int(points['x'].max())})", flush=True)
    rows = []
    for plan in plans:
        hours = predict_hours(fit, plan["x"], 1) if plan["n_days"] else dict(hours=0.0, hours_p10=0.0, hours_p90=0.0)
        rows.append(dict(campaign=plan["campaign"], protocol=plan["protocol"], mark=plan["mark"], n_valid_days=plan["n_days"], x_max=int(plan["x"].max()) if plan["n_days"] else 0, hours_p10=round(hours["hours_p10"], 3), hours_p50=round(hours["hours"], 3), hours_p90=round(hours["hours_p90"], 3)))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False), flush=True)
    print(table.groupby("mark")[["hours_p10", "hours_p50", "hours_p90"]].sum().round(3).to_string(), flush=True)


def cmd_run(args, w1, t7, data_paths, k_c, files, started_utc):
    ensure_null_schema(files["null"])
    digest = ds2_digest(files["null"])
    data = {campaign: load_streams(campaign, data_paths, t7, k_c) for campaign in args.campaign or campaigns_of(w1)}
    order = sorted(data, key=lambda campaign: len(data[campaign][0]["GOC"]))
    plan = {}
    for protocol in args.protocol or PROTOCOLS:
        for campaign in order:
            units = episode_plan(data[campaign][1], args)
            for episode, days in units.groupby("episode", sort=True):
                plan[(campaign, protocol, args.mark, str(int(episode)))] = days
    done, rerun = done_episodes(files, {key: {day_text(day) for day in days["day"]} for key, days in plan.items()}, w1)
    if rerun:
        print(f"Chạy lại {rerun} đợt dở dang (đã xóa khỏi CSV).", flush=True)
    print(f"Kế hoạch: {len(plan)} đợt, đã xong {len(done & set(plan))}.", flush=True)
    old = kept_extra(files)
    if old.get("ds2_null_sha256", digest) != digest:
        raise AssertionError("Băm dòng DS2-v2 của w1_null_g.csv khác run.json.")
    rerun_log = {**old.get("rerun_episodes_by_invocation", {}), started_utc: rerun}
    extra = dict(ds2_null_sha256=digest)
    runtimes = {}
    current = None
    for key, days in plan.items():
        if key in done:
            continue
        campaign, protocol, mark, _ = key
        if current is not None and current != (campaign, protocol, mark):
            write_run_json(files["run"], "w1_real", run_payload(w1, data_paths, k_c, files, dict(extra, rerun_episodes_by_invocation=rerun_log)), args, {name: round(value, 1) for name, value in runtimes.items()}, started_utc)
            runtimes = {}
        current = (campaign, protocol, mark)
        rows, nulls, episode_rows, seconds = run_episode(data[campaign][0][protocol], days, campaign, protocol, mark, w1, t7)
        append_rows(files["per_day"], rows, DAY_COLUMNS)
        if nulls:
            append_rows(files["null"], nulls, NULL_COLUMNS)
        if episode_rows:
            append_rows(files["per_episode"], episode_rows, EPISODE_COLUMNS)
        name = f"{campaign}|{protocol}|{mark}"
        runtimes[name] = runtimes.get(name, 0.0) + seconds
        n_ok = sum(1 for row in rows if row["method"] == "TRIV_best" and row["eligible"])
        print(f"[{campaign} {protocol} {mark}] đợt {key[3]}: {len(days)} ngày, {n_ok} hợp lệ, {seconds:.1f}s", flush=True)
    if ds2_digest(files["null"]) != digest:
        raise AssertionError("Dòng DS2-v2 của w1_null_g.csv đã đổi.")
    write_run_json(files["run"], "w1_real", run_payload(w1, data_paths, k_c, files, dict(extra, rerun_episodes_by_invocation=rerun_log)), args, {name: round(value, 1) for name, value in runtimes.items()}, started_utc)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["count", "estimate", "run"])
    parser.add_argument("--mark", choices=MARKS, default=None, help="run: mốc (tau_end chính, tau_q50 thăm dò).")
    parser.add_argument("--campaign", nargs="+", default=None, help="Chỉ các chiến dịch này (mặc định 4 chiến dịch của configs/w1.json).")
    parser.add_argument("--protocol", nargs="+", choices=PROTOCOLS, default=None, help="Chỉ các giao thức này (mặc định GOC rồi VC).")
    parser.add_argument("--episodes", nargs="+", type=int, default=None, help="Chạy khói: chỉ các đợt này (cần --output-dir).")
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả ngoài reports/ (chạy khói); mặc định w1_output_dir.")
    parser.add_argument("--sample-quantiles", nargs="+", type=float, default=[0.0, 0.5, 0.9, 1.0], help="estimate: phân vị số dòng của ngày mẫu.")
    args = parser.parse_args(argv)
    if args.command == "run" and args.mark is None:
        raise SystemExit("run cần --mark.")
    return args


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    w1, t7, data_paths, k_c = load_setup()
    unknown = set(args.campaign or ()) - set(campaigns_of(w1))
    if unknown:
        raise SystemExit(f"Chiến dịch không có trong configs/w1.json: {sorted(unknown)}.")
    check_kc(data_paths, k_c, campaigns_of(w1), t7["control_min"])
    if args.command == "estimate":
        cmd_estimate(args, w1, t7, data_paths, k_c)
        return
    out_dir = guard(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = output_files(out_dir, w1)
    started_utc = now()
    if not config_matches_tag(PATHS["w1_config"], W1_CONFIG_TAG):
        raise SystemExit(f"TỪ CHỐI: {PATHS['w1_config']} khác bản ở tag {W1_CONFIG_TAG}.")
    if args.command == "count":
        cmd_count(args, w1, t7, data_paths, k_c, files, started_utc)
    else:
        cmd_run(args, w1, t7, data_paths, k_c, files, started_utc)


if __name__ == "__main__":
    main()
