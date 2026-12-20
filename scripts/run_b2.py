"""B2-run (configs/b2.json, tag b2-v4): co-retweet và chuỗi hashtag dưới v4 và W1, GOC và VC; bản repo và bản không lọc (B2_coRT_nofilter, Review-2026-12-20 §6.2) làm độ nhạy.

Lệnh con:
- estimate: đếm theo đơn vị (số dòng D(τ), tài khoản, cặp co-retweet, tài khoản–ngày đạt lọc L = 3), đo thời gian trên đơn vị mẫu (null với nhãn giả), ghi b2_runtime_estimate.csv; không tính chỉ số.
- stage-a (không nhãn): dựng mạng, lọc, gắn cờ cho 8 cấu hình, bản repo và nofilter; ghi b2_flag_summary.csv, b2_filter_counts.csv, b2_na_cells.csv, b2_raw_weight_dist.csv; cổng kiểm với pre_registration_counts, cổng nofilter, cổng trùng giai đoạn A trước (STAGE_A_PRIOR).
- stage-b (có nhãn): Leiden 42–44 và _cc (nofilter không có _cc), chỉ số trên tập đánh giá, null hoán vị G (cấp đơn vị và cấp đợt); ghi b2_per_unit.csv, b2_null_g.csv. Đơn vị chạy tiếp là đợt.
Phân hoạch, mạng, accountid chỉ giữ trong bộ nhớ; CSV chỉ chứa số tổng hợp (CC BY-NC-ND).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import namedtuple
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_p6_vc import load_campaign, peak_memory_mb, seckin_dir  # noqa: E402
from scripts.run_t13 import _text  # noqa: E402
from scripts.run_t7 import campaign_files, git_info  # noqa: E402
from scripts.run_w1_real import check_kc  # noqa: E402
from scripts.summarize_qt19 import assert_no_account_ids  # noqa: E402
from src.eval.metrics import partition_metrics  # noqa: E402
from src.eval.p6_variants import io_marks, vc_marks, vc_stream  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.seckin_protocol import observed_at  # noqa: E402
from src.eval.t7_checkpoints import assert_not_future, format_tau, leiden_multiplex, load_config, observe  # noqa: E402
from src.eval.t9c import predict_hours, runtime_fit  # noqa: E402
from src.eval.w1 import assert_w1_cut, config_matches_tag, day_window, episode_null, g_observed, g_permutation_null, load_w1_config, null_summary, tau_end, write_run_json  # noqa: E402
from src.graph.b2_filters import na_by_design  # noqa: E402
from src.graph.b2_network import components_partition, coretweet_graphs, coretweet_network, flagged_nodes, hashtag_network, hashtag_table, raw_weight  # noqa: E402

PATHS = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
CONFIG_TAG, CODE_TAG = "b2-v4", "b2-run-v5"
STAGE_A_PRIOR = "cec40e7"
REPO = "coRT_repo"
PROTOCOLS, MODES = ("GOC", "VC"), ("W1", "v4")
SNAP_TOL = 1e-12
NA_TEXT = "không áp dụng"
Mark = namedtuple("Mark", ["episode", "tau"])
KEY = ["campaign", "protocol", "mode", "role", "episode", "day", "q", "tau"]
FLAG_COLUMNS = [*KEY, "config", "family", "variant", "n_nodes", "n_eval", "n_windows", "cort_weight_raw", "n_edges_raw", "n_edges_raw_union", "n_edges_after_filter", "n_flagged", "n_flagged_eval", "hseq_n_active", "hseq_n_seq_days", "hseq_n_pairs"]
FILTER_COLUMNS = ["campaign", "protocol", "mode", "episode", "day", "q", "window_index", "window_overlaps_episode", "config", "n_edges_raw", "n_edges_disparity_fixed", "n_edges_disparity_repo", "n_edges_overlap_fixed", "n_edges_overlap_repo", "n_nodes_flagged_fixed", "n_nodes_flagged_repo"]
NA_COLUMNS = ["config", "campaign", "protocol", "mode", "applicable", "na_reason"]
WEIGHT_COLUMNS = ["campaign", "protocol", "mode", "n_units", "n_windows_with_edges", "n_edges_raw", "share_weight_eq_1", "weight_p50", "weight_p90", "weight_p99", "weight_max", "share_windows_all_equal_weight", "share_edges_dyad"]
UNIT_COLUMNS = [*KEY, "config", "method", "family", "variant", "clustering", "leiden_seed", "applicable", "na_reason", "n_io", "n_ctrl", "n_eval", "n_nodes", "f1_star", "precision_star", "recall_star", "floor", "g", "nmi", "n_clusters_ge2", "n_flagged", "n_edges_after_filter", "flagged_share_eval", "g_null_mean", "g_null_p95", "above_p95", "g_excess", "g_excess_raw", "runtime_s"]
NULL_COLUMNS = ["level", *KEY, "config", "method", "clustering", "leiden_seed", "n_io", "n_eval", "g_observed", "g_null_mean", "g_null_p95", "above_p95", "g_excess", "g_excess_raw", "n_perm", "perm_seed", "n_days"]
ESTIMATE_COLUMNS = ["campaign", "protocol", "mode", "episode", "day", "q", "n_rows_D_tau", "n_nodes", "n_eval", "cort_weight_raw", "n_ad_L3", "sampled", "measured_s", "predicted_s", "peak_rss_mb"]
SV_DECISIONS_POST_TAG = {
    "1_float_noise": "|G vượt null| < 1e-12 đặt bằng 0 ở cấp đơn vị và cấp đợt, trước khi gộp và trước read_rule; giá trị thô giữ ở g_excess_raw. Cờ > P95 = (g_observed − g_null_p95) > 1e-12 ở cả hai cấp, tính trong mã B2 (không sửa null_summary, episode_null): G đợt là trung bình một chiều còn episode_null trung bình theo trục 0, hai số bằng nhau về toán có thể lệch cỡ 2e-16 (toàn cụm đơn, Catalonia đợt 35).",
    "2_loco_tie": "Hòa theo thứ tự chữ cái của protocol_v3.loco_choice (method rồi mã cấu hình). Assert so giá trị với max trực tiếp (1e-12), không so tên; tied_with liệt kê cấu hình trong 1e-12 của max. Hòa trong 1e-12 mà loco_choice không trả phần tử đầu theo chữ cái (nhiễu số thực): dừng và báo SV.",
    "3_pool4": "TRIV_LOCO_v4_pool4 (chỉ dưới v4): assert chọn days_history/high ở 8/8 ô, trùng TRIV_LOCO_v4; so sánh với pool4 trùng hệt bản chính, là bằng chứng độ bền của lựa chọn, không phải so sánh độc lập.",
    "4_order": "Nút của Leiden và _cc sắp theo khóa tài khoản; nút và cạnh của mọi mạng thêm theo thứ tự sắp xếp (cạnh (u < v)).",
    "5_repost_source": "Tính duy nhất của reposted_postid kiểm trên mọi dòng repost có reposted_postid khác rỗng trong parquet của chiến dịch (rộng hơn D′). b2-v3 (sv_decisions.coretweet_grouping): số bài vi phạm trong D′ / chỉ ngoài D′ và số dòng thiếu reposted_accountid phải đúng expected_violations, khác thì dừng (kể cả khi on_fail = ghi nhận); vi phạm đã biết được ghi nhận vào run.json, không bỏ bài, cách gom giữ theo reposted_postid.",
    "6_leiden_single_layer": "Mỗi lần Leiden gọi leiden_multiplex([mạng], nút, seed, [số cạnh]) và [1.0]; assert hai phân hoạch trùng.",
    "7_cc": "_cc: một dòng mỗi đơn vị, leiden_seed trống, một null; ô theo cấu hình gốc (coRT_repo_cc theo ô của coRT_repo).",
    "8_null_cache": "Null lưu tạm trong một đơn vị theo khóa = tập các cụm cắt theo tập đánh giá (tập đánh giá và tập IO cố định trong đơn vị); test kiểm trùng bản không lưu tạm.",
    "9_t0": "v4: t0 = t_min nhỏ nhất của luồng của chính giao thức, cửa sổ 7 ngày; W1: t0 = 00:00 UTC của ngày d, cửa sổ 1 ngày (đúng một cửa sổ).",
    "10_hseq": "'≥ L bài không repost' đếm mọi bài không repost của tài khoản–ngày (có hay không có hashtag), như filter_active; 'theo chữ cái' = sorted của Python trên chuỗi, như mã gốc.",
    "11_units": "Chỉ mốc q = 0,25 eligible (VC: eligible_vc của vc_marks) dưới v4; ngày hợp lệ của w1_valid_days.csv dưới W1.",
    "12_by_design": "Ô by_design vẫn dựng mạng; assert không gắn cờ tài khoản nào ở mọi đơn vị.",
    "13_filter_counts": "b2_filter_counts.csv chỉ ghi cửa sổ có ≥ 1 cạnh trước lọc; window_overlaps_episode: cửa sổ giao [ngày đầu, ngày cuối + 1) của đợt (W1 luôn True).",
    "14_estimate_null": "estimate đo thời gian null bằng nhãn giả (một nửa tập đánh giá chọn ngẫu nhiên, seed 0); chỉ ghi số giây, không in, không lưu G hay F1*.",
    "15_zero_tol": "sign_flip_row dùng zero_tol của configs/nh23.json (1e-12).",
    "16_holm": "Họ Holm = cặp × chế độ trên dòng role = chính của 3 chiến dịch chính; ô không áp dụng có p = NaN nên tự ra khỏi họ.",
    "17_b1_p6": "Độ nhạy B1 từ P6 main: run_d1.b1_tables trên bản sao b1_sources trong bộ nhớ (Catalonia, Iran_5 GOC = p6_main); không sửa config.",
    "18_reading_rule": "reading_rule đếm riêng 'thua', 'không kết luận' và ô không áp dụng; câu chỉ viết khi không ô nào 'vượt'. (thay bởi 21 từ b2-run-v4)",
    "20_gate_1c": "Cổng kiểm v4 so với bảng đếm 1c (pre_registration_counts) theo đúng định nghĩa 1c đã đếm, tìm bằng chẩn đoán chỉ đếm ngày 16/12/2026: co-retweet = tổng C(n, 2) theo (cửa sổ 7 ngày neo lúc 00:00 UTC của ngày đầu D′, reposted_postid), so cả v4_cort_max và v4_cort_max_episode; chuỗi hashtag = số cặp × ngày với lọc theo tài khoản–ngày (≥ L bài không repost và ≥ L hashtag khác nhau trong ngày), so bằng v4_hp3_max, v4_hp5_max. Hai số này chỉ dùng cho cổng kiểm, không vào mạng hay kết quả. Mạng vẫn theo config: t0 = min t_min của D′, lọc theo tài khoản, số cặp khác nhau. Sửa cổng kiểm sau khi stage-a dừng; mạng, bộ lọc và tham số không đổi; chưa thấy chỉ số B2 nào. Cổng W1 giữ nguyên. Khi có cổng lệch, stage-a chạy hết các cổng rồi mới dừng, in đủ danh sách lệch, không ghi tệp kết quả.",
    "19_tag_rule": "Chạy vào reports/B2: code_dirty = False (src, scripts, configs, tests), tag b2-run-v3 tồn tại và git diff --quiet b2-run-v3 -- src scripts configs; tests_match_tag chỉ ghi, không chặn. src/scripts/configs đổi so với tag: dừng, báo tệp. (từ b2-run-v4: tag là CODE_TAG hiện hành)",
    "21_reading_rule_b2_v4": "Câu kết luận theo sv_decisions.reading_rule.value của b2-v4: 'thua' khi mọi ô có áp dụng (chiến dịch chính đủ số đợt) có verdict 'thua'; 'không vượt' khi không ô nào vượt nhưng có ô 'không kết luận'; 'theo từng ô' khi có ô vượt. Không có ô áp dụng nào thì ghi 'không áp dụng', không ghi 'thua'. Câu đọc từ config.",
    "22_nofilter_runs": "coRT_nofilter chỉ có 3 lần chạy Leiden, không có _cc (sensitivity.nofilter.clustering.cc); số dòng per-unit, null và số dòng kỳ vọng tính theo runs_of. Cách hiểu của SV, hỏi GVHD ở review 09.",
    "23_nofilter_gate": "Cổng nofilter: (a) mọi cửa sổ n_edges_overlap = n_edges_disparity = n_edges_raw; (b) mọi đơn vị n_edges_after_filter = n_edges_raw_union, dưới W1 còn bằng n_edges_raw; (c) mọi đơn vị n_flagged, n_edges_after_filter của nofilter ≥ mọi cấu hình co-retweet khác, vì mỗi bộ lọc chỉ bỏ cạnh của đồ thị thô. (a), (b): sensitivity.nofilter.gate.sv_reading; (c): lựa chọn của SV, hỏi GVHD ở review 09.",
    "24_prior_gate": "Cổng trùng giai đoạn A trước (STAGE_A_PRIOR, kết quả của b2-run-v3): khi chạy đủ phạm vi, b2_flag_summary.csv (9 cấu hình cũ, cột cũ), b2_filter_counts.csv (toàn bộ) và b2_na_cells.csv (9 cấu hình cũ) phải trùng từng chuỗi với bản đã commit; chỉ chuẩn hóa ký tự xuống dòng (CRLF/LF). Lựa chọn của SV, hỏi GVHD ở review 09.",
    "25_raw_weight_dist": "b2_raw_weight_dist.csv gộp mọi (đơn vị × cửa sổ có ≥ 1 cạnh) của ô; dưới v4 một cửa sổ được tính lại ở mỗi đợt có nó. Phân vị np.quantile(method='inverted_cdf'); dyad = cả hai đầu bậc 1 trong cửa sổ; cửa sổ một cạnh tính là mọi cạnh cùng trọng số; ô không có cạnh để trống phân vị và tỷ lệ.",
    "26_compare_columns": "Sáu cột mới của b2_compare.csv tính cho vế B2 của cặp (B1_chuan–B2_LOCO: cấu hình được chọn của vế ref), từ b2_flag_summary.csv và b2_loco_choice.csv; trống khi ô không áp dụng; choice_campaigns trống ở nofilter (không qua LOCO).",
    "27_holm_g_excess": "Holm của G vượt null: mỗi phương pháp × chế độ là một họ (kể cả _cc, _repo, nofilter), chỉ ô có áp dụng của chiến dịch chính, trên p_sign_flip. Cặp nofilter–TRIV_LOCO trong b2_compare.csv cũng là họ riêng mỗi chế độ, dù role là độ nhạy (bổ sung cho 16).",
}
DEVIATIONS = [
    "b2_g_excess.csv và b2_summary.json (summarize_b2.py) chưa có trong outputs.files của configs/b2.json (b2-v4 chỉ ghi cột mới ở g_excess_note và số dòng ở expected_rows); khai báo trong script.",
    "b2_filter_counts.csv thêm cột khóa campaign, protocol, mode, episode, day, q, window_index, window_overlaps_episode (outputs.filter_counts_note chỉ liệt kê cột đếm).",
    "Cột của b2_flag_summary.csv do SV chọn (config không quy định); tổng trọng số trước lọc (cort_weight_raw) cho cổng kiểm ở đây.",
    "summarize_b2.py import cell_row (scripts/summarize_qt20.py), b1_tables, loco_tables, compare (scripts/run_d1.py), load_p5, r1_sources (run_b1_r5, summarize_nh23).",
    "G vượt null của B1 dưới v4 chỉ có ở Russia_5 (r5_null_g.csv); Catalonia, Iran_5 để trống, không chạy lại B1.",
    "Dưới v4 mỗi đợt một mốc nên phần độ nhạy theo ngày của b2_g_excess.csv trùng kết quả chính.",
    "Bảng đếm 1c (configs/b2.json pre_registration_counts, 10/12/2026) dưới v4 đếm theo định nghĩa khác mã chạy: co-retweet neo cửa sổ lúc 00:00 UTC của ngày đầu D′ (config và mã: min t_min của D′); chuỗi hashtag lọc theo tài khoản–ngày và đếm cặp × ngày (config và mã: lọc theo tài khoản, số cặp khác nhau). Cổng kiểm v4 tính lại hai số theo định nghĩa 1c chỉ để so (SV_DECISIONS_POST_TAG 20). Max qua mốc theo config / theo 1c, co-retweet: Catalonia GOC 21.667 / 21.374, VC 3.741 / 3.748; Iran_5 GOC 4.461 / 4.461, VC 411 / 411; Thailand GOC 65.322 / 65.329, VC 10.473 / 10.477; Russia_5 GOC 12.207 / 12.200, VC 1.333 / 1.327. Chuỗi hashtag L = 3, 5: Catalonia 0, 0 / 0, 0 (GOC và VC); Iran_5 GOC 2, 0 / 2, 0, VC 1, 0 / 1, 0; Thailand GOC 5, 1 / 5, 1, VC 2, 0 / 2, 0; Russia_5 GOC 53, 37 / 56, 34, VC 39, 5 / 41, 3. Đếm độc lập (không gọi b2_network.py) trùng mã ở cả 42 mốc v4. Sửa cổng kiểm sau khi stage-a dừng; mạng, bộ lọc và tham số không đổi; chưa thấy chỉ số B2 nào.",
    "parts.estimate của reports/B2/run.json và b2_runtime_estimate.csv là của b2-run-v3 (config b2-v3, chưa có coRT_nofilter); không chạy lại chính thức vì chỉ dùng để ước lượng thời gian và RAM.",
    "run.json: lần chạy của b2-run-v4 là bản ghi riêng; phần cùng tên do tag mã cũ ghi được đổi tên thành <phần>_<tag cũ> (ví dụ stage_a_b2-run-v3), chỉ giữ làm lịch sử, không cộng dồn thời gian.",
    "b2-run-v4 → b2-run-v5: stage-b của b2-run-v4 (21/12/2026) dừng ở đợt đầu tiên (Catalonia GOC W1, đợt 17) khi ghi dòng null cấp đợt: dưới W1 dòng này có tau trống, run_t13.append_rows gọi format_tau('') nên báo TypeError. Chỉ sửa cách ghi tệp (append_rows trong run_b2.py); mạng, phân cụm, chỉ số, null, quy tắc, tham số không đổi. Lúc sửa chưa xem giá trị chỉ số B2 nào: b2_per_unit.csv và b2_null_g.csv đã có dòng của đợt 17 nhưng chỉ đọc cột khóa để chẩn đoán; summarize_b2.py bị gọi một lần trên hai tệp dở dang này và dừng trước khi in hay ghi số nào. Hai tệp đã xóa và stage-b chạy lại từ đầu.",
    "Giai đoạn A chạy bằng b2-run-v4 (parts.stage_a của run.json), giai đoạn B và tổng hợp bằng b2-run-v5; mã giai đoạn A không đổi ở b2-run-v5 nên không chạy lại giai đoạn A.",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ref_value(spec):
    """Giá trị {file, key} của config (key dạng a.b là khóa lồng)."""
    data = read_json(ROOT / spec["file"])
    for key in spec["key"].split("."):
        data = data[key]
    return data


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snap(value, tol=SNAP_TOL):
    """SV_DECISIONS_POST_TAG 1: |x| < tol → 0."""
    return 0.0 if abs(value) < tol else float(value)


def above_p95(g, p95, tol=SNAP_TOL):
    """SV_DECISIONS_POST_TAG 1: cờ > P95 có dung sai nhiễu số thực."""
    return bool(g - p95 > tol)


# --- Config ---
def load_setup():
    cfg = read_json(ROOT / PATHS["b2_config"])
    w1, t7 = load_w1_config(), load_config()
    source = cfg["data_source"]
    data_paths = read_json(ROOT / source["paths"])
    if data_paths["t9_config"] != source["stream_config"]:
        raise SystemExit("t9_config của configs/t9c/paths.json khác data_source.stream_config. DỪNG.")
    k_c = ref_value(source["k_c"])
    seeds = [int(seed) for seed in ref_value(cfg["clustering"]["seeds"])]
    leiden = ref_value(cfg["clustering"]["leiden"])
    if leiden["layer_weights"] != "edge_count":
        raise SystemExit("configs/t7.json leiden.layer_weights khác edge_count. DỪNG.")
    nf = ref_value(cfg["null_g"]["ref"])
    if (nf["n_perm"], nf["seed"], nf["quantile"]) != (cfg["null_g"]["n_perm"], cfg["null_g"]["seed"], cfg["null_g"]["quantile"]):
        raise SystemExit("null_g của configs/b2.json khác configs/w1.json. DỪNG.")
    return dict(cfg=cfg, w1=w1, t7=t7, data_paths=data_paths, k_c=k_c, seeds=seeds, null=cfg["null_g"])


def config_specs(cfg):
    """8 cấu hình của lưới (variant serrano), bản repo và nofilter, theo thứ tự config. clusterings: các cách phân cụm của cấu hình (runs_of)."""
    out = {}
    for family, spec in cfg["methods"].items():
        for name, params in spec["grid"]["configs"].items():
            out[name] = dict(family=family, params=params, variant="serrano", clusterings=("leiden", "cc"))
    rep = cfg["sensitivity"]["repo"]["config"]
    out[REPO] = dict(family="coretweet", params=dict(alpha=rep["alpha"], k_overlap=rep["k_overlap"]), variant="repo", clusterings=("leiden", "cc"))
    nof = cfg["sensitivity"]["nofilter"]
    out[nof["config_id"]] = dict(family="coretweet", params=dict(alpha=None, k_overlap=None), variant=nof["impl"]["variant"], clusterings=("leiden",))
    return out


def runs_of(spec, seeds):
    """Các lần phân cụm của một cấu hình: [(clustering, seed)], Leiden theo từng seed rồi _cc (nếu có)."""
    return ([("leiden", seed) for seed in seeds] if "leiden" in spec["clusterings"] else []) + ([("cc", None)] if "cc" in spec["clusterings"] else [])


def nofilter_id(cfg):
    return cfg["sensitivity"]["nofilter"]["config_id"]


def expected_counts(cfg, specs, seeds):
    """Số dòng kỳ vọng đọc từ outputs.expected_rows; assert khớp công thức từ cấu trúc cấu hình."""
    exp = {key: item["value"] for key, item in cfg["outputs"]["expected_rows"].items() if isinstance(item, dict)}
    n_cells = len(campaigns_of(cfg)) * len(PROTOCOLS) * len(MODES)
    formula = dict(flag_summary=exp["n_units"] * len(specs), na_cells=len(specs) * n_cells, raw_weight_dist=n_cells, per_unit=exp["n_units"] * sum(len(runs_of(spec, seeds)) for spec in specs.values()))
    wrong = {key: (exp[key], value) for key, value in formula.items() if exp[key] != value}
    if wrong:
        raise SystemExit(f"outputs.expected_rows khác công thức (config, công thức): {wrong}. DỪNG.")
    return exp


def original_coretweet(cfg):
    """Cấu hình của lưới trùng giá trị gốc của mã (cột *_repo của b2_filter_counts)."""
    orig = cfg["methods"]["coretweet"]["grid"]["original"]
    found = [name for name, params in cfg["methods"]["coretweet"]["grid"]["configs"].items() if (params["alpha"], params["k_overlap"]) == (orig["alpha"], orig["k_overlap"])]
    if len(found) != 1 or (orig["alpha"], orig["k_overlap"]) != (cfg["sensitivity"]["repo"]["config"]["alpha"], cfg["sensitivity"]["repo"]["config"]["k_overlap"]):
        raise SystemExit("Cấu hình gốc co-retweet không xác định duy nhất hoặc khác sensitivity.repo.config. DỪNG.")
    return found[0]


def campaigns_of(cfg):
    return list(cfg["run_order"]["campaigns"])


def role_of(cfg, campaign):
    return "main" if campaign in cfg["campaigns_main"] else "descriptive"


def window_days(cfg, mode):
    params = cfg["sv_decisions"]["aggregation_window"]["params"]
    return params["coretweet_window_days"] if mode == "v4" else params["hseq_window_days"]


# --- Dữ liệu và đơn vị ---
def repost_source_counts(frame, stream_days):
    """Số đếm tính duy nhất của reposted_postid trên mọi dòng repost có reposted_postid khác rỗng (cột post_time, is_repost, reposted_postid, reposted_accountid); không trả ID."""
    rep = frame.loc[frame["is_repost"].eq(True)]
    pid = rep["reposted_postid"].astype("string").str.strip()
    rep, pid = rep.loc[pid.notna() & pid.ne("")], pid.loc[pid.notna() & pid.ne("")]
    acc = rep["reposted_accountid"].astype("string").str.strip()
    missing = acc.isna() | acc.eq("")
    nunique = acc.loc[~missing].groupby(pid.loc[~missing]).nunique()
    bad = set(nunique.index[nunique > 1])
    day = pd.to_datetime(rep["post_time"], utc=True, format="mixed").dt.floor("min").dt.floor("D")
    inside = set(pid.loc[day.isin(stream_days)]) & bad
    return dict(n_repost_rows=len(rep), n_posts=int(pid.nunique()), n_missing_accountid_rows=int(missing.sum()), n_multi_source=len(bad), in_D_prime=len(inside), only_outside_D_prime=len(bad - inside), n_rows_multi_source=int(pid.isin(bad).sum()))


def apply_source_rule(campaign, counts, params):
    """sv_decisions.coretweet_grouping (b2-v3): số đếm phải bằng expected_violations (kể cả khi on_fail = 'ghi nhận'); on_fail = 'dừng' thì mọi vi phạm đều dừng."""
    expected = params["expected_violations"]
    want = dict(zip(expected["columns"], expected[campaign]))
    found = dict(in_D_prime=counts["in_D_prime"], only_outside_D_prime=counts["only_outside_D_prime"])
    if found != want or counts["n_missing_accountid_rows"] != expected["missing_accountid_rows"]:
        raise SystemExit(f"{campaign}: số bài reposted_postid không duy nhất {found}, dòng thiếu reposted_accountid {counts['n_missing_accountid_rows']} khác expected_violations {want}, {expected['missing_accountid_rows']}. DỪNG.")
    if counts["n_multi_source"] and params["on_fail"] != "ghi nhận":
        raise SystemExit(f"{campaign}: reposted_postid không xác định duy nhất bài gốc: {found['in_D_prime']} bài vi phạm trong D′, {found['only_outside_D_prime']} ngoài D′. DỪNG.")
    if counts["n_multi_source"]:
        print(f"{campaign}: ghi nhận {counts['n_multi_source']} bài reposted_postid không duy nhất ({found['in_D_prime']} trong D′, {found['only_outside_D_prime']} chỉ ngoài D′), đúng expected_violations.", flush=True)
    return dict(counts, rule=params["on_fail"], matches_expected=True)


def check_repost_source(campaign, data_paths, stream_days, params):
    """Đọc parquet của chiến dịch (chỉ 4 cột), đếm và áp apply_source_rule; chỉ số đếm, không in ID."""
    files = campaign_files(seckin_dir(data_paths), campaign)
    frame = pd.concat([pd.read_parquet(path, columns=["post_time", "is_repost", "reposted_postid", "reposted_accountid"]) for path in files], ignore_index=True)
    counts = repost_source_counts(frame, stream_days)
    del frame
    return apply_source_rule(campaign, counts, params)


def load_data(campaign, setup, check_source=True):
    cfg, t7 = setup["cfg"], setup["t7"]
    stream, daily, episodes, checkpoints, rules = load_campaign(campaign, setup["data_paths"], t7)
    capped = vc_stream(stream, daily, episodes, int(setup["k_c"][campaign]), rules, t7["control_min"])
    q = [cfg["data_at_tau"]["v4"]["q_main"]]
    goc = io_marks(checkpoints, q)
    marks = {"GOC": goc, "VC": vc_marks(capped, episodes, rules, q, goc)}
    source = check_repost_source(campaign, setup["data_paths"], set(stream["day"].unique()), cfg["sv_decisions"]["coretweet_grouping"]["params"]) if check_source else None
    return dict(streams={"GOC": stream, "VC": capped}, marks=marks, episodes=episodes, source_check=source)


def load_valid_days():
    table = pd.read_csv(ROOT / PATHS["w1_output_dir"] / "w1_valid_days.csv")
    return table.loc[table["valid"].astype(str).eq("True")]


def unit_plan(campaign, data, valid, cfg, modes, protocols):
    """Đơn vị theo run_order: W1 rồi v4, GOC rồi VC; v4 = mốc q = 0,25 eligible, W1 = ngày hợp lệ."""
    units = []
    for mode in [m for m in MODES if m in modes]:
        for protocol in [p for p in PROTOCOLS if p in protocols]:
            base = dict(campaign=campaign, protocol=protocol, mode=mode, role=role_of(cfg, campaign))
            if mode == "v4":
                marks = data["marks"][protocol]
                marks = marks.loc[marks["eligible"].astype(bool)].sort_values("episode")
                units += [dict(base, episode=int(m["episode"]), day="", q=float(m["q"]), tau=format_tau(m["tau"]), tau_ts=m["tau"], n_io=int(m["n_io"]), n_ctrl=int(m["n_ctrl"])) for m in marks.to_dict("records")]
            else:
                days = valid.loc[valid["campaign"].eq(campaign) & valid["protocol"].eq(protocol)].sort_values(["episode", "day"])
                units += [dict(base, episode=int(d["episode"]), day=str(d["day"]), q=np.nan, tau=str(d["tau_end"]), tau_ts=None, n_io=int(d["n_io"]), n_ctrl=int(d["n_ctrl"])) for d in days.to_dict("records")]
    return units


def cut_unit(stream, unit, cfg):
    """(history, current, t0, cửa sổ ngày) của một đơn vị; assert U2 và cắt W1."""
    if unit["mode"] == "v4":
        history, current = observed_at(stream, Mark(unit["episode"], unit["tau_ts"]))
        assert_not_future(history["t_min"], unit["tau_ts"], f"B2 v4 {unit['campaign']}")
        return history, current, stream["t_min"].min(), window_days(cfg, "v4")
    day = pd.Timestamp(unit["day"], tz="UTC")
    stream_d = day_window(stream, day)
    tau = tau_end(stream_d)
    if format_tau(tau) != unit["tau"]:
        raise AssertionError(f"τend của {unit['campaign']} {unit['protocol']} {unit['day']} khác w1_valid_days.csv. DỪNG.")
    history, current = observe(stream_d, tau, unit["episode"])
    assert_w1_cut(history, current, day, tau)
    return history, current, day, window_days(cfg, "W1")


def unit_networks(history, t0, days, specs):
    """Mạng của mọi cấu hình trên một D(τ) (không nhãn)."""
    graphs = coretweet_graphs(history, t0, days)
    table = hashtag_table(history)
    nets, counts, hinfo = {}, {}, {}
    for name, spec in specs.items():
        if spec["family"] == "coretweet":
            nets[name], counts[name] = coretweet_network(graphs, spec["params"]["alpha"], spec["params"]["k_overlap"], spec["variant"])
        else:
            nets[name], hinfo[name] = hashtag_network(history, spec["params"]["L"], table)
    union = {(u, v) if u < v else (v, u) for _, graph in graphs for u, v in graph.edges()}
    return dict(graphs=graphs, nets=nets, counts=counts, hinfo=hinfo, raw_weight=raw_weight(graphs), n_edges_raw=sum(g.number_of_edges() for _, g in graphs), n_edges_raw_union=len(union), table=table)


def unit_key(unit):
    return {key: unit[key] for key in KEY}


def flag_rows(unit, built, specs, nodes, eval_nodes):
    rows = []
    for name, spec in specs.items():
        net = built["nets"][name]
        flagged = flagged_nodes(net)
        row = dict(unit_key(unit), config=name, family=spec["family"], variant=spec["variant"], n_nodes=len(nodes), n_eval=len(eval_nodes), n_windows=np.nan, cort_weight_raw=np.nan, n_edges_raw=np.nan, n_edges_raw_union=np.nan, n_edges_after_filter=net.number_of_edges(), n_flagged=len(flagged), n_flagged_eval=len(flagged & eval_nodes), hseq_n_active=np.nan, hseq_n_seq_days=np.nan, hseq_n_pairs=np.nan)
        if spec["family"] == "coretweet":
            row.update(n_windows=len(built["graphs"]), cort_weight_raw=built["raw_weight"], n_edges_raw=built["n_edges_raw"], n_edges_raw_union=built["n_edges_raw_union"])
        else:
            info = built["hinfo"][name]
            row.update(hseq_n_active=info["n_active"], hseq_n_seq_days=info["n_seq_days"], hseq_n_pairs=info["n_pairs"])
        rows.append(row)
    return rows


def filter_rows(unit, built, specs, original, t0, days, episodes):
    """Một dòng mỗi cửa sổ (≥ 1 cạnh trước lọc) × 4 cấu hình co-retweet của lưới; cột *_repo chỉ ở cấu hình gốc."""
    repo = {item["window"]: item for item in built["counts"][REPO]}
    if unit["mode"] == "v4":
        ep = episodes.loc[unit["episode"]]
        start, end = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"]) + pd.Timedelta(days=1)
    rows = []
    for name, spec in specs.items():
        if spec["family"] != "coretweet" or spec["variant"] != "serrano":
            continue
        for item in built["counts"][name]:
            if unit["mode"] == "v4":
                ws = pd.Timestamp(t0) + pd.Timedelta(days=days) * item["window"]
                overlaps = bool(ws < end and ws + pd.Timedelta(days=days) > start)
            else:
                overlaps = True
            row = dict(campaign=unit["campaign"], protocol=unit["protocol"], mode=unit["mode"], episode=unit["episode"], day=unit["day"], q=unit["q"], window_index=item["window"], window_overlaps_episode=overlaps, config=name, n_edges_raw=item["n_edges_raw"], n_edges_disparity_fixed=item["n_edges_disparity"], n_edges_disparity_repo=np.nan, n_edges_overlap_fixed=item["n_edges_overlap"], n_edges_overlap_repo=np.nan, n_nodes_flagged_fixed=item["n_nodes_flagged"], n_nodes_flagged_repo=np.nan)
            if name == original:
                other = repo[item["window"]]
                row.update(n_edges_disparity_repo=other["n_edges_disparity"], n_edges_overlap_repo=other["n_edges_overlap"], n_nodes_flagged_repo=other["n_nodes_flagged"])
            rows.append(row)
    return rows


def na_cells(flags, specs, k_c):
    """NH27: một dòng mỗi ô (cấu hình × chiến dịch × giao thức × chế độ); by_design ưu tiên khi thỏa cả hai điều kiện; bản repo và nofilter chỉ xét điều kiện (ii)."""
    rows = []
    order = {name: i for i, name in enumerate(specs)}
    for (config, campaign, protocol, mode), part in flags.groupby(["config", "campaign", "protocol", "mode"], sort=False):
        spec = specs[config]
        by_design = spec["variant"] == "serrano" and na_by_design(spec["family"], spec["params"], protocol, int(k_c[campaign]))
        none = bool(part["n_flagged"].astype(int).eq(0).all())
        reason = "by_design" if by_design else "no_flag_any_unit" if none else ""
        rows.append(dict(config=config, campaign=campaign, protocol=protocol, mode=mode, applicable=not reason, na_reason=reason, _order=order[config]))
    return pd.DataFrame(rows).sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)[NA_COLUMNS]


def gate_counts_1c(history, t0, table=None):
    """Hai số đếm theo định nghĩa của bảng 1c, chỉ cho cổng kiểm v4 (SV_DECISIONS_POST_TAG 20): co-retweet neo lúc 00:00 UTC của ngày chứa t0; chuỗi hashtag lọc theo tài khoản–ngày, đếm cặp × ngày."""
    anchor = pd.Timestamp(t0).floor("D")
    table = hashtag_table(history) if table is None else table
    n_tags = table["tags"].map(len)
    out = dict(cort_1c=raw_weight(coretweet_graphs(history, anchor, 7)))
    for L in (3, 5):
        days = table.loc[table["n_posts"].ge(L) & n_tags.ge(L)]
        sizes = days.groupby(["day", "tags"]).size()
        out[f"hp{L}_1c"] = int((sizes * (sizes - 1) // 2).sum())
    return out


def window_stats(graphs):
    """Số đếm theo cửa sổ của đồ thị thô: [(trọng số các cạnh, số cạnh dyad)]; dyad = cả hai đầu bậc 1 trong cửa sổ. Không trả khóa tài khoản."""
    return [(np.array([w for _, _, w in graph.edges(data="weight")], dtype=float), sum(1 for u, v in graph.edges() if graph.degree(u) == 1 and graph.degree(v) == 1)) for _, graph in graphs]


def weight_row(campaign, protocol, mode, n_units, windows):
    """Một dòng của b2_raw_weight_dist.csv (SV_DECISIONS_POST_TAG 25); windows: window_stats của mọi đơn vị trong ô."""
    row = dict.fromkeys(WEIGHT_COLUMNS, np.nan)
    weights = np.concatenate([w for w, _ in windows]) if windows else np.zeros(0)
    row.update(campaign=campaign, protocol=protocol, mode=mode, n_units=n_units, n_windows_with_edges=len(windows), n_edges_raw=int(weights.size))
    if weights.size:
        p50, p90, p99 = np.quantile(weights, [0.5, 0.9, 0.99], method="inverted_cdf")
        row.update(share_weight_eq_1=float((weights == 1).mean()), weight_p50=p50, weight_p90=p90, weight_p99=p99, weight_max=weights.max(), share_windows_all_equal_weight=float(np.mean([w.min() == w.max() for w, _ in windows])), share_edges_dyad=sum(d for _, d in windows) / weights.size)
    return row


def weight_gates(dist, flags, original, expected_rows=None):
    """Cổng của b2_raw_weight_dist.csv: n_edges_raw của ô = tổng n_edges_raw của ô trong b2_flag_summary.csv (dòng của cấu hình gốc); đủ số dòng khi chạy đủ phạm vi."""
    total = flags.loc[flags["config"].eq(original)].groupby(["campaign", "protocol", "mode"])["n_edges_raw"].sum()
    log = []
    for r in dist.to_dict("records"):
        found, expected = int(r["n_edges_raw"]), int(total.loc[(r["campaign"], r["protocol"], r["mode"])])
        log.append(dict(check="raw_weight_dist_edges", campaign=r["campaign"], protocol=r["protocol"], mode=r["mode"], found=found, expected=expected, passed=found == expected))
    if expected_rows is not None:
        log.append(dict(check="raw_weight_dist_rows", found=len(dist), expected=expected_rows, passed=len(dist) == expected_rows))
    return log


def count_filtered_windows(counts):
    """Số cửa sổ mà bộ lọc bỏ cạnh (cổng (a) của nofilter: phải bằng 0)."""
    return sum(1 for item in counts if not item["n_edges_overlap"] == item["n_edges_disparity"] == item["n_edges_raw"])


def nofilter_gates(flags, specs, nofilter, bad_windows):
    """Cổng của nofilter (sensitivity.nofilter.gate; SV_DECISIONS_POST_TAG 23), theo ô, found = số cửa sổ hoặc đơn vị lệch. bad_windows: {(campaign, protocol, mode): số cửa sổ lệch}."""
    key, log = ["campaign", "protocol", "mode", "episode", "day"], []
    frame = flags.assign(day=flags["day"].fillna(""))
    mine = frame.loc[frame["config"].eq(nofilter)]
    others = frame.loc[frame["config"].isin([name for name, spec in specs.items() if spec["family"] == "coretweet" and name != nofilter])]
    for (campaign, protocol, mode), part in mine.groupby(["campaign", "protocol", "mode"], sort=False):
        def add(check, found):
            log.append(dict(check=check, campaign=campaign, protocol=protocol, mode=mode, found=int(found), expected=0, passed=int(found) == 0))
        add("nofilter_windows", bad_windows[(campaign, protocol, mode)])
        add("nofilter_units_union", part["n_edges_after_filter"].ne(part["n_edges_raw_union"]).sum())
        if mode == "W1":
            add("nofilter_units_raw", part["n_edges_after_filter"].ne(part["n_edges_raw"]).sum())
        merged = others.merge(part[[*key, "n_flagged", "n_edges_after_filter"]], on=key, suffixes=("", "_nofilter"))
        for column in ("n_flagged", "n_edges_after_filter"):
            add(f"nofilter_monotone_{column}", merged[f"{column}_nofilter"].lt(merged[column]).sum())
    return log


def prior_text(name):
    """Văn bản của một tệp kết quả giai đoạn A ở commit STAGE_A_PRIOR (git show, không ghi ra đĩa)."""
    path = f"{PATHS[read_json(ROOT / PATHS['b2_config'])['outputs']['dir_key']]}/{name}"
    found = subprocess.run(["git", "show", f"{STAGE_A_PRIOR}:{path}"], cwd=ROOT, capture_output=True, check=False)
    if found.returncode:
        raise SystemExit(f"Không đọc được {path} ở {STAGE_A_PRIOR}. DỪNG.")
    return found.stdout.decode("utf-8")


def prior_gate(name, frame, text):
    """So từng chuỗi bảng mới (các cột của tệp cũ, cùng to_csv như write_csv) với văn bản cũ; chỉ chuẩn hóa CRLF/LF. found = số dòng lệch."""
    old = text.replace("\r\n", "\n").split("\n")
    new = frame.reindex(columns=old[0].split(",")).to_csv(index=False).replace("\r\n", "\n").split("\n")
    bad = [i for i, (a, b) in enumerate(zip(old, new), 1) if a != b]
    return dict(check=f"same_as_{STAGE_A_PRIOR}", file=name, n_lines=len(new), n_lines_prior=len(old), first_bad_line=bad[0] if bad else None, found=len(bad) + abs(len(old) - len(new)), expected=0, passed=old == new)


def prior_gates(tables, names, nofilter, read=prior_text):
    """Cổng trùng giai đoạn A trước (SV_DECISIONS_POST_TAG 24); tables: {flag_summary, filter_counts, na_cells}, bỏ dòng của nofilter."""
    return [prior_gate(names[key], frame.loc[frame["config"].ne(nofilter)], read(names[key])) for key, frame in tables.items()]


def stage_a_gates(flags, na, cfg, specs, gate_1c=None, expected_rows=None, extra=()):
    """Cổng kiểm giai đoạn A trên các ô đã chạy: chạy hết mọi cổng, rồi raise với đủ danh sách lệch. gate_1c: dòng (campaign, protocol, episode, cort_1c, hp3_1c, hp5_1c) của các mốc v4. extra: kết quả các cổng đã chạy (nofilter, phân phối trọng số, trùng giai đoạn A trước)."""
    pre = pd.DataFrame(cfg["pre_registration_counts"]["rows"], columns=cfg["pre_registration_counts"]["columns"]).set_index(["campaign", "protocol"])
    hseq = {spec["params"]["L"]: name for name, spec in specs.items() if spec["family"] == "hashtag_seq"}
    gate_1c = pd.DataFrame(gate_1c or [], columns=["campaign", "protocol", "episode", "cort_1c", "hp3_1c", "hp5_1c"])
    log = []
    cort = flags.loc[flags["config"].eq(original_coretweet(cfg))].groupby(["campaign", "protocol", "mode"])
    for (campaign, protocol, mode), part in cort:
        row = pre.loc[(campaign, protocol)]
        n_units, expected_units = part["episode"].size, int(row["v4_n_marks"] if mode == "v4" else row["w1_n_valid_days"])
        log.append(dict(check="n_units", campaign=campaign, protocol=protocol, mode=mode, found=n_units, expected=expected_units, passed=n_units == expected_units))
        if mode == "W1":
            found, expected = int(part["cort_weight_raw"].max()), int(row["w1_cort_max"])
            log.append(dict(check="cort_max", campaign=campaign, protocol=protocol, mode=mode, found=found, expected=expected, passed=found == expected))
            for L in (3, 5):
                pairs = int(flags.loc[flags["config"].eq(hseq[L]) & flags["campaign"].eq(campaign) & flags["protocol"].eq(protocol) & flags["mode"].eq(mode), "hseq_n_pairs"].max())
                log.append(dict(check=f"hseq_L{L}_pairs_max", campaign=campaign, protocol=protocol, mode=mode, found=pairs, expected=int(row[f"w1_hp{L}_max"]), passed=pairs == int(row[f"w1_hp{L}_max"])))
            continue
        g = gate_1c.loc[gate_1c["campaign"].eq(campaign) & gate_1c["protocol"].eq(protocol)]
        if len(g) != n_units:
            log.append(dict(check="gate_1c_units", campaign=campaign, protocol=protocol, mode=mode, found=len(g), expected=n_units, passed=False))
            continue
        top = g.sort_values(["cort_1c", "episode"], ascending=[False, True]).iloc[0]
        found, expected = (int(top["cort_1c"]), int(top["episode"])), (int(row["v4_cort_max"]), int(row["v4_cort_max_episode"]))
        log.append(dict(check="cort_max_1c_and_episode", campaign=campaign, protocol=protocol, mode=mode, found=list(found), expected=list(expected), config_definition_max=int(part["cort_weight_raw"].max()), passed=found == expected))
        for L in (3, 5):
            found_l, expected_l = int(g[f"hp{L}_1c"].max()), int(row[f"v4_hp{L}_max"])
            pairs = int(flags.loc[flags["config"].eq(hseq[L]) & flags["campaign"].eq(campaign) & flags["protocol"].eq(protocol) & flags["mode"].eq(mode), "hseq_n_pairs"].max())
            log.append(dict(check=f"hseq_L{L}_pair_days_1c_max", campaign=campaign, protocol=protocol, mode=mode, found=found_l, expected=expected_l, config_definition_max=pairs, passed=found_l == expected_l))
    scope = set(map(tuple, na[["campaign", "protocol", "mode"]].drop_duplicates().to_numpy()))
    exp = cfg["sv_decisions"]["empty_flag_rule"]["by_design_expected"]
    expected = {(c, p, m, hseq[L]) for c, p, m, L in exp["cells"] if (c, p, m) in scope}
    got = {(r["campaign"], r["protocol"], r["mode"], r["config"]) for r in na.to_dict("records") if r["na_reason"] == "by_design"}
    log.append(dict(check="by_design_cells", found=len(got), expected=len(expected), passed=got == expected))
    flagged_by_design = flags.merge(na.loc[na["na_reason"].eq("by_design")], on=["config", "campaign", "protocol", "mode"])
    log.append(dict(check="by_design_no_flag", found=int(flagged_by_design["n_flagged"].astype(int).sum()), expected=0, passed=int(flagged_by_design["n_flagged"].astype(int).sum()) == 0))
    bound = cfg["sv_decisions"]["empty_flag_rule"]["w1_hseq_na_lower_bound_1c"]
    cells = {(c, "GOC", "W1", hseq[L]) for c, goc, _, _ in bound["rows"] for L in goc} | {(c, "VC", "W1", hseq[L]) for c, _, vc, _ in bound["rows"] for L in vc}
    cells = {cell for cell in cells if cell[:3] in scope}
    na_set = {(r["campaign"], r["protocol"], r["mode"], r["config"]) for r in na.to_dict("records") if not r["applicable"]}
    log.append(dict(check="w1_hseq_na_lower_bound", found=len(cells & na_set), expected=len(cells), passed=cells <= na_set))
    if expected_rows is not None:
        found_rows = (len(flags) // len(specs), len(flags), len(na))
        log.append(dict(check="row_counts", found=list(found_rows), expected=list(expected_rows), passed=found_rows == tuple(expected_rows)))
    log += list(extra)
    bad = [item for item in log if not item["passed"]]
    if bad:
        raise AssertionError("Cổng kiểm giai đoạn A lệch (" + str(len(bad)) + "/" + str(len(log)) + "):\n" + "\n".join(map(str, bad)) + "\nDỪNG, không ghi tệp kết quả.")
    return log


# --- Giai đoạn B: một đơn vị ---
def leiden_one(net, nodes, seed):
    """leiden_multiplex một lớp với layer_weights = [số cạnh]; assert trùng phân hoạch với [1.0] (sv_decisions.leiden_single_layer)."""
    partition = leiden_multiplex([net], nodes, seed, [float(max(net.number_of_edges(), 1))])
    unit = leiden_multiplex([net], nodes, seed, [1.0])
    if sorted(map(sorted, partition)) != sorted(map(sorted, unit)):
        raise AssertionError("Leiden một lớp: edge_count khác [1.0]. DỪNG.")
    return partition


def check_unflagged_singletons(partition, flagged):
    for cluster in partition:
        if len(cluster) > 1 and not cluster <= flagged:
            raise AssertionError("Tài khoản không gắn cờ nằm trong cụm > 1 phần tử. DỪNG.")


class NullCache:
    """Null hoán vị G lưu tạm trong một đơn vị, khóa = các cụm cắt theo tập đánh giá."""

    def __init__(self, population, truth, n_perm, seed, enabled=True):
        self.population, self.truth, self.n_perm, self.seed, self.enabled = population, truth, n_perm, seed, enabled
        self.store, self.hits = {}, 0

    def get(self, partition):
        key = frozenset(frozenset(c & self.population) for c in partition if c & self.population)
        if self.enabled and key in self.store:
            self.hits += 1
            return self.store[key]
        null = g_permutation_null(partition, self.population, self.truth, self.n_perm, self.seed)
        if self.enabled:
            self.store[key] = null
        return null


def score_unit(unit, history, current, nets, applicability, specs, seeds, nf, cache=True):
    """Dòng per-unit (cấu hình × runs_of) và {(method, seed): (G, null)} cho null cấp đợt. applicability: {config: (applicable, na_reason)}."""
    nodes = sorted(history["accountid"].astype(str).unique())
    accounts = current["accountid"].astype(str)
    population, truth = set(accounts), set(accounts.loc[~current["is_control"].astype(bool)])
    n_io, n_ctrl = len(truth), len(population) - len(truth)
    if (n_io, n_ctrl) != (unit["n_io"], unit["n_ctrl"]):
        raise AssertionError(f"n_io/n_ctrl của {unit['campaign']} {unit['protocol']} {unit['mode']} đợt {unit['episode']} khác nguồn. DỪNG.")
    floor = float(f1_floor(n_io, n_ctrl))
    nulls = NullCache(population, truth, nf["n_perm"], nf["seed"], cache)
    rows, vectors = [], {}
    for name, spec in specs.items():
        net = nets[name]
        flagged = flagged_nodes(net)
        ok, reason = applicability[name]
        for clustering, seed in runs_of(spec, seeds):
            method = name if clustering == "leiden" else f"{name}_cc"
            row = dict.fromkeys(UNIT_COLUMNS, np.nan)
            row.update(unit_key(unit), config=name, method=method, family=spec["family"], variant=spec["variant"], clustering=clustering, leiden_seed=seed if seed is not None else np.nan, applicable=ok, na_reason=reason, n_io=n_io, n_ctrl=n_ctrl, n_eval=len(population), n_nodes=len(nodes), n_flagged=len(flagged), n_edges_after_filter=net.number_of_edges(), flagged_share_eval=len(flagged & population) / len(population))
            if not ok:
                rows.append(row)
                continue
            clock = perf_counter()
            partition = leiden_one(net, nodes, seed) if clustering == "leiden" else components_partition(net, nodes)
            check_unflagged_singletons(partition, flagged)
            metrics = partition_metrics(partition, population, truth)
            g = float(normalized_gain(metrics["f1_star"], floor))
            g_obs, f1, _ = g_observed(partition, population, truth)
            if abs(f1 - metrics["f1_star"]) > 1e-12 or abs(g_obs - g) > 1e-12:
                raise AssertionError("G của null khác f1_star. DỪNG.")
            null = nulls.get(partition)
            summary = null_summary(g_obs, null, nf["quantile"])
            raw = g_obs - summary["g_null_mean"]
            row.update({key: metrics[key] for key in ("f1_star", "precision_star", "recall_star", "nmi", "n_clusters_ge2")}, floor=floor, g=g, g_null_mean=summary["g_null_mean"], g_null_p95=summary["g_null_p95"], above_p95=above_p95(g_obs, summary["g_null_p95"]), g_excess=snap(raw), g_excess_raw=raw, runtime_s=perf_counter() - clock)
            rows.append(row)
            vectors[(name, method, clustering, seed)] = (g_obs, null)
    return rows, vectors


def null_rows_unit(unit_rows, n_perm, perm_seed):
    out = []
    for row in unit_rows:
        if row["applicable"]:
            out.append(dict({key: row[key] for key in KEY}, level="unit", config=row["config"], method=row["method"], clustering=row["clustering"], leiden_seed=row["leiden_seed"], n_io=row["n_io"], n_eval=row["n_eval"], g_observed=row["g"], g_null_mean=row["g_null_mean"], g_null_p95=row["g_null_p95"], above_p95=row["above_p95"], g_excess=row["g_excess"], g_excess_raw=row["g_excess_raw"], n_perm=n_perm, perm_seed=perm_seed, n_days=1))
    return out


def episode_null_row(base, gains, nulls, quantile):
    """Null cấp đợt: episode_null trên các null theo ngày, G đợt = trung bình G; cờ và G vượt null có dung sai (SV_DECISIONS_POST_TAG 1)."""
    g_ep = float(np.mean(gains))
    null = episode_null(nulls)
    summary = null_summary(g_ep, null, quantile)
    raw = g_ep - summary["g_null_mean"]
    return dict(base, g_observed=g_ep, g_null_mean=summary["g_null_mean"], g_null_p95=summary["g_null_p95"], above_p95=above_p95(g_ep, summary["g_null_p95"]), g_excess=snap(raw), g_excess_raw=raw, n_days=len(gains))


def episode_null_rows(unit, collected, nf):
    rows = []
    for (name, method, clustering, seed), items in collected.items():
        base = dict(level="episode", campaign=unit["campaign"], protocol=unit["protocol"], mode=unit["mode"], role=unit["role"], episode=unit["episode"], day="", q=unit["q"] if unit["mode"] == "v4" else np.nan, tau=unit["tau"] if unit["mode"] == "v4" else "", config=name, method=method, clustering=clustering, leiden_seed=seed if seed is not None else np.nan, n_io=np.nan, n_eval=np.nan, n_perm=nf["n_perm"], perm_seed=nf["seed"])
        rows.append(episode_null_row(base, [g for g, _ in items], [null for _, null in items], nf["quantile"]))
    return rows


# --- Tệp, run.json, điều kiện chạy ---
def output_files(out_dir, cfg):
    names = cfg["outputs"]["files"]
    return {key: Path(out_dir) / names[key] for key in ("per_unit", "null_g", "flag_summary", "filter_counts", "na_cells", "raw_weight_dist", "runtime_estimate", "run")}


def append_rows(path, rows, columns):
    """Nối dòng đúng schema rồi flush, như run_t13.append_rows; khác một điểm: tau trống được ghi trống (dòng null cấp đợt dưới W1 gộp nhiều ngày nên không có mốc, format_tau không nhận chuỗi rỗng)."""
    path = Path(path)
    new_file = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if new_file:
            writer.writeheader()
        for row in rows:
            if set(row) != set(columns):
                raise ValueError(f"Dòng sai schema: thừa {set(row) - set(columns)}, thiếu {set(columns) - set(row)}.")
            writer.writerow({column: "" if column == "tau" and row[column] == "" else _text(column, row[column]) for column in columns})
        handle.flush()


def write_csv(frame, path, columns):
    frame = frame.reindex(columns=columns)
    assert_no_account_ids(frame, Path(path).name)
    temp = Path(path).with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    temp.replace(path)


def git_lines(*args):
    found = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return found.returncode, [line for line in found.stdout.splitlines() if line.strip()]


def official_state(tag=CODE_TAG):
    """code_dirty (src, scripts, configs, tests), tag tồn tại, tệp src/scripts/configs khác tag, tests_match_tag."""
    exists = git_lines("rev-parse", "-q", "--verify", f"refs/tags/{tag}")[0] == 0
    changed = git_lines("diff", "--name-only", tag, "--", "src", "scripts", "configs")[1] if exists else []
    tests = git_lines("diff", "--name-only", tag, "--", "tests")[1] if exists else []
    git = git_info()
    return dict(tag=tag, tag_exists=exists, code_dirty=git["code_dirty"], changed_code=changed, tests_match_tag=exists and not tests, git_head=git["git_head"])


def check_official(state):
    """Điều kiện chạy vào reports/B2 (SV_DECISIONS_POST_TAG 19); không tự nới."""
    if not state["tag_exists"]:
        raise SystemExit(f"TỪ CHỐI: chưa có tag {state['tag']}.")
    if state["changed_code"]:
        raise SystemExit(f"TỪ CHỐI: src/scripts/configs khác tag {state['tag']}: {state['changed_code']}. DỪNG, báo SV.")
    if state["code_dirty"]:
        raise SystemExit("TỪ CHỐI: code_dirty = True (src, scripts, configs, tests).")
    return True


def guard(args):
    if args.output_dir:
        out = Path(args.output_dir).resolve()
        if out == ROOT or ROOT / "reports" in [out, *out.parents]:
            raise SystemExit("--output-dir phải nằm ngoài reports/ của repo.")
        return out, None
    state = official_state()
    check_official(state)
    return ROOT / PATHS[read_json(ROOT / PATHS["b2_config"])["outputs"]["dir_key"]], state


def source_files(setup):
    files = [ROOT / PATHS["b2_config"], ROOT / PATHS["w1_config"], ROOT / PATHS["t7_config"], ROOT / setup["cfg"]["data_source"]["paths"], ROOT / setup["cfg"]["data_source"]["k_c"]["file"], ROOT / PATHS["w1_output_dir"] / "w1_valid_days.csv", ROOT / PATHS["w1_output_dir"] / "w1_real_per_day.csv", ROOT / setup["cfg"]["sensitivity"]["triv_loco_v4_pool4"]["data"]]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in files}


def run_payload(setup, files, state, extra):
    cfg = setup["cfg"]
    return dict(task="B2-run", review=cfg["review"], config=PATHS["b2_config"], config_tag=CONFIG_TAG, config_matches_tag=config_matches_tag(PATHS["b2_config"], CONFIG_TAG), code_tag=CODE_TAG, code_matches_tag=None if state is None else bool(state["tag_exists"] and not state["changed_code"]), tests_match_tag=None if state is None else state["tests_match_tag"], official=state is not None, time_aware_collaboration_version=version("time-aware-collaboration"), k_c_used={c: int(setup["k_c"][c]) for c in campaigns_of(cfg)}, leiden_seeds=setup["seeds"], sv_decisions_post_tag=SV_DECISIONS_POST_TAG, deviations=DEVIATIONS, outputs={key: path.name for key, path in files.items()}, peak_rss_mb=peak_memory_mb(), **extra)


def archive_part(path, part):
    """Phần `part` của run.json do tag mã khác ghi được đổi tên thành '<part>_<tag cũ>' (chỉ giữ làm lịch sử), để lần chạy của CODE_TAG là bản ghi riêng, không cộng dồn thời gian. Cùng tag thì giữ nguyên (stage-b chạy tiếp)."""
    path = Path(path)
    data = read_json(path) if path.is_file() else {}
    parts = data.get("parts", {})
    old = parts.get(part, {}).get("code_tag")
    if part not in parts or old == CODE_TAG:
        return None
    name = f"{part}_{old}"
    if name in parts:
        raise SystemExit(f"run.json đã có phần {name}. DỪNG.")
    data["parts"] = {name if key == part else key: value for key, value in parts.items()}
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    return name


def write_part(path, part, payload, args, runtimes, started):
    """write_run_json sau khi tách bản ghi của tag mã cũ (archive_part)."""
    archive_part(path, part)
    write_run_json(path, part, payload, args, runtimes, started, experiment="B2")


def scope_of(args, cfg):
    campaigns = args.campaigns or campaigns_of(cfg)
    unknown = set(campaigns) - set(campaigns_of(cfg))
    if unknown:
        raise SystemExit(f"Chiến dịch không có trong configs/b2.json: {sorted(unknown)}.")
    return [c for c in campaigns_of(cfg) if c in campaigns], [m for m in MODES if m in (args.modes or MODES)], [p for p in PROTOCOLS if p in (args.protocols or PROTOCOLS)]


def full_scope(args):
    return not (args.campaigns or args.modes or args.protocols)


# --- Lệnh con ---
def cmd_stage_a(args, setup, out_dir, state, files, started):
    cfg, specs = setup["cfg"], config_specs(setup["cfg"])
    original, nofilter, expected = original_coretweet(cfg), nofilter_id(cfg), expected_counts(cfg, specs, setup["seeds"])
    campaigns, modes, protocols = scope_of(args, cfg)
    before = source_files(setup)
    valid = load_valid_days()
    flags, filters, gate_1c, checks, clock = [], [], [], {}, perf_counter()
    bad_windows, windows, n_cell_units = {}, {}, {}
    for campaign in campaigns:
        data = load_data(campaign, setup)
        checks[campaign] = data["source_check"]
        for unit in unit_plan(campaign, data, valid, cfg, modes, protocols):
            history, current, t0, days = cut_unit(data["streams"][unit["protocol"]], unit, cfg)
            built = unit_networks(history, t0, days, specs)
            nodes = set(history["accountid"].astype(str))
            flags += flag_rows(unit, built, specs, nodes, set(current["accountid"].astype(str)))
            filters += filter_rows(unit, built, specs, original, t0, days, data["episodes"])
            cell = (campaign, unit["protocol"], unit["mode"])
            bad_windows[cell] = bad_windows.get(cell, 0) + count_filtered_windows(built["counts"][nofilter])
            windows.setdefault(cell, []).extend(window_stats(built["graphs"]))
            n_cell_units[cell] = n_cell_units.get(cell, 0) + 1
            if unit["mode"] == "v4":
                gate_1c.append(dict(campaign=campaign, protocol=unit["protocol"], episode=unit["episode"], **gate_counts_1c(history, t0, built["table"])))
        print(f"[{campaign}] xong, {len(flags)} dòng cờ, {perf_counter() - clock:.0f}s", flush=True)
        del data
    flags = pd.DataFrame(flags, columns=FLAG_COLUMNS)
    na = na_cells(flags, specs, setup["k_c"])
    filters = pd.DataFrame(filters, columns=FILTER_COLUMNS)
    dist = pd.DataFrame([weight_row(*cell, n_cell_units[cell], windows[cell]) for cell in windows], columns=WEIGHT_COLUMNS)
    full = full_scope(args)
    extra = [*nofilter_gates(flags, specs, nofilter, bad_windows), *weight_gates(dist, flags, original, expected["raw_weight_dist"] if full else None)]
    if full:
        extra += prior_gates(dict(flag_summary=flags, filter_counts=filters, na_cells=na), cfg["outputs"]["files"], nofilter)
    gates = stage_a_gates(flags, na, cfg, specs, gate_1c, tuple(expected[key] for key in ("n_units", "flag_summary", "na_cells")) if full else None, extra)
    n_units = len(flags) // len(specs)
    write_csv(flags, files["flag_summary"], FLAG_COLUMNS)
    write_csv(filters, files["filter_counts"], FILTER_COLUMNS)
    write_csv(na, files["na_cells"], NA_COLUMNS)
    write_csv(dist, files["raw_weight_dist"], WEIGHT_COLUMNS)
    after = source_files(setup)
    if after != before:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy. DỪNG.")
    write_part(files["run"], "stage_a", run_payload(setup, files, state, dict(scope=dict(campaigns=campaigns, modes=modes, protocols=protocols), n_units=n_units, gates=gates, repost_source_check=checks, sources_sha256_before=before, sources_sha256_after=after)), args, {"stage_a": round(perf_counter() - clock, 1)}, started)
    print(f"Giai đoạn A: {n_units} đơn vị, {len(flags)} dòng cờ, {len(na)} ô ({int((~na['applicable']).sum())} không áp dụng); {len(gates)} cổng kiểm đạt.", flush=True)


def read_stage_a(files):
    for key in ("flag_summary", "na_cells"):
        if not files[key].is_file():
            raise SystemExit(f"TỪ CHỐI: thiếu {files[key].name} của giai đoạn A.")
    flags = pd.read_csv(files["flag_summary"], dtype={"day": str}, keep_default_na=False, na_values=[""])
    na = pd.read_csv(files["na_cells"], keep_default_na=False, na_values=[""])
    na["applicable"] = na["applicable"].astype(str).eq("True")
    na["na_reason"] = na["na_reason"].fillna("")
    return flags, na


def reference_units(setup):
    """tau, n_io, n_ctrl theo đơn vị của nguồn B1/TRIV: v4 = d1_p5_presence.csv (io_pct, q = 0,25, eligible), W1 = w1_real_per_day.csv (TRIV_best, tau_end, eligible)."""
    p5 = pd.read_csv(ROOT / setup["cfg"]["sensitivity"]["triv_loco_v4_pool4"]["data"])
    p5 = p5.loc[p5["eligible"].astype(str).eq("True") & p5["checkpoint_type"].eq("io_pct") & np.isclose(p5["q"].astype(float), setup["cfg"]["data_at_tau"]["v4"]["q_main"])]
    v4 = {(r["campaign"], r["protocol"], int(r["episode"])): (format_tau(r["tau"]), int(r["n_io"]), int(r["n_ctrl"])) for r in p5.drop_duplicates(["campaign", "protocol", "episode"]).to_dict("records")}
    day = pd.read_csv(ROOT / PATHS["w1_output_dir"] / "w1_real_per_day.csv", dtype={"day": str}, low_memory=False)
    day = day.loc[day["method"].eq("TRIV_best") & day["mark"].eq("tau_end") & day["eligible"].astype(str).eq("True")]
    w1 = {(r["campaign"], r["protocol"], r["day"]): (str(r["tau"]), int(r["n_io"]), int(r["n_ctrl"])) for r in day.to_dict("records")}
    return v4, w1


def check_reference(unit, refs):
    v4, w1 = refs
    key = (unit["campaign"], unit["protocol"], unit["episode"]) if unit["mode"] == "v4" else (unit["campaign"], unit["protocol"], unit["day"])
    found = (v4 if unit["mode"] == "v4" else w1).get(key)
    if found != (unit["tau"], unit["n_io"], unit["n_ctrl"]):
        raise AssertionError(f"tau, n_io, n_ctrl của {unit['campaign']} {unit['protocol']} {unit['mode']} {key[2]} khác nguồn B1/TRIV. DỪNG.")


def read_rows(path, columns):
    if not Path(path).is_file() or Path(path).stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != list(columns):
        raise ValueError(f"{path} không đúng schema.")
    return frame


def done_episodes(files, plan, expected):
    """Đợt xong khi đủ dòng per-unit và dòng null (cấp đơn vị, cấp đợt); đợt dở dang bị xóa khỏi hai tệp. Trả (đã xong, số đợt xóa)."""
    per_unit, nulls = read_rows(files["per_unit"], UNIT_COLUMNS), read_rows(files["null_g"], NULL_COLUMNS)
    ep_key = ["campaign", "protocol", "mode", "episode"]
    unit_count = per_unit.groupby(ep_key).size().to_dict() if len(per_unit) else {}
    null_count = nulls.groupby([*ep_key, "level"]).size().to_dict() if len(nulls) else {}
    done = {key for key in plan if unit_count.get(key, 0) == expected[key][0] and null_count.get((*key, "unit"), 0) == expected[key][1] and null_count.get((*key, "episode"), 0) == expected[key][2]}
    started = set(unit_count) | {key[:4] for key in null_count}
    partial = {key for key in started if key in plan and key not in done}
    if partial:
        keep = lambda frame: frame.loc[[tuple(row) not in partial for row in frame[ep_key].itertuples(index=False)]]  # noqa: E731
        write_csv(keep(per_unit), files["per_unit"], UNIT_COLUMNS)
        write_csv(keep(nulls), files["null_g"], NULL_COLUMNS)
    return done, len(partial)


def expected_episode_rows(n_units, campaign, protocol, mode, cells, specs, seeds):
    """Số dòng của một đợt: (per-unit, null cấp đơn vị, null cấp đợt); ô không áp dụng có dòng per-unit nhưng không có null."""
    n_app = sum(len(runs_of(spec, seeds)) for name, spec in specs.items() if cells[(name, campaign, protocol, mode)][0])
    return n_units * sum(len(runs_of(spec, seeds)) for spec in specs.values()), n_units * n_app, n_app


def cmd_stage_b(args, setup, out_dir, state, files, started):
    flags, na = read_stage_a(files)
    cfg, specs, seeds, nf = setup["cfg"], config_specs(setup["cfg"]), setup["seeds"], setup["null"]
    n_expected = expected_counts(cfg, specs, seeds)["per_unit"]
    campaigns, modes, protocols = scope_of(args, cfg)
    before = source_files(setup)
    valid, refs = load_valid_days(), reference_units(setup)
    flag_index = flags.assign(episode=flags["episode"].astype(int), day=flags["day"].fillna("")).set_index(["campaign", "protocol", "mode", "episode", "day", "config"])
    cells = {(r["config"], r["campaign"], r["protocol"], r["mode"]): (bool(r["applicable"]), r["na_reason"]) for r in na.to_dict("records")}
    clock, runtimes, total_rerun = perf_counter(), {}, 0
    for campaign in campaigns:
        data = load_data(campaign, setup, check_source=False)
        units = unit_plan(campaign, data, valid, cfg, modes, protocols)
        plan = {}
        for unit in units:
            plan.setdefault((campaign, unit["protocol"], unit["mode"], str(unit["episode"])), []).append(unit)
        expected = {key: expected_episode_rows(len(items), campaign, key[1], key[2], cells, specs, seeds) for key, items in plan.items()}
        done, rerun = done_episodes(files, plan, expected)
        total_rerun += rerun
        for key, items in plan.items():
            if key in done:
                continue
            tick, rows, nulls, collected = perf_counter(), [], [], {}
            for unit in items:
                check_reference(unit, refs)
                history, current, t0, days = cut_unit(data["streams"][unit["protocol"]], unit, cfg)
                built = unit_networks(history, t0, days, specs)
                for name in specs:
                    stored = flag_index.loc[(campaign, unit["protocol"], unit["mode"], unit["episode"], unit["day"], name)]
                    if (int(stored["n_edges_after_filter"]), int(stored["n_flagged"])) != (built["nets"][name].number_of_edges(), len(flagged_nodes(built["nets"][name]))):
                        raise AssertionError(f"Mạng {name} của {key} khác b2_flag_summary.csv. DỪNG.")
                applicability = {name: cells[(name, campaign, unit["protocol"], unit["mode"])] for name in specs}
                unit_rows, vectors = score_unit(unit, history, current, built["nets"], applicability, specs, seeds, nf)
                rows += unit_rows
                nulls += null_rows_unit(unit_rows, nf["n_perm"], nf["seed"])
                for method_key, pair in vectors.items():
                    collected.setdefault(method_key, []).append(pair)
            nulls += episode_null_rows(items[0], collected, nf)
            append_rows(files["per_unit"], rows, UNIT_COLUMNS)
            append_rows(files["null_g"], nulls, NULL_COLUMNS)
            name = f"{campaign}|{key[1]}|{key[2]}"
            runtimes[name] = runtimes.get(name, 0.0) + perf_counter() - tick
            print(f"[{campaign} {key[1]} {key[2]}] đợt {key[3]}: {len(items)} đơn vị, {perf_counter() - tick:.1f}s, RSS đỉnh {peak_memory_mb()} MB", flush=True)
        del data
    per_unit = read_rows(files["per_unit"], UNIT_COLUMNS)
    if full_scope(args) and len(per_unit) != n_expected:
        raise AssertionError(f"b2_per_unit.csv có {len(per_unit)} dòng, cần {n_expected}. DỪNG.")
    after = source_files(setup)
    if after != before:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy. DỪNG.")
    write_part(files["run"], "stage_b", run_payload(setup, files, state, dict(scope=dict(campaigns=campaigns, modes=modes, protocols=protocols), rerun_episodes=total_rerun, n_rows_per_unit=len(per_unit), sources_sha256_before=before, sources_sha256_after=after)), args, {k: round(v, 1) for k, v in runtimes.items()}, started)


def cmd_estimate(args, setup, out_dir, state, files, started):
    """Đếm mọi đơn vị; đo thời gian (mạng, Leiden, _cc, null nhãn giả) trên đơn vị mẫu; khớp runtime_fit theo số dòng D(τ). Không tính chỉ số."""
    cfg, specs, seeds, nf = setup["cfg"], config_specs(setup["cfg"]), setup["seeds"], setup["null"]
    campaigns, modes, protocols = scope_of(args, cfg)
    valid, rows, points = load_valid_days(), [], []
    rng = np.random.default_rng(0)
    for campaign in campaigns:
        data = load_data(campaign, setup, check_source=False)
        units = unit_plan(campaign, data, valid, cfg, modes, protocols)
        frame = []
        for unit in units:
            history, current, t0, days = cut_unit(data["streams"][unit["protocol"]], unit, cfg)
            graphs = coretweet_graphs(history, t0, days)
            table = hashtag_table(history)
            frame.append(dict(unit=unit, x=len(history), n_accounts=int(history["accountid"].nunique()), n_eval=int(current["accountid"].nunique()), cort=raw_weight(graphs), ad3=int((table["n_posts"].ge(3) & table["tags"].map(len).ge(3)).sum())))
        groups = {}
        for i, item in enumerate(frame):
            groups.setdefault((item["unit"]["protocol"], item["unit"]["mode"]), []).append(i)
        sampled = set()
        for indexes in groups.values():
            ordered = sorted(indexes, key=lambda i: frame[i]["x"])
            sampled |= {ordered[int(round(p * (len(ordered) - 1)))] for p in args.sample_quantiles}
        for i in sorted(sampled):
            unit = frame[i]["unit"]
            tick = perf_counter()
            history, current, t0, days = cut_unit(data["streams"][unit["protocol"]], unit, cfg)
            built = unit_networks(history, t0, days, specs)
            nodes = sorted(history["accountid"].astype(str).unique())
            population = sorted(set(current["accountid"].astype(str)))
            fake = set(rng.choice(population, size=max(1, len(population) // 2), replace=False))
            for name, spec in specs.items():
                for clustering, seed in runs_of(spec, seeds):
                    partition = leiden_one(built["nets"][name], nodes, seed) if clustering == "leiden" else components_partition(built["nets"][name], nodes)
                    g_permutation_null(partition, set(population), fake, nf["n_perm"], nf["seed"])
            frame[i]["measured"] = perf_counter() - tick
            points.append((frame[i]["x"], frame[i]["measured"]))
            print(f"[{campaign} {unit['protocol']} {unit['mode']}] mẫu {frame[i]['x']} dòng: {frame[i]['measured']:.1f}s", flush=True)
        rows += frame
        del data
    fit = runtime_fit([x for x, _ in points], [s for _, s in points])
    peak = peak_memory_mb()
    out = []
    for item in rows:
        unit = item["unit"]
        predicted = predict_hours(fit, [item["x"]], 1)["hours"] * 3600
        out.append(dict(campaign=unit["campaign"], protocol=unit["protocol"], mode=unit["mode"], episode=unit["episode"], day=unit["day"], q=unit["q"], n_rows_D_tau=item["x"], n_nodes=item["n_accounts"], n_eval=item["n_eval"], cort_weight_raw=item["cort"], n_ad_L3=item["ad3"], sampled="measured" in item, measured_s=item.get("measured", np.nan), predicted_s=predicted, peak_rss_mb=peak))
    table = pd.DataFrame(out, columns=ESTIMATE_COLUMNS)
    write_csv(table, files["runtime_estimate"], ESTIMATE_COLUMNS)
    limit = cfg["sv_decisions"]["memory_rule"]["params"]["max_ram_gb"] * 1024
    print(f"Khớp log(giây) = a + b·log(dòng): a={fit['a']:.3f} b={fit['b']:.3f} R²={fit['r2']:.3f} n={fit['n_points']}; tổng dự báo {table['predicted_s'].sum() / 3600:.2f} giờ; RSS đỉnh {peak} MB.", flush=True)
    write_part(files["run"], "estimate", run_payload(setup, files, state, dict(fit=fit, predicted_hours_total=float(table["predicted_s"].sum() / 3600), max_ram_mb=limit)), args, {}, started)
    if peak is not None and peak > limit:
        raise SystemExit(f"RSS đỉnh {peak} MB vượt {limit} MB (memory_rule). DỪNG, hỏi SV.")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["estimate", "stage-a", "stage-b"])
    parser.add_argument("--campaigns", nargs="+", default=None)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=None)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=None)
    parser.add_argument("--output-dir", default=None, help="Thư mục ngoài reports/ cho chạy thử; mặc định b2_output_dir (cần tag b2-run-v5, mã sạch).")
    parser.add_argument("--sample-quantiles", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    setup = load_setup()
    out_dir, state = guard(args)
    files = output_files(out_dir, setup["cfg"])
    if args.command == "stage-b":
        read_stage_a(files)
    if not config_matches_tag(PATHS["b2_config"], CONFIG_TAG):
        raise SystemExit(f"TỪ CHỐI: {PATHS['b2_config']} khác bản ở tag {CONFIG_TAG}.")
    check_kc(setup["data_paths"], setup["k_c"], campaigns_of(setup["cfg"]), setup["t7"]["control_min"])
    out_dir.mkdir(parents=True, exist_ok=True)
    started = now()
    {"estimate": cmd_estimate, "stage-a": cmd_stage_a, "stage-b": cmd_stage_b}[args.command](args, setup, out_dir, state, files, started)


if __name__ == "__main__":
    main()
