"""W1-sim (Review-2026-12-05 §6.2 S4, §6.3, §6.6): S4 của configs/w1.json (tag w1-v1) trên DS2-v2, 30 data seed.

Mỗi lượt = (kịch bản, mode, p1_methods, ngày); tại τend của ngày, DW1 = các hành động của chính ngày đó (history = current), B0/B1 (Leiden 42–44), TRIV 5 điểm × 2 chiều (20 hoán vị), null hoán vị G cho B1_chuan, B0_K2, B0_K3.
Thế giới và các mode dùng lại run_t13 với đúng tham số configs/t13.json. Phân hoạch chỉ giữ trong bộ nhớ; CSV chỉ chứa số tổng hợp.
Chạy tiếp: đơn vị (kịch bản, mode, p1, ngày, data seed) đã có trong cả hai CSV thì bỏ qua; đơn vị dở dang bị xóa khỏi CSV rồi chạy lại.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_t13 import PATHS, append_rows, events_p1, events_seconds, load_config as load_t13, scores_seconds, seconds_stream, world_jobs  # noqa: E402
from src.eval.presence import presence_baseline_scores, presence_scores  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.seckin_protocol import BASELINES  # noqa: E402
from src.eval.t7_checkpoints import RESULT_COLUMNS, TRIV_METHODS as T7_TRIV_METHODS, format_tau, iter_campaign_rows, observe, result_key  # noqa: E402
from src.eval.w1 import W1_SCORES, assert_w1_cut, config_matches_tag, day_window, g_observed, g_permutation_null, load_w1_config, null_summary, tau_end, valid_day, w1_trivial_rows, write_run_json  # noqa: E402
from src.simulation.synthetic_v2 import START, world_background  # noqa: E402

W1_CONFIG_TAG = "w1-v1"
DATASET = "DS2-v2"
UNIT = ["scenario", "mode", "p1_methods", "window_day_index", "data_seed"]
PER_SEED_COLUMNS = [*UNIT, "method", "leiden_seed", "tau_end", "n_io", "n_ctrl", "eligible", "f1_star", "precision_star", "recall_star", "floor", "g", "g_null_mean", "nmi", "n_clusters_ge2", "n_io_clusters_ge2", "largest_io_cluster_share", "auc", "f1_seed42", "best_of", "beta_retweet", "beta_hashtag", "beta_mention", "beta_url", "runtime_s", "ds_version", "gamma_shape", "world_mean"]
NULL_COLUMNS = ["dataset", "scenario", "mode", "p1_methods", "data_seed", "method", "leiden_seed", "mark", "n_io", "n_eval", "g_observed", "g_null_mean", "g_null_p95", "above_p95", "n_perm", "perm_seed"]
NULL_UNIT = ["scenario", "mode", "p1_methods", "data_seed"]
# Schema có ngày (W1-sim mở rộng): thêm window_day_index để nhiều ngày của cùng (kịch bản, mode, p1, data seed) không bị đếm gộp.
NULL_COLUMNS_DAY = [*NULL_COLUMNS[:4], "window_day_index", *NULL_COLUMNS[4:]]
TRIV_W1 = [f"TRIV_{score}_{direction}" for score in W1_SCORES for direction in ("high", "low")] + ["TRIV_best"]
T13_KEYS_USED = ["ds_version", "data_seeds", "world", "modes", "ctrl_cap_per_day", "clean_sample_from", "episode_control_min", "layers", "t7_params", "tiebreak", "triv_tiebreak_seed", "stats"]
DEVIATIONS = [
    "configs/paths.json: thêm khóa w1_config = configs/w1.json (SV chọn phương án A, 2026-12-06), commit cùng mã dưới tag w1-sim-v1.",
    "scripts/summarize_t13.py: triv_loco thêm tham số tùy chọn scores (mặc định 4 điểm cũ của T13, hành vi cũ giữ nguyên); W1-sim truyền 5 điểm.",
    "Không sửa scripts/run_t13.py: run.json của W1 ghi bằng src/eval/w1.write_run_json (gộp theo lần chạy như T13, khóa parts.w1_sim).",
    "iter_campaign_rows của T7 tự sinh dòng TRIV 3 điểm: bỏ qua bằng tập done như run_mode của T13; TRIV của W1 là 5 điểm × 2 chiều (w1_trivial_rows).",
    "B0_K2/K3 dùng cùng danh sách seed [42, 43, 44] với Leiden (iter_campaign_rows); null hoán vị tính cho B1_chuan, B0_K2, B0_K3 ở cả 3 seed, không tính cho B1_goc (SV xác nhận 2026-12-06).",
    "Lượt mô tả seckin_h0 (sim0, ngày chỉ số 6, p1 = on) lấy mode từ configs/t13.json criteria.h1c.report_modes; chỉ mô tả.",
    "Điểm p1 = off: 3 điểm của scores_seconds (T13, Δt = 0 ở độ phân giải giây) ghép days_episode, days_history của presence_scores(DW1, DW1, τ); p1 = on: presence_baseline_scores(DW1, DW1, τ). Không khử trùng sự kiện giữa các lớp (DS2-v2 gán mỗi hành động vào đúng một lớp).",
    "Phân tích mô tả bổ sung sau Bước 1, trước khi có bất kỳ giá trị S4 nào (SV 2026-12-06): cột g_null_mean trong w1_sim_per_seed.csv (B1_chuan, B0) và khóa i.descriptive.floor_check trong w1_s4.json (mức sàn, tỷ lệ G < 0, hiệu ghép của G_excess = g_observed − g_null_mean và g_observed − g_null_p95, cờ floor_mismatch ngưỡng 0,2). Không clip G; không đổi quy tắc hay kết luận S4 đã chốt.",
]


def run_specs(w1, t13):
    """Các lượt (tên, kịch bản, mode, p1_methods, chỉ số ngày) từ configs/w1.json s4_w1 (và mode mô tả từ configs/t13.json criteria.h1c.report_modes)."""
    i, ii = w1["s4_w1"]["i"], w1["s4_w1"]["ii"]
    specs = [("i_clean", i["scenario"], i["clean_mode"], i["p1_methods"], i["window_day_index"]), ("i_u0", i["scenario"], i["test_mode"], i["p1_methods"], i["window_day_index"])]
    for scenario in ii["scenarios"]:
        specs += [(f"ii_on_{scenario}", scenario, ii["mode"], ii["p1_methods"], ii["window_day_index"]), (f"ii_off_{scenario}", scenario, ii["mode"], ii["p1_report_extra"], ii["window_day_index"])]
    specs += [(f"desc_{mode}", i["scenario"], mode, i["p1_methods"], i["window_day_index"]) for mode in t13["criteria"]["h1c"]["report_modes"]]
    return specs


def w1_scores_fn(p1_on, tau):
    """5 điểm trên DW1 theo thứ tự W1_SCORES; history = current = DW1."""
    if p1_on:
        return lambda current: presence_baseline_scores(current, current, tau)[list(W1_SCORES)]

    def seconds(current):
        old, new = scores_seconds(current)[list(BASELINES)], presence_scores(current, current, tau)
        if not old.index.equals(new.index):
            raise AssertionError("Tập tài khoản của scores_seconds và presence_scores khác nhau.")
        return old.join(new, how="left")[list(W1_SCORES)]
    return seconds


def run_unit(spec, job, data_seed, w1, t13, mean, unit_hook=None, null_columns=NULL_COLUMNS, day_match=None):
    """Một lượt × data seed: trả (dòng per_seed, dòng null, runtime giây).

    unit_hook (tùy chọn, mặc định None): gọi một lần sau mỗi đơn vị hợp lệ với dict(base, tau, current, truth, layers, graphs, info, partitions, rows) của B1 chính; không ảnh hưởng dòng kết quả.
    null_columns: NULL_COLUMNS (cũ) hoặc NULL_COLUMNS_DAY (dòng null có thêm window_day_index).
    day_match (tùy chọn, mặc định None; SIM-vol): hàm ghép khối lượng áp lên luồng của ngày trước khi tính τend và chấm.
    """
    clock = perf_counter()
    name, scenario, mode, p1, day_index = spec
    p1_on = p1 == "on"
    prepared = job[mode][2]
    stream = prepared["stream"] if p1_on else seconds_stream(prepared["stream"])
    if stream["episode"].nunique() != 1:
        raise ValueError("Luồng DS2-v2 phải có đúng một đợt.")
    day = START + pd.Timedelta(days=int(day_index))
    stream_d = day_window(stream, day)
    if day_match is not None:
        stream_d = day_match(stream_d)
    tau = tau_end(stream_d)
    episode = int(stream_d["episode"].iloc[0])
    history, current = observe(stream_d, tau, episode)
    assert_w1_cut(history, current, day, tau)
    vd, nf = w1["valid_day"], w1["null_g"]
    check = valid_day(current, vd["min_io"], vd["min_ctrl"])
    floor = f1_floor(check["n_io"], check["n_ctrl"])
    campaign = f"W1_{scenario}_{mode}_p1{p1}_d{day_index}_s{data_seed}"
    marks = pd.DataFrame([dict(episode=episode, q=np.nan, tau=tau, **check)])
    skip = {result_key(dict(campaign=campaign, episode=episode, q=np.nan, tau=tau, method=method, seed=np.nan)) for method in T7_TRIV_METHODS}
    partitions, built = {}, {}

    def keep(base, records):
        for record in records:
            partitions.setdefault((record["method"], record["seed"]), {}).setdefault(record["cluster"], set()).add(record["accountid"])

    methods = w1["methods"]

    def keep_graphs(_, method, graphs, info):
        if method == methods["b1"]:
            built.update(graphs=graphs, info=info)

    model_rows = list(iter_campaign_rows(stream_d, marks, events_p1(t13["layers"]) if p1_on else events_seconds, campaign, t13["t7_params"], t13["layers"], methods["leiden_seeds"], done=skip, progress=lambda _: None, partition_fn=keep, graphs_fn=None if unit_hook is None else keep_graphs))
    if any(row["method"].startswith("TRIV_") for row in model_rows):
        raise AssertionError("Dòng TRIV của T7 không được bỏ qua.")
    triv = {}
    if check["eligible"]:
        started = perf_counter()
        ts = w1["trivial_scores"]
        found = w1_trivial_rows(current, w1_scores_fn(p1_on, tau), ts["tiebreak"]["permutation_seeds"], t13["triv_tiebreak_seed"], tuple(ts["assert_auc_half"]["scores"]), ts["assert_auc_half"]["value"], ts["assert_auc_half"]["tolerance"])
        share = (perf_counter() - started) / len(found)
        triv = {row["method"]: dict(row, runtime_s=share) for row in found}
    population = set(current["accountid"])
    truth = set(current.loc[~current["is_control"], "accountid"])
    null_methods = {methods["b1"], *methods["b0"]}
    extra = dict(scenario=scenario, mode=mode, p1_methods=p1, window_day_index=int(day_index), data_seed=int(data_seed), tau_end=format_tau(tau), n_io=check["n_io"], n_ctrl=check["n_ctrl"], eligible=check["eligible"], ds_version=t13["ds_version"], gamma_shape=float(t13["world"]["gamma_shape"]), world_mean=float(mean))
    per_seed, nulls = [], []
    for row in model_rows:
        out = {column: np.nan for column in PER_SEED_COLUMNS}
        out.update({key: row[key] for key in RESULT_COLUMNS if key in out}, **extra, method=row["method"], leiden_seed=row["seed"])
        out.update(floor=floor, g=normalized_gain(row["f1_star"], floor))
        if check["eligible"] and row["method"] in null_methods:
            clusters = partitions[(row["method"], row["seed"])]
            partition = [clusters[index] for index in sorted(clusters)]
            g_obs, f1, _ = g_observed(partition, population, truth)
            if abs(f1 - row["f1_star"]) > 1e-12 or abs(g_obs - out["g"]) > 1e-12:
                raise AssertionError(f"G quan sát của null khác f1_star của {row['method']}/{row['seed']}.")
            null = g_permutation_null(partition, population, truth, nf["n_perm"], nf["seed"])
            if len(null) != nf["n_perm"]:
                raise AssertionError("Null không đủ số hoán vị.")
            summary = null_summary(g_obs, null, nf["quantile"])
            out["g_null_mean"] = summary["g_null_mean"]
            day_key = dict(window_day_index=int(day_index)) if "window_day_index" in null_columns else {}
            nulls.append(dict(dataset=DATASET, scenario=scenario, mode=mode, p1_methods=p1, **day_key, data_seed=int(data_seed), method=row["method"], leiden_seed=int(row["seed"]), mark=w1["marks"]["main"], n_io=check["n_io"], n_eval=len(population), g_observed=g_obs, **summary, n_perm=nf["n_perm"], perm_seed=nf["seed"]))
        per_seed.append(out)
    for method in TRIV_W1:
        out = {column: np.nan for column in PER_SEED_COLUMNS}
        out.update(**extra, method=method, leiden_seed=np.nan, floor=floor)
        if method in triv:
            row = triv[method]
            out.update(f1_star=row["f1_star"], auc=row["auc"], f1_seed42=row["f1_seed42"], best_of=row.get("best_of", np.nan), runtime_s=row["runtime_s"], g=normalized_gain(row["f1_star"], floor))
        per_seed.append(out)
    seconds = perf_counter() - clock
    if unit_hook is not None and check["eligible"]:
        ordered = {key: [clusters[index] for index in sorted(clusters)] for key, clusters in partitions.items()}
        unit_hook(dict(base=extra, tau=tau, current=current, truth=truth, layers=tuple(t13["layers"]), graphs=built["graphs"], info=built["info"], partitions=ordered, rows=per_seed))
    return per_seed, nulls, seconds


def run_seed(data_seed, specs, w1, t13, mean, unit_hook=None, null_columns=NULL_COLUMNS):
    """Mọi lượt của một data seed: [(spec, dòng per_seed, dòng null, runtime)]."""
    wcfg = dict(t13["world"], mean_actions_per_day=float(mean))
    shape = float(wcfg["gamma_shape"])
    background = world_background(data_seed, shape, wcfg)
    out = []
    for scenario in dict.fromkeys(spec[1] for spec in specs):
        _, _, modes = world_jobs(data_seed, int(scenario[3:]), shape, wcfg, t13, background)
        for spec in specs:
            if spec[1] == scenario:
                out.append((spec, *run_unit(spec, modes, data_seed, w1, t13, mean, unit_hook, null_columns)))
    return out


# --- CSV và chạy tiếp ---
def read_csv(path, columns):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != columns:
        raise ValueError(f"{path} không đúng schema.")
    return frame


def unit_of(spec, data_seed):
    return (spec[1], spec[2], spec[3], str(int(spec[4])), str(int(data_seed)))


def check_null_schema(specs, null_columns):
    """Khóa null của schema: đủ năm cột như UNIT khi có window_day_index; schema cũ mà có hơn một ngày cho cùng (kịch bản, mode, p1) thì báo lỗi."""
    if "window_day_index" in null_columns:
        return UNIT
    days = {}
    for spec in specs:
        days.setdefault((spec[1], spec[2], spec[3]), set()).add(int(spec[4]))
    many = sorted(key for key, found in days.items() if len(found) > 1)
    if many:
        raise ValueError(f"Schema null cũ không có window_day_index nhưng lượt chạy có nhiều ngày: {many}.")
    return NULL_UNIT


def done_units(per_path, null_path, specs, w1, null_columns=NULL_COLUMNS):
    """Đơn vị đã xong: đủ dòng per_seed (model + TRIV) và, nếu eligible, đủ dòng null. Đơn vị dở dang bị xóa khỏi cả hai CSV (ghi qua tệp tạm)."""
    null_unit = check_null_schema(specs, null_columns)
    positions = [UNIT.index(column) for column in null_unit]
    per, null = read_csv(per_path, PER_SEED_COLUMNS), read_csv(null_path, null_columns)
    ds2 = null.loc[null["dataset"].eq(DATASET)]
    methods = w1["methods"]
    n_model = (2 + len(methods["b0"])) * len(methods["leiden_seeds"])
    n_null = (1 + len(methods["b0"])) * len(methods["leiden_seeds"])
    wanted = {unit[:4] for unit in (unit_of(spec, 0) for spec in specs)}
    null_count = ds2.groupby(null_unit).size().to_dict() if len(ds2) else {}
    done = set()
    for key, part in per.groupby(UNIT, sort=False):
        eligible = part["eligible"].eq("True").all()
        expected = n_model + len(TRIV_W1) if eligible else 2 + len(methods["b0"]) + len(TRIV_W1)
        if tuple(key[:4]) in wanted and len(part) == expected and null_count.get(tuple(key[i] for i in positions), 0) == (n_null if eligible else 0):
            done.add(tuple(key))
    done_null = {tuple(unit[i] for i in positions) for unit in done}
    keep_per = per.loc[[tuple(row) in done for row in per[UNIT].itertuples(index=False)]]
    keep_null = null.loc[[dataset != DATASET or tuple(row) in done_null for dataset, row in zip(null["dataset"], null[null_unit].itertuples(index=False))]]
    for path, frame, old, columns in ((per_path, keep_per, per, PER_SEED_COLUMNS), (null_path, keep_null, null, null_columns)):
        if len(frame) != len(old):
            temp = Path(path).with_suffix(".csv.tmp")
            frame.to_csv(temp, index=False, columns=columns)
            temp.replace(path)
            print(f"Xóa {len(old) - len(frame)} dòng dở dang khỏi {Path(path).name}.", flush=True)
    return done


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-data-seeds", type=int, default=None, help="Chỉ chạy n data seed đầu (thử khói, ước tính runtime).")
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả (chạy thử); mặc định w1_output_dir.")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    w1, t13 = load_w1_config(), load_t13()
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS["w1_output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    names = w1["outputs"]
    per_path, null_path, run_path = out_dir / names["w1_sim"]["per_seed"], out_dir / names["null"]["null_g"], out_dir / names["run"]
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seed_cfg = w1["s4_w1"]["data_seeds"]
    if t13[seed_cfg["key"]] is None or len(t13[seed_cfg["key"]]) != seed_cfg["n"]:
        raise ValueError("Số data seed của configs/t13.json khác s4_w1.data_seeds.n.")
    seeds = t13["data_seeds"][: args.n_data_seeds] if args.n_data_seeds else t13["data_seeds"]
    mean = float(t13["world"]["mean_actions_per_day"])
    specs = run_specs(w1, t13)
    done = done_units(per_path, null_path, specs, w1)
    payload = dict(task="W1-sim", review=w1["review"], config_w1=w1, config_w1_tag=W1_CONFIG_TAG, config_w1_matches_tag=config_matches_tag(PATHS["w1_config"], W1_CONFIG_TAG), config_t13_used={key: t13[key] for key in T13_KEYS_USED}, config_t13_h1c_report_modes=t13["criteria"]["h1c"]["report_modes"], runs=[dict(zip(["run", "scenario", "mode", "p1_methods", "window_day_index"], spec)) for spec in specs], world_mean=mean, deviations=DEVIATIONS, outputs=dict(per_seed=per_path.name, null_g=null_path.name))
    if not payload["config_w1_matches_tag"]:
        print(f"CẢNH BÁO: {PATHS['w1_config']} khác bản ở tag {W1_CONFIG_TAG}.", flush=True)
    if w1["methods"]["b0_clusters"] != t13["t7_params"]["b0_clusters"] or w1["methods"]["b1"] != "B1_chuan":
        raise ValueError("methods của configs/w1.json không khớp t7_params của configs/t13.json.")
    print(f"Kết quả: {per_path} ({len(done)} đơn vị đã có).", flush=True)
    runtimes = {}
    for data_seed in seeds:
        todo = [spec for spec in specs if unit_of(spec, data_seed) not in done]
        if not todo:
            continue
        for spec, per_seed, nulls, seconds in run_seed(data_seed, todo, w1, t13, mean):
            append_rows(null_path, nulls, NULL_COLUMNS)
            append_rows(per_path, per_seed, PER_SEED_COLUMNS)
            done.add(unit_of(spec, data_seed))
            runtimes[spec[0]] = runtimes.get(spec[0], 0.0) + seconds
            print(f"[{spec[0]}] seed={data_seed} eligible={per_seed[0]['eligible']} {seconds:.1f}s", flush=True)
        write_run_json(run_path, "w1_sim", payload, args, {name: round(seconds, 1) for name, seconds in runtimes.items()}, started_utc)
    write_run_json(run_path, "w1_sim", payload, args, {}, started_utc)


if __name__ == "__main__":
    main()
