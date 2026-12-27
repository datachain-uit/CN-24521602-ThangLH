"""NULL (Review-2026-12-05 §3.2, §4 QT17, §6.3, §6.6): null hoán vị nhãn của G cho các mốc S3b và H1(c) của T13 trên DS2-v2, 30 data seed.

Phân hoạch của T13 không được lưu: chạy lại B0/B1 ở đúng các mốc với đúng tham số configs/t13.json (thế giới, mode, make_marks, iter_campaign_rows); chỉ chạy B1_chuan (B1_goc bỏ qua bằng tập done, không ảnh hưởng B1_chuan) và B0_K2, B0_K3, Leiden seed theo configs/null.json.
Mỗi phân hoạch: g_observed phải khớp f1_star và G của dòng (dung sai configs/null.json reproduction.tolerance), rồi g_permutation_null (§6.3) và null_summary của src/eval/w1.py. Phân hoạch chỉ giữ trong bộ nhớ; CSV chỉ chứa số tổng hợp.
Seed hợp lệ = mốc eligible hoặc mốc pre_t0 (run_model của iter_campaign_rows); mốc khác không eligible ghi dòng chỉ số NaN.
Chạy tiếp: đơn vị (scenario, mode, p1_methods, data_seed) đủ dòng thì bỏ qua; đơn vị dở dang bị xóa khỏi CSV rồi chạy lại.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_t13 import PATHS, START, append_rows, campaign_name, events_p1, events_seconds, load_config as load_t13, make_marks, seconds_stream, world_background, world_jobs, world_t0  # noqa: E402
from scripts.summarize_t13 import mark_id  # noqa: E402
from src.eval.metrics import best_cluster_scores  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.t7_checkpoints import TRIV_METHODS as T7_TRIV_METHODS, format_tau, iter_campaign_rows, observe, result_key  # noqa: E402
from src.eval.w1 import config_matches_tag, g_observed, g_permutation_null, null_summary, write_run_json  # noqa: E402

NULL_CONFIG_TAG = "null-v1"
UNIT = ["scenario", "mode", "p1_methods", "data_seed"]
COLUMNS = ["scenario", "mode", "p1_methods", "mark", "data_seed", "method", "leiden_seed", "role", "tau", "tau_rel_t0", "eligible", "pre_t0", "n_io", "n_ctrl", "n_eval", "f1_star", "floor", "g_observed", "g_null_mean", "g_null_p95", "above_p95", "in_band", "g_excess", "best_cluster_size", "best_cluster_n_io", "best_cluster_n_ctrl", "n_clusters_ge2", "n_io_clusters_ge2", "n_io_singletons", "n_coord_actions_in_D_tau", "n_perm", "perm_seed", "runtime_s", "ds_version", "gamma_shape", "world_mean"]
STAT_COLUMNS = ["n_eval", "f1_star", "floor", "g_observed", "g_null_mean", "g_null_p95", "above_p95", "in_band", "g_excess", "best_cluster_size", "best_cluster_n_io", "best_cluster_n_ctrl", "n_clusters_ge2", "n_io_clusters_ge2", "n_io_singletons"]
T13_KEYS_USED = ["ds_version", "data_seeds", "world", "modes", "ctrl_cap_per_day", "clean_sample_from", "episode_control_min", "layers", "t7_params", "marks", "stats", "leiden_seeds_main", "leiden_seeds_check", "n_check_seeds", "check_runs"]
DEVIATIONS = [
    "configs/paths.json: thêm khóa null_config = configs/null.json và null_output_dir = reports/NULL.",
    "src/eval/w1.py: write_run_json thêm tham số tùy chọn experiment (mặc định \"W1\", hành vi cũ giữ nguyên); NULL truyền \"NULL\".",
    "Seed hợp lệ = mốc eligible hoặc mốc pre_t0 (run_model = eligible or pre_t0 của iter_campaign_rows, như criteria.json của T13), thay cho chữ 'eligible = False: NaN' của prompt (SV đồng ý 2026-12-07). Cột eligible giữ nguyên; summarize ghi thêm eligible_only (chỉ mô tả).",
    "B1_goc không chạy: khóa của nó được đưa vào tập done của iter_campaign_rows; đồ thị và Leiden của B1_chuan dựng riêng theo biến thể nên không đổi.",
    "Mốc ngày không eligible: một dòng NaN cho mỗi phương pháp × Leiden seed (T13 ghi một dòng seed NaN mỗi phương pháp); tái lập so dòng seed NaN của T13 với dòng Leiden 42.",
    "Cụm tốt nhất của mô tả cụm = cụm của best_cluster_scores(return_index=True) trên phân hoạch đã cắt theo tập đánh giá (hòa giữ cụm đầu như F1*).",
]


def load_null_config():
    return json.loads((ROOT / PATHS["null_config"]).read_text(encoding="utf-8"))


def load_criteria(t13):
    """Khóa world_mean chính của reports/T13/criteria.json."""
    criteria = json.loads((ROOT / PATHS["t13_output_dir"] / "criteria.json").read_text(encoding="utf-8"))
    return criteria[f"world_mean={float(t13['world']['mean_actions_per_day']):g}"]


def run_specs(ncfg):
    """[(scenario, mode, p1_methods, {mark: role})] theo configs/null.json; role: s3b_main, s3b_report, h1c_main, h1c_report."""
    specs = {}
    s, h = ncfg["s3b"], ncfg["h1c"]
    for scenario in s["main"]["scenarios"]:
        for mode in [s["main"]["mode"], *s["report_modes"]]:
            role = "s3b_main" if mode == s["main"]["mode"] else "s3b_report"
            specs.setdefault((scenario, mode, s["main"]["p1_methods"]), {}).update({mark: role for mark in s["main"]["mark_ids"]})
    for mode in [*h["main"]["modes"], *h["report_modes"]]:
        for mark in [h["main"]["mark"], *h["report_marks"]]:
            role = "h1c_main" if mode in h["main"]["modes"] and mark == h["main"]["mark"] else "h1c_report"
            specs.setdefault((h["main"]["scenario"], mode, h["main"]["p1_methods"]), {})[mark] = role
    return [(*key, roles) for key, roles in specs.items()]


def check_s3b_marks(ncfg, criteria):
    """mark_ids của configs/null.json phải trùng các mốc S3b của criteria.json (mọi kịch bản chính)."""
    for scenario in ncfg["s3b"]["main"]["scenarios"]:
        found = sorted(criteria["S3b"][scenario]["by_mark"])
        if found != sorted(ncfg["s3b"]["main"]["mark_ids"]):
            raise ValueError(f"Mốc S3b của {scenario} trong criteria.json ({found}) khác configs/null.json.")


def null_stats(partition, population, truth, f1_star, n_perm, perm_seed, quantile, tolerance):
    """Số tổng hợp của một phân hoạch: G quan sát (kiểm khớp f1_star, G của T13), null hoán vị §6.3, mô tả cụm. Raise nếu tập đánh giá thiếu IO hoặc control."""
    pop = set(population)
    truth = set(truth) & pop
    n_io, n_ctrl = len(truth), len(pop) - len(truth)
    if n_io == 0 or n_ctrl == 0:
        raise ValueError(f"Tập đánh giá có n_io = {n_io}, n_ctrl = {n_ctrl}: G không xác định.")
    g_obs, f1, floor = g_observed(partition, pop, truth)
    if abs(f1 - f1_star) > tolerance or abs(g_obs - normalized_gain(f1_star, f1_floor(n_io, n_ctrl))) > tolerance:
        raise AssertionError(f"G quan sát ({f1}) khác f1_star của dòng ({f1_star}).")
    null = g_permutation_null(partition, pop, truth, n_perm, perm_seed)
    if len(null) != n_perm:
        raise AssertionError("Null không đủ số hoán vị.")
    summary = null_summary(g_obs, null, quantile)
    restricted = [set(c) & pop for c in partition if set(c) & pop]
    *_, best = best_cluster_scores(restricted, truth, return_index=True)
    cluster = restricted[best] if best >= 0 else set()
    large = [c for c in restricted if len(c) >= 2]
    return dict(n_eval=len(pop), f1_star=f1, floor=floor, g_observed=g_obs, **summary, in_band=not summary["above_p95"], g_excess=g_obs - summary["g_null_mean"], best_cluster_size=len(cluster), best_cluster_n_io=len(cluster & truth), best_cluster_n_ctrl=len(cluster - truth), n_clusters_ge2=len(large), n_io_clusters_ge2=sum(1 for c in large if c & truth), n_io_singletons=sum(1 for c in restricted if len(c) == 1 and c & truth))


def run_spec(spec, modes, world, world_meta, data_seed, ncfg, t13, wcfg):
    """Một (scenario, mode, p1) × data seed: dòng CSV cho mọi mốc của spec × null_methods × Leiden seed."""
    clock = perf_counter()
    scenario, mode, p1, roles = spec
    p1_on = p1 == "on"
    stream = modes[mode][2]["stream"] if p1_on else seconds_stream(modes[mode][2]["stream"])
    coord_times = START + pd.to_timedelta(world.loc[world["is_coord_action"], "t"].to_numpy(np.int64), unit="s")
    marks = make_marks(stream, coord_times, world_t0(world_meta), t13["marks"], p1_on)
    marks["mark"] = marks.apply(mark_id, axis=1)
    missing = set(roles) - set(marks["mark"])
    if missing:
        raise ValueError(f"{scenario}/{mode}/p1{p1}/{data_seed}: thiếu mốc {sorted(missing)}.")
    selected = marks.loc[marks["mark"].isin(roles)].reset_index(drop=True)
    shape, mean = float(wcfg["gamma_shape"]), float(wcfg["mean_actions_per_day"])
    name = campaign_name(scenario, mode, p1, shape, mean, data_seed)
    extra, nf = ncfg["report_extra"], ncfg["null_g"]
    seeds, methods = extra["leiden_seeds"], extra["null_methods"]
    skip = set()
    for mark in selected.to_dict("records"):
        base = dict(campaign=name, episode=mark["episode"], q=mark["q"], tau=mark["tau"])
        skip |= {result_key({**base, "method": method, "seed": np.nan}) for method in [*T7_TRIV_METHODS, "B1_goc"]}
        skip |= {result_key({**base, "method": "B1_goc", "seed": seed}) for seed in seeds}
    partitions = {}

    def keep(base, records):
        for record in records:
            partitions.setdefault((format_tau(base["tau"]), record["method"], int(record["seed"])), {}).setdefault(record["cluster"], set()).add(record["accountid"])

    events_fn = events_p1(t13["layers"]) if p1_on else events_seconds
    model_rows = list(iter_campaign_rows(stream, selected, events_fn, name, t13["t7_params"], t13["layers"], seeds, done=skip, progress=lambda _: None, partition_fn=keep))
    if any(row["method"].startswith("TRIV_") or row["method"] == "B1_goc" for row in model_rows):
        raise AssertionError("Dòng TRIV hoặc B1_goc không được bỏ qua.")
    found = {(format_tau(row["tau"]), row["method"], int(row["seed"])): row for row in model_rows if not pd.isna(row["seed"])}
    common = dict(scenario=scenario, mode=mode, p1_methods=p1, data_seed=int(data_seed), n_perm=nf["n_perm"], perm_seed=nf["seed"], ds_version=t13["ds_version"], gamma_shape=shape, world_mean=mean)
    rows = []
    for mark in selected.to_dict("records"):
        history, current = observe(stream, mark["tau"], mark["episode"])
        population = set(current["accountid"])
        truth = set(current.loc[~current["is_control"], "accountid"])
        run_model = bool(mark["eligible"]) or bool(mark["pre_t0"])
        info = dict(common, mark=mark["mark"], role=roles[mark["mark"]], tau=format_tau(mark["tau"]), tau_rel_t0=mark["tau_rel_t0"], eligible=bool(mark["eligible"]), pre_t0=bool(mark["pre_t0"]), n_io=mark["n_io"], n_ctrl=mark["n_ctrl"], n_coord_actions_in_D_tau=int(history["is_coord_action"].sum()))
        for method in methods:
            for seed in seeds:
                out = {column: np.nan for column in COLUMNS}
                out.update(info, method=method, leiden_seed=int(seed))
                if run_model:
                    key = (format_tau(mark["tau"]), method, int(seed))
                    if key not in found or key not in partitions:
                        raise AssertionError(f"Thiếu dòng hoặc phân hoạch {key}.")
                    row, started = found[key], perf_counter()
                    clusters = partitions[key]
                    stats = null_stats([clusters[index] for index in sorted(clusters)], population, truth, row["f1_star"], nf["n_perm"], nf["seed"], nf["quantile"], ncfg["reproduction"]["tolerance"])
                    if (stats["n_clusters_ge2"], stats["n_io_clusters_ge2"]) != (row["n_clusters_ge2"], row["n_io_clusters_ge2"]):
                        raise AssertionError(f"Số cụm của {key} khác dòng của iter_campaign_rows.")
                    if (len(truth), len(population) - len(truth)) != (mark["n_io"], mark["n_ctrl"]):
                        raise AssertionError(f"Tập đánh giá của {key} khác n_io, n_ctrl của mốc.")
                    out.update(stats, runtime_s=row["runtime_s"] + perf_counter() - started)
                rows.append(out)
    return rows, perf_counter() - clock


def run_seed(data_seed, specs, ncfg, t13, wcfg):
    """Mọi spec của một data seed: [(spec, dòng, runtime)]."""
    shape = float(wcfg["gamma_shape"])
    background = world_background(data_seed, shape, wcfg)
    out = []
    for scenario in dict.fromkeys(spec[0] for spec in specs):
        world, world_meta, modes = world_jobs(data_seed, int(scenario[3:]), shape, wcfg, t13, background)
        for spec in specs:
            if spec[0] == scenario:
                out.append((spec, *run_spec(spec, modes, world, world_meta, data_seed, ncfg, t13, wcfg)))
    return out


# --- CSV và chạy tiếp ---
def unit_of(spec, data_seed):
    return (spec[0], spec[1], spec[2], str(int(data_seed)))


def expected_rows(spec, ncfg):
    return len(spec[3]) * len(ncfg["report_extra"]["null_methods"]) * len(ncfg["report_extra"]["leiden_seeds"])


def done_units(path, specs, ncfg):
    """Đơn vị đủ dòng; đơn vị dở dang bị xóa khỏi CSV (ghi qua tệp tạm)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != COLUMNS:
        raise ValueError(f"{path} không đúng schema.")
    wanted = {unit_of(spec, 0)[:3]: expected_rows(spec, ncfg) for spec in specs}
    done = {tuple(key) for key, part in frame.groupby(UNIT, sort=False) if wanted.get(tuple(key[:3])) == len(part)}
    keep = frame.loc[[tuple(row) in done for row in frame[UNIT].itertuples(index=False)]]
    if len(keep) != len(frame):
        temp = path.with_suffix(".csv.tmp")
        keep.to_csv(temp, index=False, columns=COLUMNS)
        temp.replace(path)
        print(f"Xóa {len(frame) - len(keep)} dòng dở dang khỏi {path.name}.", flush=True)
    return done


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-data-seeds", type=int, default=None, help="Chỉ chạy n data seed đầu (thử khói, ước tính runtime).")
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả (chạy thử); mặc định null_output_dir.")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    ncfg, t13 = load_null_config(), load_t13()
    criteria = load_criteria(t13)
    check_s3b_marks(ncfg, criteria)
    if t13["t7_params"]["b0_clusters"] != [int(m.rsplit("K", 1)[1]) for m in ncfg["report_extra"]["null_methods"] if m.startswith("B0_")]:
        raise ValueError("null_methods B0 của configs/null.json khác t7_params.b0_clusters của configs/t13.json.")
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS[ncfg["outputs"]["dir_key"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, run_path = out_dir / ncfg["outputs"]["per_unit"], out_dir / ncfg["outputs"]["run"]
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seeds = t13["data_seeds"][: args.n_data_seeds] if args.n_data_seeds else t13["data_seeds"]
    wcfg = dict(t13["world"])
    specs = run_specs(ncfg)
    done = done_units(csv_path, specs, ncfg)
    source = ncfg["source_t13"]
    payload = dict(task="NULL", review=ncfg["review"], interpreter=f"python {platform.python_version()}", python_version=sys.version, config_null=ncfg, config_null_tag=NULL_CONFIG_TAG, config_null_matches_tag=config_matches_tag(PATHS["null_config"], NULL_CONFIG_TAG), config_t13_tag=source["tag"], config_t13_matches_tag=config_matches_tag(PATHS["t13_config"], source["tag"]), config_t13_used={key: t13[key] for key in T13_KEYS_USED}, world_mean=float(wcfg["mean_actions_per_day"]), runs=[dict(scenario=s, mode=m, p1_methods=p, marks=r) for s, m, p, r in specs], deviations=DEVIATIONS, outputs=dict(per_unit=csv_path.name))
    for key, tag in (("config_null_matches_tag", NULL_CONFIG_TAG), ("config_t13_matches_tag", source["tag"])):
        if not payload[key]:
            print(f"CẢNH BÁO: {key} = False (tag {tag}).", flush=True)
    print(f"Kết quả: {csv_path} ({len(done)} đơn vị đã có).", flush=True)
    runtimes = {}
    for data_seed in seeds:
        todo = [spec for spec in specs if unit_of(spec, data_seed) not in done]
        if not todo:
            continue
        for spec, rows, seconds in run_seed(data_seed, todo, ncfg, t13, wcfg):
            append_rows(csv_path, rows, COLUMNS)
            done.add(unit_of(spec, data_seed))
            name = f"{spec[0]}_{spec[1]}_p1{spec[2]}"
            runtimes[name] = runtimes.get(name, 0.0) + seconds
            print(f"[{name}] seed={data_seed} {len(rows)} dòng {seconds:.1f}s", flush=True)
        write_run_json(run_path, "null_t13", payload, args, {name: round(seconds, 1) for name, seconds in runtimes.items()}, started_utc, experiment="NULL")
    write_run_json(run_path, "null_t13", payload, args, {}, started_utc, experiment="NULL")


if __name__ == "__main__":
    main()
