"""P1-extra (Review-2026-12-26 §3.2, §3.3, §4 QT25, QT26, §6.4, §A.1): hai bảng bổ sung cho bài 1, chỉ đọc CSV đã commit, không chạy lại mô hình.

p1_b1_vs_nofilter.csv (QT25): F1* của B1 so với co-retweet không lọc, 12 ô (v4, W1 × GOC, VC × 3 chiến dịch chính), cùng quy tắc đọc và họ Holm 6 ô mỗi chế độ của B2.
p1_normalized_gain.csv (QT26): G vượt null và bản chuẩn hóa (G − G_null)/(1 − G_null) của B1 và TRIV_LOCO, 12 ô. Bản chuẩn hóa thêm sau khi đã thấy kết quả, chỉ dùng ở phụ lục.
Cách gộp: trung bình G và G_null qua các Leiden seed trong ngày (W1) hoặc đợt (v4), rồi trừ hoặc chuẩn hóa, rồi trung bình các ngày trong đợt.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_b2, summarize_b2 as sb  # noqa: E402
from scripts.summarize_qt19 import PATHS, read_json, sha256_files, write_csv  # noqa: E402
from scripts.summarize_qt20 import load_null_real  # noqa: E402
from src.eval.episode_rule import add_holm, read_rule, sign_flip_row  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.w1 import load_w1_config, write_run_json  # noqa: E402

N_PERM, PERM_SEED = 5000, 42  # số hoán vị của null TRIV: §3.3
NOISE = 1e-12  # |hiệu| dưới mức này là sai số dấu phẩy động, đặt bằng 0 (§3.2)
OUT_B1, OUT_NORM, OUT_RUN = "p1_b1_vs_nofilter.csv", "p1_normalized_gain.csv", "run.json"
B1_PAIR = ("B1_chuan", "B2_coRT_nofilter")
SOURCES = {"b2_episode": "reports/B2/b2_per_episode.csv", "v4_new": "reports/G_v4b/g_v4b_null_g.csv", "v4_r5": "reports/T9c/B1/r5_null_g.csv", "w1_null": "reports/W1/w1_null_g.csv", "w1_day": "reports/W1/w1_real_per_day.csv"}
STATS = ["g_exc", "g_norm"]
NORM_COLUMNS = ["mode", "protocol", "campaign", "n", "leiden_seeds", "triv_choice", *[f"{name}_{side}" for name in ("ceiling", *STATS) for side in ("b1", "triv")]]
NORM_COLUMNS += [f"{stat}_{what}" for stat in STATS for what in ("diff", "lo", "hi", "reading", "p", "p_min", "p_holm")] + ["holm_m"]
NORM_COLUMNS += [f"b1_{stat}_vs0_{what}" for stat in STATS for what in ("lo", "hi", "reading", "p", "p_holm")]


# --- Bảng 1: B1 so với co-retweet không lọc ---
def b1_vs_nofilter(refs, cfg, ncfg):
    cp, rows = sb.cmp_params(cfg), []
    ep = pd.read_csv(ROOT / SOURCES["b2_episode"])
    nofilter = run_b2.nofilter_id(cfg)
    for mode in run_b2.MODES:
        for protocol in run_b2.PROTOCOLS:
            for campaign in cfg["campaigns_main"]:
                cell = dict(mode=mode, protocol=protocol, campaign=campaign)
                b1, _ = sb.ref_tables(refs, **cell)
                other = sb.b2_episode_table(ep, nofilter, **cell)
                if b1["episode"].tolist() != other["episode"].tolist():
                    raise AssertionError(f"Tập đợt khác nhau ở {cell}. DỪNG.")
                noise = (other["f1"] - b1["f1"]).abs() < NOISE
                other["f1"] = other["f1"].mask(noise, b1["f1"])
                rows.append(sb.compare_row(b1, other, cp, ncfg["zero_tol"], **cell, pair="|".join(B1_PAIR), role=sb.ROLE_NOFILTER, campaign_role=run_b2.role_of(cfg, campaign), method=B1_PAIR[0], ref=B1_PAIR[1], method_choice="", ref_choice=nofilter))
    keep = [c for c in sb.COMPARE_COLUMNS if c != "choice_campaigns" and not c.startswith(("n_units", "flagged"))]
    return sb.with_holm(pd.DataFrame(rows, columns=sb.COMPARE_COLUMNS), cfg)[keep]


# --- Bảng 2: bản chuẩn hóa ---
@lru_cache(maxsize=None)
def null_gain_of_score(n_io, n_ctrl, n_perm=N_PERM, seed=PERM_SEED):
    """G trung bình của ngưỡng tốt nhất khi điểm số độc lập với nhãn; chỉ phụ thuộc số IO và số control."""
    n, floor = n_io + n_ctrl, f1_floor(n_io, n_ctrl)
    labels = np.r_[np.ones(n_io), np.zeros(n_ctrl)]
    hits = np.random.default_rng(seed).permuted(np.tile(labels, (n_perm, 1)), axis=1).cumsum(axis=1)
    return float(normalized_gain((2 * hits / (np.arange(1, n + 1) + n_io)).max(axis=1), floor).mean())


def episode_stats(units):
    """units: mỗi ngày (W1) hoặc đợt (v4) một dòng, cột episode, g, g_null; trả trung bình theo đợt của trần, G vượt null, bản chuẩn hóa."""
    ceiling, excess = 1 - units["g_null"], units["g"] - units["g_null"]
    table = pd.DataFrame(dict(episode=units["episode"], ceiling=ceiling, g_exc=excess, g_norm=excess / ceiling))
    return table.groupby("episode").mean().sort_index()


def b1_v4_units(protocol, campaign):
    frame = pd.concat([pd.read_csv(ROOT / SOURCES[name]) for name in ("v4_new", "v4_r5")], ignore_index=True)
    part = frame.loc[frame["protocol"].eq(protocol) & frame["campaign"].eq(campaign) & frame["method"].eq("B1_chuan")]
    seeds = part.groupby("episode")["leiden_seed"].agg(lambda s: tuple(sorted(s)))
    if part.empty or seeds.nunique() != 1:
        raise AssertionError(f"v4 {protocol} {campaign}: các đợt không cùng tập Leiden seed. DỪNG.")
    units = part.groupby("episode", as_index=False).agg(g=("g", "mean"), g_null=("g_null_mean", "mean"), n_io=("n_io", "first"), n_ctrl=("n_ctrl", "first"))
    return units, seeds.iloc[0]


def triv_units(frame):
    """frame: episode, f1, floor, n_io, n_ctrl; thêm G và G_null của điểm số."""
    if not np.allclose(frame["floor"], [f1_floor(a, b) for a, b in zip(frame["n_io"], frame["n_ctrl"])], rtol=0, atol=NOISE):
        raise AssertionError("Mức sàn của TRIV khác mức sàn tính từ n_io, n_ctrl. DỪNG.")
    return frame.assign(g=normalized_gain(frame["f1"], frame["floor"]), g_null=[null_gain_of_score(int(a), int(b)) for a, b in zip(frame["n_io"], frame["n_ctrl"])])


def v4_cell(refs, protocol, campaign):
    b1, seeds = b1_v4_units(protocol, campaign)
    pick = refs["picks"][(protocol, campaign, "v4")]
    triv = sb.triv_v4(refs, protocol, campaign, pick).merge(b1[["episode", "n_io", "n_ctrl"]], on="episode", how="outer", validate="one_to_one")
    return b1, triv_units(triv), seeds, pick


def w1_cell(refs, null, day, protocol, campaign):
    keys = ["episode", "day"]
    part = null.loc[null["protocol"].eq(protocol) & null["campaign"].eq(campaign) & null["method"].eq("B1_chuan")]
    b1 = part.groupby(keys, as_index=False).agg(g=("g_observed", "mean"), g_null=("g_null_mean", "mean"))
    score, direction = sb.ref_w1_choice(refs, protocol, campaign)
    rows = day.loc[day["protocol"].eq(protocol) & day["campaign"].eq(campaign) & day["method"].eq(f"TRIV_{score}") & day["direction"].eq(direction)]
    triv = triv_units(rows[[*keys, "f1_mean20", "floor", "n_io", "n_ctrl"]].rename(columns={"f1_mean20": "f1"}))
    if set(map(tuple, b1[keys].to_numpy())) != set(map(tuple, triv[keys].to_numpy())) or triv.duplicated(keys).any():
        raise AssertionError(f"W1 {protocol} {campaign}: ngày hợp lệ của B1 và TRIV khác nhau. DỪNG.")
    return b1, triv, tuple(sorted(part["leiden_seed"].unique())), (score, direction)


def norm_row(b1_units, triv, seeds, pick, rule, zero_tol, **cell):
    b1, tr = episode_stats(b1_units), episode_stats(triv)
    if not b1.index.equals(tr.index):
        raise AssertionError(f"Tập đợt của B1 và TRIV khác nhau ở {cell}. DỪNG.")
    snap = lambda x: x.where(x.abs() >= NOISE, 0.0)  # noqa: E731
    row = dict(cell, n=len(b1), leiden_seeds=";".join(map(str, seeds)), triv_choice="/".join(pick))
    row.update({f"{name}_{side}": float(table[name].mean()) for name in ("ceiling", *STATS) for side, table in (("b1", b1), ("triv", tr))})
    for stat in STATS:
        diff, own = snap(b1[stat] - tr[stat]), snap(b1[stat])
        d, o = read_rule(diff, rule), read_rule(own, rule)
        row.update({f"{stat}_diff": d["mean"], f"{stat}_lo": d["lo"], f"{stat}_hi": d["hi"], f"{stat}_reading": d["verdict"], f"{stat}_p": d["p_sign_flip"], f"{stat}_p_min": sign_flip_row(diff, zero_tol)["p_min"]})
        row.update({f"b1_{stat}_vs0_{a}": o[b] for a, b in (("lo", "lo"), ("hi", "hi"), ("reading", "verdict"), ("p", "p_sign_flip"))})
    return row


def normalized_table(refs, cfg, qcfg, ncfg):
    null = load_null_real(ROOT / SOURCES["w1_null"], qcfg, load_w1_config()["methods"]["leiden_seeds"])
    day = pd.read_csv(ROOT / SOURCES["w1_day"], dtype={"day": str}, low_memory=False)
    day = day.loc[day["mark"].eq("tau_end") & day["eligible"].astype(str).eq("True")]
    rows = []
    for mode in run_b2.MODES:
        for protocol in run_b2.PROTOCOLS:
            for campaign in cfg["campaigns_main"]:
                parts = v4_cell(refs, protocol, campaign) if mode == "v4" else w1_cell(refs, null, day, protocol, campaign)
                rows.append(norm_row(*parts, qcfg, ncfg["zero_tol"], mode=mode, protocol=protocol, campaign=campaign))
    table = pd.DataFrame(rows)
    for name in [*STATS, *[f"b1_{stat}_vs0" for stat in STATS]]:
        done = add_holm(table[["mode", f"{name}_p"]], ["mode"], p_col=f"{name}_p")
        table[f"{name}_p_holm"], table["holm_m"] = done["p_holm"], done["holm_m"]
    return table[NORM_COLUMNS]


# --- Chạy ---
def build(strict=True):
    cfg, qcfg, ncfg = sb.load_cfgs()
    refs = sb.load_refs(strict)
    sb.gate_b1_triv(refs, cfg)  # B1 − TRIV tái lập bảng đã commit trước khi tính số mới
    return b1_vs_nofilter(refs, cfg, ncfg), normalized_table(refs, cfg, qcfg, ncfg), refs["inputs"]


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục ghi (mặc định p1_extra_output_dir của configs/paths.json).")
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    files = [ROOT / path for path in SOURCES.values()]
    before = sha256_files(files)
    table1, table2, inputs = build(strict=not args.output_dir)
    extra = [path for path in inputs if path not in files]
    after = sha256_files(files)
    if after != before or len(table1) != 12 or len(table2) != 12:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy hoặc không đủ 12 ô. DỪNG.")
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS["p1_extra_output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(table1, out_dir / OUT_B1)
    write_csv(table2, out_dir / OUT_NORM)
    payload = dict(task="P1-extra", n_perm=N_PERM, perm_seed=PERM_SEED, noise_tol=NOISE, added_after_results=True, sources_sha256_before=before, sources_sha256_after=after, other_inputs_sha256=sha256_files(extra), outputs=[OUT_B1, OUT_NORM])
    write_run_json(out_dir / OUT_RUN, "p1_extra", payload, argparse.Namespace(), {}, started, experiment="P1-extra")
    print(table1[["mode", "protocol", "campaign", "n", "mean_d", "lo", "hi", "p_holm", "verdict"]].round(3).to_string(index=False))
    print(table2[["mode", "protocol", "campaign", "g_exc_diff", "g_exc_reading", "g_norm_diff", "g_norm_p_holm", "g_norm_reading"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
