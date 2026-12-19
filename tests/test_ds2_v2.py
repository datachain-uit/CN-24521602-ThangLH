"""Test T13 (DS2-v2): tất định, v1 không đổi, ngụy trang, mô phỏng 3, bất biến chế độ seckin, nâng hành động, mốc q (S1), U2 với thời gian giây (S2), S3 nhanh."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from scripts import run_t13
from scripts.run_t13 import START, T13_COLUMNS, campaign_name, events_p1, events_seconds, load_config, make_marks, prepare_stream, read_done_keys, run_mode, seconds_stream, triv_rows_with_auc, world_jobs, scores_seconds
from src.eval.seckin_protocol import EpisodeRules, make_checkpoints
from src.eval.t7_checkpoints import checkpoint_pairs, observe
from src.simulation.synthetic import SimulationConfig, generate_authentic_events, generate_simulation1_dataset, generate_simulation1_events, generate_simulation2_dataset, generate_simulation3_dataset
from src.simulation.synthetic_v2 import DAY_S, SIM3_GROUPS, SIM3_WINDOW_SIZES, assign_simulation3_users_v2, coordinated_events, make_modes, make_world, replace_background, table2_datasets, to_posts, world_background

CFG = load_config()
SEEDS = CFG["data_seeds"][:4]
# sha256 của CSV xuống dòng LF, mã hóa UTF-8, nên không phụ thuộc nền tảng. Hash cũ là bản CRLF (Windows) của cùng dữ liệu: 1 = c359a15e79e77f6a7804cbad00093e248521efdc30f05f4ea8bbc0a07a16fde0, 2 = 100283366654ae05d133eb50f2e34ea6647aae733981f7b2e20b81881cba0fcc, 3 = 14415852fe1df37462ca682d21a17d7d8024eb625adc0745796cf9059fd004bf
V1_HASHES = {1: "9cd5830f9b77e36ad5a613ed236a588cc61422b2158acea0aa36f4ab847ae1a3", 2: "04b3e7141fb1fec9305f96e668d576e3a566f4c686a922e49a45d6c15164bef9", 3: "1870a6c80aaa0edaf2d91c93d89e7695a5110c30acf5e84c2d2c4764cb42962a"}
V1_HASH_SIM1_CRLF = "c359a15e79e77f6a7804cbad00093e248521efdc30f05f4ea8bbc0a07a16fde0"
SMALL = dict(CFG["world"], n_normal=80, mean_actions_per_day=3.0)


def coord_times(world):
    return START + pd.to_timedelta(world.loc[world["is_coord_action"], "t"].to_numpy(np.int64), unit="s")


def t0_of(meta):
    return START + pd.Timedelta(seconds=int(meta["t0"]))


@pytest.fixture(scope="module")
def jobs():
    """Thế giới chính (shape 2, mean 8) cho 4 seed × 3 kịch bản có phối hợp (sim0 có test riêng)."""
    return {(seed, sim): world_jobs(seed, sim, CFG["world"]["gamma_shape"], CFG["world"], CFG) for seed in SEEDS for sim in (1, 2, 3)}


# --- Tất định và v1 ---
def test_v1_khong_doi_so_hash_mau_co_dinh():
    config = SimulationConfig(seed=20261108)
    for sim, generator in {1: generate_simulation1_dataset, 2: generate_simulation2_dataset, 3: generate_simulation3_dataset}.items():
        assert hashlib.sha256(generator(config).to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest() == V1_HASHES[sim]


def test_v1_hash_cu_la_ban_crlf_cua_cung_du_lieu():
    """Hash cũ (Windows) và hash LF tính từ cùng một CSV, chỉ khác ký tự xuống dòng: v1 không đổi."""
    text = generate_simulation1_dataset(SimulationConfig(seed=20261108)).to_csv(index=False, lineterminator="\r\n")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == V1_HASH_SIM1_CRLF
    assert hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest() == V1_HASHES[1]


def test_cung_seed_cung_du_lieu():
    a, meta_a = make_world(SEEDS[0], 2, 2.0, CFG["world"])
    b, meta_b = make_world(SEEDS[0], 2, 2.0, CFG["world"])
    assert_frame_equal(a, b)
    assert meta_a == meta_b
    modes_a, modes_b = make_modes(a, meta_a, CFG["modes"], CFG["ctrl_cap_per_day"], CFG["clean_sample_from"]), make_modes(b, meta_b, CFG["modes"], CFG["ctrl_cap_per_day"], CFG["clean_sample_from"])
    for mode in CFG["modes"]:
        assert_frame_equal(to_posts(modes_a[mode][0]), to_posts(modes_b[mode][0]))
    for variant in CFG["table2"]["variants"]:
        first, second = table2_datasets(SEEDS[0], variant, CFG["table2"]), table2_datasets(SEEDS[0], variant, CFG["table2"])
        for sim in (1, 2, 3):
            assert_frame_equal(first[0][sim], second[0][sim])
    c, _ = make_world(SEEDS[1], 2, 2.0, CFG["world"])
    assert not a[["accountid", "t"]].equals(c[["accountid", "t"]])


def test_bang2_khong_nguy_trang_giu_nen_va_mo_phong_1_2_cua_v1():
    datasets, _ = table2_datasets(SEEDS[0], "no_camouflage", CFG["table2"])
    config = SimulationConfig(seed=SEEDS[0])
    assert_frame_equal(datasets[1], generate_simulation1_dataset(config))
    assert_frame_equal(datasets[2], generate_simulation2_dataset(config))
    authentic = generate_authentic_events(config)
    assert_frame_equal(datasets[3].loc[~datasets[3]["is_inauthentic"]].sort_values(["timestamp", "user_id"]).reset_index(drop=True), authentic.sort_values(["timestamp", "user_id"]).reset_index(drop=True))
    assert_frame_equal(coordinated_events(1, config), generate_simulation1_events(config))


# --- Ngụy trang ---
def test_nguy_trang_moi_tai_khoan_co_nen_ca_7_ngay_va_cung_phan_phoi(jobs):
    for (seed, sim), (world, meta, _) in jobs.items():
        io = world.loc[world["label"].eq(1)]
        assert io["day"].nunique() == CFG["world"]["days"]
        assert io.loc[~io["is_coord_action"], "day"].nunique() >= CFG["world"]["days"] - 1
        assert world["day"].between(0, CFG["world"]["days"] - 1).all()
        assert world["t"].dtype == np.int64


def test_clean_auc_khoi_luong_va_xuat_hien_dau_tien_xap_xi_0_5(jobs):
    values = {"actions_per_active_day": [], "first_seen": []}
    for (seed, sim), (world, meta, modes) in jobs.items():
        stream = seconds_stream(modes["clean"][2]["stream"])
        marks = make_marks(stream, coord_times(world), t0_of(meta), CFG["marks"], False)
        mark = marks.loc[marks["q"].eq(CFG["marks"]["q_main"])].iloc[0]
        _, current = observe(stream, mark["tau"], mark["episode"])
        rows = {row["method"]: row for row in triv_rows_with_auc(current, scores_seconds, CFG["triv_tiebreak_seed"])}
        for score in values:
            values[score].append(rows[f"TRIV_{score}_low"]["auc"])
    for score, aucs in values.items():
        assert 0.35 <= np.mean(aucs) <= 0.65, (score, aucs)


# --- Mô phỏng 3 ---
def test_mo_phong_3_dung_hai_nhom_luan_phien():
    assert set(SIM3_GROUPS[0]).isdisjoint(SIM3_GROUPS[1]) and all(len(group) == 3 for group in SIM3_GROUPS)
    for seed in SEEDS:
        events = assign_simulation3_users_v2(SimulationConfig(seed=seed))
        assert events["timestamp"].is_monotonic_increasing
        active = [set(part["user_id"]) for _, part in events.groupby("window", sort=True)]
        assert len(active) == len(SIM3_WINDOW_SIZES) == 4
        for window, users in enumerate(active):
            assert users == set(SIM3_GROUPS[window % 2])
        assert events.groupby("window").size().tolist() == list(SIM3_WINDOW_SIZES)
        bounds = events.groupby("window")["timestamp"].agg(["min", "max"])
        assert (bounds["min"].iloc[1:].to_numpy() > bounds["max"].iloc[:-1].to_numpy()).all()


# --- Nâng hành động khi thiếu nền ---
@pytest.mark.parametrize("shape", [0.5, 2.0])
def test_nang_chi_o_tai_khoan_ngay_co_hanh_dong_phoi_hop_va_tong_bang_max(shape):
    for seed in SEEDS:
        background = world_background(seed, shape, CFG["world"])
        before = background.groupby(["account", "day"]).size()
        for sim in CFG["scenarios"]:
            events = coordinated_events(sim, SimulationConfig(seed=seed))
            t = np.rint(events["timestamp"].to_numpy(dtype=float) * 60).astype(np.int64)
            coord = pd.DataFrame({"account": events["user_id"].str[-2:].astype(int).to_numpy(), "day": t // DAY_S, "t": t, "action": "hashtag", "content": "x", "is_coord_action": True})
            merged, stats = replace_background(background, coord, np.random.default_rng(seed))
            need = coord.groupby(["account", "day"]).size()
            after = merged.groupby(["account", "day"]).size()
            cells = before.index.union(after.index)
            before_all, after_all = before.reindex(cells, fill_value=0), after.reindex(cells, fill_value=0)
            changed = cells[after_all.to_numpy() != before_all.to_numpy()]
            # (a) chỉ tài khoản–ngày có hành động phối hợp mới có thể bị nâng; ngày khác giữ nguyên tổng.
            assert set(changed) <= set(need.index)
            assert (after_all.drop(need.index, errors="ignore") == before_all.drop(need.index, errors="ignore")).all()
            # (b) tổng mỗi tài khoản–ngày có phối hợp = max(tổng rút trước, số hành động phối hợp).
            expected = np.maximum(before_all.reindex(need.index).to_numpy(), need.to_numpy())
            assert (after_all.reindex(need.index).to_numpy() == expected).all()
            assert stats["raised_account_days"] == int((need.to_numpy() > before_all.reindex(need.index).to_numpy()).sum())
            assert stats["added_actions"] == int(np.maximum(need.to_numpy() - before_all.reindex(need.index).to_numpy(), 0).sum())


def test_metadata_ghi_ba_ty_le_nang(jobs):
    for (_, _), (_, meta, _) in jobs.items():
        for key in ("raised_share_coord_days", "raised_share_all_coord_days", "added_action_share"):
            assert 0.0 <= meta[key] <= 1.0
    _, metas = table2_datasets(SEEDS[0], "camouflage", CFG["table2"])
    assert {"raised_share_coord_days", "raised_share_all_coord_days", "added_action_share"} <= set(metas.columns)


# --- Bất biến của chế độ seckin ---
@pytest.mark.parametrize("mode", ["seckin_h0", "seckin_h10", "seckin_u0", "sampling_only"])
def test_bat_bien_che_do_seckin(jobs, mode):
    offset, cap = CFG["modes"][mode]["ctrl_offset"], CFG["ctrl_cap_per_day"]
    for (seed, sim), (world, meta, modes) in jobs.items():
        posts = modes[mode][0]
        io, ctrl = posts.loc[~posts["is_control"]], posts.loc[posts["is_control"]]
        io_days = (io["t"] // DAY_S).value_counts().index
        per_day = pd.DataFrame({"io": io.groupby(io["t"] // DAY_S)["accountid"].nunique(), "ctrl": ctrl.groupby(ctrl["t"] // DAY_S)["accountid"].nunique()}).fillna(0)
        # control − IO = ctrl_offset ở 100% số ngày có IO; không có control ở ngày không có IO.
        assert (per_day.loc[io_days, "ctrl"] - per_day.loc[io_days, "io"]).eq(offset).all()
        assert set(ctrl["t"] // DAY_S) <= set(io_days)
        assert ctrl.groupby(["accountid", ctrl["t"] // DAY_S]).size().max() <= cap
        if CFG["modes"][mode]["round_io"]:
            assert io["t"].mod(60).eq(0).all() and io["post_time"].dt.second.eq(0).all()
        else:
            assert_frame_equal(io[["accountid", "t"]].reset_index(drop=True), world.loc[world["label"].eq(1), ["accountid", "t"]].reset_index(drop=True))
        assert ctrl["t"].mod(60).ne(0).any()
        source = world.set_index(["accountid", "t", "content"]).index
        assert ctrl.set_index(["accountid", "t", "content"]).index.isin(source).all()


def test_control_giu_100_hanh_dong_dau_cua_ngay():
    world, meta = make_world(SEEDS[0], 1, 2.0, dict(CFG["world"], mean_actions_per_day=150.0, n_normal=60))
    posts = make_modes(world, meta, CFG["modes"], CFG["ctrl_cap_per_day"], CFG["clean_sample_from"])["seckin_h0"][0]
    ctrl = posts.loc[posts["label"].eq(0)].assign(day=lambda f: f["t"] // DAY_S)
    full = world.loc[world["label"].eq(0)].merge(ctrl[["accountid", "day"]].drop_duplicates(), on=["accountid", "day"])
    first = full.sort_values(["t", "accountid"], kind="stable").groupby(["accountid", "day"]).head(100)
    assert ctrl.groupby(["accountid", "day"]).size().max() == 100
    assert set(map(tuple, ctrl[["accountid", "t", "content"]].to_numpy())) == set(map(tuple, first[["accountid", "t", "content"]].to_numpy()))


def test_clean_cung_kich_thuoc_voi_so_control_duy_nhat_cua_seckin(jobs):
    for (_, _), (_, _, modes) in jobs.items():
        n = modes["seckin_h0"][1]["n_ctrl_unique"]
        for mode in ("clean", "rounding_only"):
            assert modes[mode][0].loc[modes[mode][0]["is_control"], "accountid"].nunique() == n


def test_clean_va_rounding_only_trung_nhau_sau_p1(jobs):
    for (_, _), (_, _, modes) in jobs.items():
        clean, rounding = (modes[mode][2]["frame"][["accountid", "t_min", "day", "action", "content", "is_control"]].sort_values(["t_min", "accountid", "content"], kind="stable").reset_index(drop=True) for mode in ("clean", "rounding_only"))
        assert_frame_equal(clean, rounding)
        assert not modes["clean"][0]["post_time"].equals(modes["rounding_only"][0]["post_time"])


# --- Mốc (S1) ---
@pytest.mark.parametrize("p1", ["off", "on"])
def test_tau_q_sau_t0_va_tang_dan(jobs, p1):
    for (_, _), (world, meta, modes) in jobs.items():
        t0 = t0_of(meta)
        for mode in ("clean", "seckin_h0"):
            stream = modes[mode][2]["stream"] if p1 == "on" else seconds_stream(modes[mode][2]["stream"])
            marks = make_marks(stream, coord_times(world), t0, CFG["marks"], p1 == "on")
            q = marks.loc[marks["checkpoint_type"].eq("q")].sort_values("q")
            assert len(q) == len(CFG["marks"]["q_values"])
            assert (q["tau"] >= (t0.floor("min") if p1 == "on" else t0)).all()
            assert q["tau"].is_monotonic_increasing
            assert (q.loc[q["q"].eq(1.0), "tau"] == (coord_times(world).max().floor("min") if p1 == "on" else coord_times(world).max())).all()
            pre = marks.loc[marks["checkpoint_type"].eq("pre_t0")]
            assert (pre["tau"] < t0).all() and (pre["tau_rel_t0"] < 0).all()


def test_tau_q_dem_hanh_dong_phoi_hop_khong_dem_nen(jobs):
    (world, meta, modes) = jobs[(SEEDS[0], 1)]
    times = coord_times(world).sort_values()
    for q in CFG["marks"]["q_values"]:
        assert run_t13.q_tau(times, q) == times[int(np.ceil(q * len(times))) - 1]


def test_moc_ngay_trung_make_checkpoints(jobs):
    rules = EpisodeRules(min_accounts=CFG["marks"]["min_accounts"])
    for (_, _), (world, meta, modes) in jobs.items():
        prepared = modes["seckin_h0"][2]
        assert not prepared["fallback"]
        ours = make_marks(prepared["stream"], coord_times(world), t0_of(meta), CFG["marks"], True)
        theirs = make_checkpoints(prepared["stream"], prepared["episodes"], rules)
        assert sorted(ours.loc[ours["checkpoint_type"].eq("day"), "tau"]) == sorted(theirs.loc[theirs["checkpoint_type"].eq("day"), "tau"])


# --- U2 với thời gian giây (S2) ---
def tiny_posts(rows):
    frame = pd.DataFrame([dict(accountid=user, t=seconds, action="retweet", content=content, label=label, is_coord_action=False, day=seconds // DAY_S) for user, seconds, content, label in rows])
    return to_posts(frame)


def test_u2_giay_hanh_dong_10_05_30_khong_nam_trong_d_10_05_00():
    base = 10 * 3600 + 5 * 60
    rows = [(f"i{k}", base - 120 + k, "p", 1) for k in range(5)] + [(f"c{k}", base - 60 + k, "p", 0) for k in range(5)] + [("i0", base, "p", 1), ("c0", base + 30, "p", 0)]
    prepared = prepare_stream(tiny_posts(rows), EpisodeRules(), 1)
    stream = seconds_stream(prepared["stream"])
    tau = START + pd.Timedelta(seconds=base)
    history, _ = observe(stream, tau, 1)
    assert history["t_min"].max() == tau
    assert not (history["accountid"].eq("c0") & history["post_time"].eq(tau + pd.Timedelta(seconds=30))).any()
    assert len(history) == len(stream) - 1
    checkpoint_pairs(events_seconds(history), ["retweet"], tau)
    with pytest.raises(AssertionError, match="U2"):
        checkpoint_pairs(events_seconds(stream), ["retweet"], tau)
    # Với P1 (làm tròn phút), cùng hành động rơi vào D(10:05:00): đây là lý do p1_methods = off cắt theo giây.
    assert prepared["stream"]["t_min"].le(tau).all()


def test_su_kien_p1_trung_build_events():
    world, meta, modes = world_jobs(SEEDS[0], 1, 2.0, SMALL, CFG)
    stream = modes["seckin_h0"][2]["stream"]
    ours = events_seconds(stream).assign(timestamp=lambda f: f["timestamp"].round().astype(np.int64))
    theirs = events_p1(CFG["layers"])(stream)
    key = ["user_id", "timestamp", "action_type", "content_id"]
    assert_frame_equal(ours[key].sort_values(key).reset_index(drop=True), theirs[key].astype({"timestamp": np.int64, "content_id": str}).sort_values(key).reset_index(drop=True), check_dtype=False)


def test_u2_pass_va_chay_tiep_tren_the_gioi_nho(tmp_path):
    world, meta, modes = world_jobs(SEEDS[0], 3, 2.0, SMALL, CFG)
    path = tmp_path / "t13.csv"
    for mode, p1 in (("clean", "off"), ("seckin_h0", "on")):
        job = dict(world=world, world_meta=meta, prepared=modes[mode][2], mode=mode, p1=p1, scenario="sim3", data_seed=SEEDS[0], shape=2.0, mean=SMALL["mean_actions_per_day"])
        done = read_done_keys(path)
        written = run_mode(job, CFG, path, done, [42], progress=lambda _: None)
        assert written > 0
        assert run_mode(job, CFG, path, read_done_keys(path), [42], progress=lambda _: None) == 0
    frame = pd.read_csv(path)
    assert list(frame.columns) == T13_COLUMNS
    assert not frame.duplicated(["campaign", "episode", "q", "tau", "method", "seed"]).any()
    assert frame["campaign"].iloc[0] == campaign_name("sim3", "clean", "off", 2.0, SMALL["mean_actions_per_day"], SEEDS[0])
    assert {"B0_K2", "B1_goc", "B1_chuan", "TRIV_best"} <= set(frame["method"])
    assert frame.loc[frame["method"].str.startswith("TRIV_") & frame["eligible"], "auc"].notna().all()
    assert frame.loc[frame["checkpoint_type"].eq("full_7d"), "method"].str.startswith("TRIV_").all()


# --- S3 nhanh ---
def test_s3a_nhanh_triv_best_khong_bang_1_truoc_q25(jobs):
    for (seed, sim), (world, meta, modes) in jobs.items():
        stream = seconds_stream(modes["clean"][2]["stream"])
        marks = make_marks(stream, coord_times(world), t0_of(meta), CFG["marks"], False)
        tau25 = marks.loc[marks["q"].eq(0.25), "tau"].iloc[0]
        for mark in marks.loc[marks["tau"].lt(tau25) & marks["eligible"]].to_dict("records"):
            _, current = observe(stream, mark["tau"], mark["episode"])
            best = next(row for row in triv_rows_with_auc(current, scores_seconds, CFG["triv_tiebreak_seed"]) if row["method"] == "TRIV_best")
            assert best["f1_star"] < 1.0, (seed, sim, mark["checkpoint_type"])


# --- summarize_t13: bảng kết quả giả có đáp án biết trước ---
from scripts import summarize_t13 as summ  # noqa: E402

FAKE_SEEDS = CFG["data_seeds"][:6]
# sim1: mọi tiêu chí đạt. sim2: H1 (seckin 0,6), S3b (G trước t0 cao), S3c (B1 = TRIV_LOCO) không đạt. sim3: S3a không đạt (AUC khối lượng clean 0,9), kéo H1 không đạt.
FAKE = {"sim1": dict(clean=0.5, seckin=0.9, b1_pre=None, b1_q1=1.0), "sim2": dict(clean=0.5, seckin=0.6, b1_pre=0.9, b1_q1=0.5), "sim3": dict(clean=0.9, seckin=0.95, b1_pre=None, b1_q1=1.0)}
FAKE_MARKS = [("pre_t0", np.nan, -1440.0), ("q", 0.10, 1.0), ("q", 0.25, 5.0), ("q", 1.0, 20.0), ("full_7d", np.nan, 9000.0)]


def fake_results():
    floor = 2 * 6 / (2 * 6 + 40)
    t0 = START + pd.Timedelta(days=1, hours=8)
    rows = []
    for scenario, spec in FAKE.items():
        for mode in ("clean", "seckin_h0"):
            for index, seed in enumerate(FAKE_SEEDS):
                jitter = 0.001 * index
                for kind, q, rel in FAKE_MARKS:
                    base = {column: np.nan for column in T13_COLUMNS}
                    base.update(campaign=campaign_name(scenario, mode, "off", 2.0, 8.0, seed), episode=1, q=q, tau=t0 + pd.Timedelta(minutes=rel), n_io=6, n_ctrl=40, eligible=True, ds_version="v2", scenario=scenario, config=scenario[3:], mode=mode, p1_methods="off", gamma_shape=2.0, world_mean=8.0, data_seed=seed, tau_rel_t0=rel, checkpoint_type=kind)
                    volume = spec[mode if mode == "clean" else "seckin"] + jitter
                    aucs = {"actions_per_active_day": volume, "first_seen": 0.5 + jitter, "zero_delta_repost": 0.5}
                    for score, auc in aucs.items():
                        rows.append(dict(base, method=f"TRIV_{score}_low", auc=auc, f1_star=0.5))
                        rows.append(dict(base, method=f"TRIV_{score}_high", auc=1 - auc, f1_star=0.4))
                    rows.append(dict(base, method="TRIV_best", f1_star=0.6, auc=0.5))
                    b1 = spec["b1_pre"] if kind == "pre_t0" and spec["b1_pre"] is not None else spec["b1_q1"] if kind == "q" and q == 1.0 else floor
                    for method, value in (("B0_K2", floor), ("B0_K3", floor), ("B1_chuan", b1), ("B1_goc", b1)):
                        rows.append(dict(base, method=method, seed=42, leiden_seed=42, f1_star=value + (jitter if method.startswith("B1") and value != floor else 0)))
    return pd.DataFrame([*rows, *fake_sim0_rows()])[T13_COLUMNS]


def fake_sim0_rows(clean=2 * 6 / (2 * 6 + 40), test=0.6, h0=0.7):
    """sim0, p1 = on, mốc day3 và day7: F1* của B1 theo mode cho trước (clean mặc định = sàn), B0 = sàn."""
    floor = 2 * 6 / (2 * 6 + 40)
    rows = []
    for mode, value in (("clean", clean), ("seckin_u0", test), ("seckin_h0", h0)):
        for index, seed in enumerate(FAKE_SEEDS):
            for day in (3, 7):
                base = {column: np.nan for column in T13_COLUMNS}
                base.update(campaign=campaign_name("sim0", mode, "on", 2.0, 8.0, seed), episode=1, tau=START + pd.Timedelta(days=day, minutes=-1), n_io=6, n_ctrl=40, eligible=True, ds_version="v2", scenario="sim0", config="0", mode=mode, p1_methods="on", gamma_shape=2.0, world_mean=8.0, data_seed=seed, checkpoint_type="day", seed=42, leiden_seed=42, n_clusters_ge2=4)
                rows += [dict(base, method=method, f1_star=f1) for method, f1 in (("B0_K2", floor), ("B0_K3", floor), ("B1_chuan", value + 0.001 * index), ("B1_goc", value + 0.001 * index))]
    return rows


def fake_meta():
    """t13_meta giả: một dòng mỗi kịch bản × mode × seed có trong fake_results, đủ cột cơ chế."""
    pairs = fake_results()[["scenario", "mode", "data_seed"]].drop_duplicates()
    return pd.DataFrame([dict(world="modes", gamma_shape=2.0, world_mean=8.0, raised_share_coord_days=0.1, raised_share_all_coord_days=0.01, added_action_share=0.001, fill_share=np.nan, dz_io_before_p1=0.0, n_coord_actions=18, io_active_days_mean=7.0, ctrl_active_days_mean=1.0, ctrl_one_day_share=1.0, io_actions_per_active_day_median=8.0, ctrl_actions_per_active_day_median=7.0, n_ctrl_unique=40, **row) for row in pairs.to_dict("records")])


def fake_cfg():
    return dict(CFG, data_seeds=FAKE_SEEDS)


def test_summarize_tieu_chi_dap_an_biet_truoc():
    cfg = fake_cfg()
    frame = summ.prepare_results(fake_results(), cfg, FAKE_SEEDS)
    result = summ.evaluate_criteria(frame, cfg, len(FAKE_SEEDS))["world_mean=8"]
    assert {s: r["passed"] for s, r in result["S3a"].items()} == {"sim1": True, "sim2": True, "sim3": False}
    assert result["S3a"]["sim3"]["volume_passed"] is False
    assert {s: r["passed"] for s, r in result["S3b"].items()} == {"sim1": True, "sim2": False, "sim3": True}
    assert set(result["S3b"]["sim1"]["by_mark"]) == {"pre1440m"}
    assert "seckin_h0" in result["S3b"]["sim1"]["descriptive"] and "passed" not in result["S3b"]["sim1"]["descriptive"]["seckin_h0"]["pre1440m"]
    assert result["S3c"]["sim1"]["passed"] is True and result["S3c"]["sim1"]["main"]["verdict"] == "vượt"
    assert result["S3c"]["sim2"]["passed"] is False
    assert result["S3c"]["sim3"]["passed"] is None
    assert {s: r["main"]["passed"] for s, r in result["H1"]["by_scenario"].items()} == {"sim1": True, "sim2": False, "sim3": False}
    assert result["H1"]["aggregate"] == "ủng hộ một phần"
    assert result["fallback"]["s3a_volume_failed"] is True and result["fallback"]["eligible_to_trigger"] is True
    assert summ.evaluate_criteria(frame, cfg, len(FAKE_SEEDS) - 1)["world_mean=8"]["fallback"]["eligible_to_trigger"] is False
    h1 = result["H1"]["by_scenario"]["sim1"]["main"]
    assert h1["seckin_auc_min"] == CFG["criteria"]["h1"]["seckin_auc_min"] and h1["ci"][0] > 0


def test_summarize_h1_ung_ho_va_khong_ung_ho():
    cfg = fake_cfg()
    results = fake_results()
    for target, label in ((0.9, "ủng hộ"), (0.5, "không ủng hộ")):
        changed = results.copy()
        vol = changed["method"].eq("TRIV_actions_per_active_day_low")
        changed.loc[vol & changed["mode"].eq("clean"), "auc"] = 0.5
        changed.loc[vol & changed["mode"].eq("seckin_h0"), "auc"] = target + 0.001 * changed.loc[vol & changed["mode"].eq("seckin_h0"), "data_seed"].rank(method="dense")
        frame = summ.prepare_results(changed, cfg, FAKE_SEEDS)
        assert summ.h1(summ.scope(frame, cfg, 8.0), cfg, ["sim1", "sim2", "sim3"])["aggregate"] == label


def test_summarize_bao_loi_thieu_cot_va_thieu_seed():
    results = fake_results()
    with pytest.raises(ValueError, match="thiếu cột"):
        summ.prepare_results(results.drop(columns=["auc"]), fake_cfg(), FAKE_SEEDS)
    dropped = results.loc[~(results["scenario"].eq("sim2") & results["mode"].eq("clean") & results["data_seed"].eq(FAKE_SEEDS[3]))]
    with pytest.raises(ValueError, match="thiếu seed"):
        summ.prepare_results(dropped, fake_cfg(), FAKE_SEEDS)
    frame = summ.prepare_results(results.loc[~results["mode"].eq("seckin_h0")], fake_cfg(), FAKE_SEEDS)
    with pytest.raises(ValueError, match="Thiếu dữ liệu H1"):
        summ.h1(summ.scope(frame, fake_cfg(), 8.0), fake_cfg(), ["sim1"])


def test_summarize_main_no_criteria_khong_ghi_criteria(tmp_path, monkeypatch):
    fake_results().to_csv(tmp_path / "t13_results.csv", index=False)
    pd.DataFrame([dict(variant="no_camouflage", data_seed=FAKE_SEEDS[0], community_seed=42, pipeline="student", configuration="3", f1_star=0.67, homogeneity=1.0, weighted_precision=1.0, nmi=0.5, pattern_ok=True)]).to_csv(tmp_path / "table2_v2.csv", index=False)
    fake_meta().to_csv(tmp_path / "t13_meta.csv", index=False)
    monkeypatch.setattr(summ, "load_config", fake_cfg)
    summ.main(["--input-dir", str(tmp_path), "--no-criteria"])
    assert not (tmp_path / "criteria.json").exists()
    assert {"table2_v2_vs_v1.csv", "auc_by_mode.csv", "models_by_mode_mark.csv", "paired_diffs.csv", "raised_shares.csv", "shape_sensitivity.csv", "leiden_check.csv"} <= {p.name for p in (tmp_path / "summary").iterdir()}
    summ.main(["--input-dir", str(tmp_path)])
    saved = json.loads((tmp_path / "criteria.json").read_text(encoding="utf-8"))
    assert saved["world_mean=8"]["H1"]["aggregate"] == "ủng hộ một phần"


# --- T13-v2 (Review-2026-11-28 §6.3): config, pattern_ok, sim0, active_days, phá hòa, H1(c) ---
def test_config_v2_da_chot():
    assert CFG["scenarios"] == [0, 1, 2, 3]
    assert CFG["runs"]["b1"] == [["clean", "on"], ["seckin_h0", "on"], ["seckin_u0", "on"], ["clean", "off"], ["seckin_h0", "off"], ["sampling_only", "off"], ["rounding_only", "off"]]
    assert CFG["runs"]["triv_only"] == [["seckin_h10", "off"], ["seckin_u0", "off"]]
    # Mọi chế độ có p1 = off ở shape chính: lưới bỏ qua shape chính nên runs phải phủ đủ.
    assert {mode for mode, p1 in [*CFG["runs"]["b1"], *CFG["runs"]["triv_only"]] if p1 == "off"} == set(CFG["modes"])
    expected = dict(scenario="sim0", mark="day7", p1_methods="on", method="B1_chuan", clean_mode="clean", test_mode="seckin_u0", report_modes=["seckin_h0"], report_marks=["day3"], clean_g_median_max=0.10, min_mean_diff=0.10, paired_ci_lo_gt=0.0)
    assert {key: value for key, value in CFG["criteria"]["h1c"].items() if key != "note"} == expected
    assert CFG["criteria"]["s3c_fail_rule"].startswith("sim1 và sim2 không đạt")
    assert CFG["criteria"]["scope"] == dict(p1_methods="off", leiden_seed=42, scenarios=["sim1", "sim2", "sim3"])
    assert CFG["criteria"]["s3a"]["triv_best_scores"] == ["first_seen", "actions_per_active_day", "zero_delta_repost"]
    assert CFG["tiebreak"]["permutation_seeds"] == list(range(20))
    assert CFG["deviations"] and CFG["seckin_control_check"]


def test_run_json_gop_qua_nhieu_lan_chay(tmp_path, monkeypatch):
    path, outputs = tmp_path / "run.json", dict(meta=tmp_path / "t13_meta.csv")
    git = dict(git_head="a", code_dirty=False, git_diff_sha256="", untracked_sha256={})
    monkeypatch.setattr(run_t13, "git_info", lambda: dict(git))

    def write(started, runtimes, *extra):
        run_t13.write_run_json(path, CFG, run_t13.parse_args(list(extra), CFG), runtimes, outputs, started)
        return json.loads(path.read_text(encoding="utf-8"))

    write("t1", {"modes": 5.0}, "--parts", "modes")
    write("t1", {"modes": 10.0}, "--parts", "modes")
    write("t2", {"modes": 3.0}, "--parts", "modes")
    write("t3", {"table2": 7.0}, "--parts", "table2")
    git.update(git_head="b", code_dirty=True)
    write("t4", {"grid": 2.0}, "--parts", "grid")
    git.update(git_head="a", code_dirty=False)
    saved = write("t5", {"modes": 1.0}, "--parts", "modes", "--world-mean", "fallback")
    assert saved["runtime_s_by_part"] == {"modes": 13.0, "table2": 7.0, "grid": 2.0, "modes_fallback": 1.0}
    assert [run["args"]["parts"] for run in saved["invocations"]] == [["modes"], ["modes"], ["table2"], ["grid"], ["modes"]]
    assert saved["code_dirty"] is True and saved["git_heads"] == ["a", "b"] and saved["started_utc"] == "t1"
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]


def test_pattern_ok_cau_hinh_3_can_dung_hai_cum_io():
    truth = {f"coord_{i:02d}" for i in range(6)}
    users = sorted(truth) + [f"auth_{i:02d}" for i in range(6)]
    auth = set(users) - truth
    groups = [set(SIM3_GROUPS[0]), set(SIM3_GROUPS[1])]
    cases = {"một cụm": ([truth, auth], False, 1), "hai cụm": ([*groups, auth], True, 2), "lẫn control": ([groups[0] | {"auth_00"}, groups[1], auth - {"auth_00"}], False, 2)}
    for name, (partition, expected, n_clusters) in cases.items():
        metrics = run_t13.evaluate(partition, truth, users)
        assert run_t13.pattern_ok("3", metrics, partition, truth, 1e-9) is expected, name
        assert run_t13.count_io_clusters(partition, truth) == n_clusters
    one, two = cases["một cụm"][0], cases["hai cụm"][0]
    assert run_t13.pattern_ok("1", run_t13.evaluate(one, truth, users), one, truth, 1e-9)
    assert not run_t13.pattern_ok("1", run_t13.evaluate(two, truth, users), two, truth, 1e-9)
    assert "n_io_clusters" in run_t13.TABLE2_COLUMNS


def test_sim0_la_the_gioi_nen_khong_co_phoi_hop():
    events = coordinated_events(0, SimulationConfig(seed=SEEDS[0]))
    assert events.empty and list(events.columns) == ["user_id", "timestamp", "action_type", "content_id", "is_inauthentic", "window"]
    background = world_background(SEEDS[0], 2.0, CFG["world"])
    world, meta = make_world(SEEDS[0], 0, 2.0, CFG["world"])
    assert meta["t0"] is None and meta["n_coord_actions"] == 0 and meta["scenario"] == "sim0"
    assert not world["is_coord_action"].any() and len(world) == len(background)
    assert world.loc[world["label"].eq(1), "accountid"].nunique() == CFG["world"]["n_coord"]
    assert all(np.isnan(meta[key]) for key in ("raised_share_coord_days", "raised_share_all_coord_days", "added_action_share"))
    cols = ["accountid", "t", "day", "action", "content"]
    for sim in (1, 2, 3):
        other, _ = make_world(SEEDS[0], sim, 2.0, CFG["world"])
        null_normal, sim_normal = (f.loc[f["label"].eq(0), cols].sort_values(cols).reset_index(drop=True) for f in (world, other))
        assert_frame_equal(null_normal, sim_normal)
    merged, stats = replace_background(background, background.iloc[:0], np.random.default_rng(0))
    assert_frame_equal(merged, background)
    assert set(stats.values()) == {0}


def test_sim0_chi_co_moc_ngay_va_chay_het(tmp_path):
    world, meta, modes = world_jobs(SEEDS[0], 0, 2.0, SMALL, CFG)
    path = tmp_path / "t13.csv"
    for mode, p1 in (("clean", "off"), ("seckin_u0", "on")):
        stream = modes[mode][2]["stream"] if p1 == "on" else seconds_stream(modes[mode][2]["stream"])
        marks = make_marks(stream, coord_times(world), None, CFG["marks"], p1 == "on")
        assert set(marks["checkpoint_type"]) == {"day"} and len(marks) == 3
        assert marks["tau_rel_t0"].isna().all() and not marks["pre_t0"].any()
        job = dict(world=world, world_meta=meta, prepared=modes[mode][2], mode=mode, p1=p1, scenario="sim0", data_seed=SEEDS[0], shape=2.0, mean=SMALL["mean_actions_per_day"])
        assert run_mode(job, CFG, path, read_done_keys(path), [42], progress=lambda _: None) > 0
        assert run_mode(job, CFG, path, read_done_keys(path), [42], progress=lambda _: None) == 0
        row = run_t13.meta_row(meta, mode, modes[mode][1], modes[mode][2], 3.0)
        assert set(row) == set(run_t13.META_COLUMNS) and row["t0"] == ""
    frame = pd.read_csv(path)
    assert set(frame["checkpoint_type"]) == {"day"} and frame["tau_rel_t0"].isna().all()
    assert {"TRIV_active_days_high", "TRIV_active_days_low", "TRIV_best", "B1_chuan"} <= set(frame["method"])
    triv = frame.loc[frame["method"].str.startswith("TRIV_") & frame["eligible"]]
    assert triv[["f1_star", "auc", "f1_seed42"]].notna().all().all()
    assert {summ.mark_id(r) for r in frame.to_dict("records")} == {"day1", "day3", "day7"}


def test_full_7d_bo_khi_trung_day7_va_nhan_khong_bi_ghi_de():
    last = 7 * DAY_S - 60
    rows = [(f"{side}{k}", day * DAY_S + 60 * k, "p", label) for day in range(7) for side, label in (("i", 1), ("c", 0)) for k in range(5)]
    t0 = START + pd.Timedelta(hours=1)
    times = pd.DatetimeIndex([t0, t0 + pd.Timedelta(minutes=5)])
    for extra, expected in (([("c0", last + 30, "p", 0)], False), ([("c0", last - 60, "p", 0)], True)):
        prepared = prepare_stream(tiny_posts(rows + extra), EpisodeRules(), 1)
        marks = make_marks(prepared["stream"], times, t0, dict(CFG["marks"], pre_t0_offsets_minutes=[60]), True)
        assert marks["checkpoint_type"].eq("full_7d").any() == expected
        assert marks["checkpoint_type"].eq("day").sum() == 3
        assert not marks.apply(run_t13.mark_key, axis=1).duplicated().any()


def test_mark_collisions_khop_make_marks_va_khong_bo_moc(jobs):
    table = run_t13.mark_collisions(CFG, SEEDS, CFG["world"]["mean_actions_per_day"])
    specs = [*CFG["runs"]["b1"], *CFG["runs"]["triv_only"]]
    assert len(table) == 3 * len(specs) and set(table["scenario"]) == {"sim1", "sim2", "sim3"}
    assert table["n_worlds"].eq(len(SEEDS)).all() and table["n_pairs"].eq(6 * len(SEEDS)).all()
    for (sim, mode, p1), row in zip([(sim, *spec) for sim in (1, 2, 3) for spec in specs], table.to_dict("records")):
        expected = []
        for seed in SEEDS:
            world, meta, modes = jobs[(seed, sim)]
            stream = modes[mode][2]["stream"] if p1 == "on" else seconds_stream(modes[mode][2]["stream"])
            q = make_marks(stream, coord_times(world), t0_of(meta), CFG["marks"], p1 == "on").loc[lambda f: f["checkpoint_type"].eq("q")]
            assert len(q) == len(CFG["marks"]["q_values"])
            counts = q["tau"].value_counts()
            expected.append(int((counts * (counts - 1) // 2).sum()))
        assert (row["scenario"], row["mode"], row["p1_methods"]) == (f"sim{sim}", mode, p1)
        assert row["n_pairs_collided"] == sum(expected) and row["n_worlds_with_collision"] == sum(map(bool, expected))
        assert sum(value for key, value in row.items() if key.startswith("pair_")) == sum(expected)


def test_mark_collisions_dem_dung_khi_trung_tau(monkeypatch):
    monkeypatch.setattr(run_t13, "q_schedule", lambda times, mcfg, p1_on: [(q, START if p1_on and q <= 0.25 else START + pd.Timedelta(minutes=q)) for q in mcfg["q_values"]])
    table = run_t13.mark_collisions(CFG, SEEDS[:1], CFG["world"]["mean_actions_per_day"])
    assert table.loc[table["p1_methods"].eq("on"), "n_pairs_collided"].eq(1).all() and table.loc[table["p1_methods"].eq("on"), "pair_0.10_0.25"].eq(1).all()
    assert table.loc[table["p1_methods"].eq("off"), "n_pairs_collided"].eq(0).all()


def test_full_7d_dropped_dem_theo_mode():
    results = fake_results()
    target = results["campaign"].eq(campaign_name("sim1", "clean", "off", 2.0, 8.0, FAKE_SEEDS[0])) & results["checkpoint_type"].eq("full_7d")
    table = summ.full_7d_dropped(summ.prepare_results(results.loc[~target], fake_cfg(), FAKE_SEEDS), fake_cfg()).set_index("mode")
    assert table.loc["clean", "n_full_7d_dropped"] == 1 and table.loc["seckin_h0", "n_full_7d_dropped"] == 0
    assert table["n_worlds"].eq(3 * len(FAKE_SEEDS)).all()


def test_baseline_scores_mac_dinh_khong_doi_va_extra_active_days(jobs):
    from src.eval.seckin_protocol import BASELINES, baseline_scores
    assert BASELINES == ("first_seen", "actions_per_active_day", "zero_delta_repost")
    current = jobs[(SEEDS[0], 1)][2]["seckin_h0"][2]["stream"]
    default, extra = baseline_scores(current), baseline_scores(current, extra_scores=("active_days",))
    assert list(default.columns) == list(BASELINES)
    assert_frame_equal(extra[list(BASELINES)], default)
    days = current.groupby("accountid")["day"].nunique()
    assert extra["active_days"].equals(days.rename("active_days"))
    assert scores_seconds(seconds_stream(current))["active_days"].equals(days.rename("active_days"))
    with pytest.raises(ValueError, match="extra_scores"):
        baseline_scores(current, extra_scores=("khac",))


def test_mechanism_khong_phu_thuoc_p1(jobs):
    for (_, _), (_, _, modes) in jobs.items():
        for mode in ("clean", "seckin_u0"):
            stream = modes[mode][2]["stream"]
            assert run_t13.mechanism_stats(stream) == run_t13.mechanism_stats(seconds_stream(stream))
    stats = run_t13.mechanism_stats(jobs[(SEEDS[0], 1)][2]["seckin_u0"][2]["stream"])
    assert stats["io_active_days_mean"] == 7.0 and stats["ctrl_one_day_share"] > 0.8


def test_pha_hoa_auc_giong_het_va_f1_mean20(jobs):
    from src.eval.presence import permutation_scores
    current = seconds_stream(jobs[(SEEDS[0], 1)][2]["clean"][2]["stream"])
    labels = ~current.groupby("accountid")["is_control"].first()
    scores = scores_seconds(current)
    seeds = CFG["tiebreak"]["permutation_seeds"]
    each = [permutation_scores(scores, labels, [seed]) for seed in seeds]
    assert all(frame["auc"].equals(each[0]["auc"]) for frame in each)
    rows = {row["method"]: row for row in triv_rows_with_auc(current, scores_seconds, seeds)}
    assert set(rows) == set(run_t13.TRIV_METHODS)
    for position, found in enumerate(each[0].to_dict("records")):
        row = rows[f"TRIV_{found['method']}_{found['direction']}"]
        assert row["f1_star"] == pytest.approx(np.mean([frame["f1_mean20"].iloc[position] for frame in each]), abs=1e-12)
        assert row["auc"] == found["auc"]
    assert rows["TRIV_best"]["f1_star"] == max(row["f1_star"] for name, row in rows.items() if name != "TRIV_best")


def test_pha_hoa_toan_bo_khong_phu_thuoc_thu_tu_id():
    from src.eval.presence import permutation_scores
    from src.eval.seckin_protocol import oracle_top_k
    seeds = CFG["tiebreak"]["permutation_seeds"]
    ids = [f"a{k:03d}" for k in range(46)]
    means, naive = [], []
    for io in (ids[:6], ids[-6:]):
        labels = pd.Series([account in io for account in ids], index=ids)
        tied = pd.DataFrame({"active_days": np.ones(46)}, index=ids)
        found = permutation_scores(tied, labels, seeds)
        assert found["auc"].eq(0.5).all()
        assert_frame_equal(found, permutation_scores(tied.iloc[::-1], labels.iloc[::-1], seeds))
        means.append(found["f1_mean20"].iloc[0])
        naive.append(oracle_top_k(tied["active_days"], labels)[0]["F1_star"])
    # Phá hòa theo ID cho 1,0 hoặc sàn tùy vị trí IO; trung bình 20 hoán vị chỉ còn dao động mẫu nhỏ.
    assert naive[0] == 1.0 and naive[1] < 0.3
    assert abs(means[0] - means[1]) < 0.1 and max(means) < 0.5


def triv_frame(active_days_f1):
    rows = []
    for seed in FAKE_SEEDS:
        for score, f1 in (("first_seen", 0.4), ("actions_per_active_day", 0.5), ("zero_delta_repost", 0.3), ("active_days", active_days_f1)):
            rows += [dict(data_seed=seed, eligible=True, method=f"TRIV_{score}_high", f1_star=f1 + 0.001 * (seed % 5)), dict(data_seed=seed, eligible=True, method=f"TRIV_{score}_low", f1_star=0.2)]
        rows.append(dict(data_seed=seed, eligible=True, method="TRIV_best", f1_star=1.0))
    return pd.DataFrame(rows)


def test_triv_loco_chon_tren_4_diem():
    picked, other = summ.triv_loco(triv_frame(0.9)), summ.triv_loco(triv_frame(0.1))
    for seed in FAKE_SEEDS:
        assert picked[seed] == pytest.approx(0.9 + 0.001 * (seed % 5))
        assert other[seed] == pytest.approx(0.5 + 0.001 * (seed % 5))


def test_s3a_triv_best_giu_3_diem_ban_4_diem_chi_mo_ta():
    results = fake_results()
    best = results["method"].eq("TRIV_best") & results["scenario"].eq("sim1") & results["mode"].eq("clean")
    results.loc[best, "f1_star"] = 1.0
    part = summ.scope(summ.prepare_results(results, fake_cfg(), FAKE_SEEDS), fake_cfg(), 8.0)
    found = summ.s3a(part, fake_cfg(), "sim1")
    assert found["passed"] is True and all(entry["passed"] for entry in found["triv_best_before_q"].values())
    assert set(found["triv_best_before_q"]) == set(found["triv_best_4_scores_descriptive"]) == {"pre1440m", "q0.10"}
    for entry in found["triv_best_4_scores_descriptive"].values():
        assert entry == dict(share_seeds_triv_best_1=1.0, n_seeds=len(FAKE_SEEDS))
    three = results["method"].eq("TRIV_first_seen_low") & results["scenario"].eq("sim1") & results["mode"].eq("clean")
    results.loc[three, "f1_star"] = 1.0
    part = summ.scope(summ.prepare_results(results, fake_cfg(), FAKE_SEEDS), fake_cfg(), 8.0)
    assert summ.s3a(part, fake_cfg(), "sim1")["passed"] is False


def h1c_of(**values):
    frame = summ.prepare_results(pd.DataFrame(fake_sim0_rows(**values))[T13_COLUMNS], fake_cfg(), FAKE_SEEDS)
    return summ.h1c(summ.scope(frame, fake_cfg(), 8.0, "on"), fake_cfg())


def test_h1c_dat_va_khong_dat_tung_kiem_tra():
    floor = 2 * 6 / (2 * 6 + 40)
    ok = h1c_of()
    assert ok["passed"] is True and ok["main"]["checks"] == dict(clean_g_median=True, paired_diff=True)
    assert ok["main"]["n_seeds_clean_median"] == ok["main"]["n_pairs"] == len(FAKE_SEEDS)
    assert ok["main"]["test_g_median"] == pytest.approx((0.6 + 0.0025 - floor) / (1 - floor))
    assert {(r["mode"], r["mark"]) for r in ok["report"]} == {("seckin_h0", "day7"), ("seckin_u0", "day3"), ("seckin_h0", "day3")}
    assert all("passed" not in r and "checks" not in r for r in ok["report"])
    bad_clean = h1c_of(clean=0.5, test=0.9)
    assert bad_clean["passed"] is False and bad_clean["main"]["checks"] == dict(clean_g_median=False, paired_diff=True)
    bad_diff = h1c_of(test=floor + 0.02)
    assert bad_diff["passed"] is False and bad_diff["main"]["checks"] == dict(clean_g_median=True, paired_diff=False)
    described = bad_clean["descriptive"]
    assert set(described) == {"clean", "seckin_u0"} and set(described["clean"]["refs"]) == {"B0_K2", "B0_K3"}
    assert described["clean"]["share_seeds_g_above_clean_max"] == 1.0 and described["clean"]["n_clusters_ge2"]["median"] == 4
    assert described["clean"]["refs"]["B0_K2"]["g"]["median"] == pytest.approx(0.0)
    assert {"median", "p10", "p90"} <= set(described["clean"]["g"])


def test_h1c_chi_ghep_seed_eligible_ca_hai_mode():
    rows = pd.DataFrame(fake_sim0_rows())[T13_COLUMNS]
    rows.loc[rows["mode"].eq("seckin_u0") & rows["data_seed"].eq(FAKE_SEEDS[0]), "eligible"] = False
    frame = summ.prepare_results(rows, fake_cfg(), FAKE_SEEDS)
    main = summ.h1c(summ.scope(frame, fake_cfg(), 8.0, "on"), fake_cfg())["main"]
    assert main["n_seeds_clean_median"] == len(FAKE_SEEDS) and main["n_pairs"] == main["n_seeds_test"] == len(FAKE_SEEDS) - 1


def test_thieu_sim0_chinh_thuc_bao_loi_chay_khoi_tra_null():
    results = fake_results()
    frame = summ.prepare_results(results.loc[results["scenario"].ne("sim0")], fake_cfg(), FAKE_SEEDS)
    with pytest.raises(summ.MissingH1cData, match="Thiếu dữ liệu H1c"):
        summ.evaluate_criteria(frame, fake_cfg(), len(FAKE_SEEDS))
    smoke = summ.evaluate_criteria(frame, fake_cfg(), len(FAKE_SEEDS) - 1)["world_mean=8"]["H1c"]
    assert smoke["passed"] is None and "sim0" in smoke["reason"]
    full = summ.evaluate_criteria(summ.prepare_results(results, fake_cfg(), FAKE_SEEDS), fake_cfg(), len(FAKE_SEEDS))["world_mean=8"]
    assert full["H1c"]["passed"] is True and set(full["S3a"]) == set(full["S3b"]) == {"sim1", "sim2", "sim3"}


def test_thieu_cot_meta_chinh_thuc_bao_loi_chay_khoi_bo_qua():
    frame, meta = summ.prepare_results(fake_results(), fake_cfg(), FAKE_SEEDS), fake_meta()
    table = summ.mechanism_summary(meta, frame, fake_cfg(), len(FAKE_SEEDS))
    assert not table.duplicated(["scenario", "mode", "p1_methods", "world_mean"]).any() and table["n_seeds"].eq(len(FAKE_SEEDS)).all()
    assert table["ctrl_active_days_mean_median"].eq(1.0).all() and {"n_coord_actions_p10", "fill_share_p90"} <= set(table.columns)
    missing = meta.drop(columns=["ctrl_one_day_share"])
    with pytest.raises(ValueError, match="thiếu cột cơ chế"):
        summ.mechanism_summary(missing, frame, fake_cfg(), len(FAKE_SEEDS))
    assert summ.mechanism_summary(missing, frame, fake_cfg(), len(FAKE_SEEDS) - 1) is None
    with pytest.raises(ValueError, match="thiếu dòng hoặc giá trị"):
        summ.mechanism_summary(meta.iloc[1:], frame, fake_cfg(), len(FAKE_SEEDS))


def test_s3c_fail_rule_chi_khi_ca_sim1_va_sim2_khong_dat():
    results = fake_results()
    evaluate = lambda data: summ.evaluate_criteria(summ.prepare_results(data, fake_cfg(), FAKE_SEEDS), fake_cfg(), len(FAKE_SEEDS))["world_mean=8"]
    one = evaluate(results)["S3c"]
    assert one["fail_rule_applied"] is False and "s3c_fail_rule" not in one
    changed = results.copy()
    changed.loc[changed["method"].eq("B1_chuan") & changed["scenario"].isin(["sim1", "sim2"]) & changed["q"].eq(1.0), "f1_star"] = 0.5
    both = evaluate(changed)
    assert both["S3c"]["fail_rule_applied"] is True and both["S3c"]["s3c_fail_rule"] == CFG["criteria"]["s3c_fail_rule"]
    assert both["fallback"]["rule"] == CFG["fallback_rule"] and both["fallback"] == evaluate(results)["fallback"]


def test_bang_b1_vai_tro_va_phan_ra():
    assert [summ.b1_role("on", "clean", CFG), summ.b1_role("off", "clean", CFG), summ.b1_role("off", "sampling_only", CFG)] == ["chính", "phụ", "phân rã"]
    results = fake_results()
    extra = results.loc[results["mode"].eq("seckin_h0") & results["scenario"].eq("sim1")].assign(mode="sampling_only")
    table = summ.paired_summary(summ.prepare_results(pd.concat([results, extra]), fake_cfg(), FAKE_SEEDS), fake_cfg())
    b1 = table.loc[table["metric"].eq("G_B1_chuan")]
    assert set(b1.loc[b1["scenario"].eq("sim0"), "role"]) == {"chính"} and set(b1.loc[b1["mode"].eq("sampling_only"), "role"]) == {"phân rã"}
    assert set(b1.loc[b1["mode"].eq("sampling_only"), "ref_mode"]) == {"clean", "seckin_h0"}
    assert set(b1.loc[b1["mode"].ne("sampling_only"), "ref_mode"]) == {"clean"}
