"""SIM-vol: mặc định của mã dùng chung không đổi so với 4df98ab, tỷ lệ hoạt động, control rút theo bài, lưới, cổng G7/G8, dòng đọc. Chỉ dùng data seed phát triển; không cần data/."""
import argparse
import copy
import re

import numpy as np
import pandas as pd
import pytest
from test_w1_ext import old_code

from scripts import run_sim_vol as rv, run_w1_sim as rs, summarize_gd2 as sg
from scripts.run_t13 import load_config as load_t13, world_jobs
from src.eval import w1_extras as wx
from src.eval.protocol_v3 import INCONCLUSIVE
from src.eval.volume_match import matched_stream
from src.eval.w1 import load_w1_config
from src.simulation import synthetic_v2 as sv

BASE = "4df98ab12dddf5b80e5e86e8c9ce9fcec7d00a7c"
CFG, W1, T13 = rv.load_cfg(), load_w1_config(), load_t13()
SEED = 1
READ = {row["id"]: row for row in CFG["readings"]["rows"]}


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    folder = tmp_path_factory.mktemp("old") / "scripts"
    folder.mkdir()
    return dict(sv=old_code("src/simulation/synthetic_v2.py", "synthetic_v2_4df98ab", folder, BASE), rs=old_code("scripts/run_w1_sim.py", "run_w1_sim_4df98ab", folder, BASE))


# 1. Mặc định trùng tuyệt đối bản ở 4df98ab
@pytest.mark.parametrize("shape", [0.5, 2.0])
def test_mac_dinh_daily_counts(old, shape):
    a, b = (module.daily_counts(500, 7, shape, 8.0, np.random.default_rng(SEED)) for module in (sv, old["sv"]))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("shape", [0.5, 2.0])
def test_mac_dinh_world_background(old, shape):
    pd.testing.assert_frame_equal(sv.world_background(SEED, shape, T13["world"]), old["sv"].world_background(SEED, shape, T13["world"]), check_exact=True)


@pytest.mark.parametrize("sim", [0, 1, 2, 3])
def test_mac_dinh_select_controls_va_make_modes(old, sim):
    world, meta = sv.make_world(SEED, sim, 2.0, T13["world"])
    world_old, meta_old = old["sv"].make_world(SEED, sim, 2.0, T13["world"])
    pd.testing.assert_frame_equal(world, world_old, check_exact=True)
    assert repr(meta) == repr(meta_old)
    for selection in ("uniform", "hashtag"):
        for offset in (0, 10):
            assert sv.select_controls(world, offset, selection, np.random.default_rng(SEED)) == old["sv"].select_controls(world, offset, selection, np.random.default_rng(SEED))
    a, b = (module.make_modes(world, meta, T13["modes"], T13["ctrl_cap_per_day"], T13["clean_sample_from"]) for module in (sv, old["sv"]))
    assert list(a) == list(b)
    for name in a:
        pd.testing.assert_frame_equal(a[name][0], b[name][0], check_exact=True)
        assert repr(a[name][1]) == repr(b[name][1])


@pytest.mark.parametrize("scenario,mode,day", [("sim0", "seckin_h0", 6), ("sim1", "seckin_u0", 1)])
def test_mac_dinh_run_unit(old, scenario, mode, day):
    wcfg = T13["world"]
    jobs = world_jobs(SEED, int(scenario[3:]), 2.0, wcfg, T13)[2]
    spec = ("x", scenario, mode, "on", day)
    a, b = (module.run_unit(spec, jobs, SEED, W1, T13, 8.0) for module in (rs, old["rs"]))
    for x, y in zip(a[:2], b[:2]):
        pd.testing.assert_frame_equal(pd.DataFrame(x).drop(columns="runtime_s", errors="ignore"), pd.DataFrame(y).drop(columns="runtime_s", errors="ignore"), check_exact=True)


# 2. Tỷ lệ hoạt động và số tài khoản nhãn IO
class RateRng:
    """rng giả: poisson trả đúng mức hoạt động, để đọc được mức của từng tài khoản."""

    def gamma(self, shape, scale, n):
        return np.arange(1.0, n + 1)

    def poisson(self, rates):
        return rates


def test_io_ratio_chi_nhan_tai_khoan_nhan_io():
    plain, scaled = sv.daily_counts(10, 3, 2.0, 8.0, RateRng()), sv.daily_counts(10, 3, 2.0, 8.0, RateRng(), 4, 0.25)
    assert np.array_equal(scaled[:4], plain[:4] * 0.25) and np.array_equal(scaled[4:], plain[4:])


def test_io_ratio_giam_hoat_dong_cua_io_trong_the_gioi():
    rate = lambda ratio, coord: np.mean([sv.world_background(seed, 2.0, dict(T13["world"], n_coord=20, io_activity_ratio=ratio))["account"].lt(20).eq(coord).sum() for seed in range(1, 6)])  # noqa: E731
    assert rate(0.25, True) / rate(1.0, True) == pytest.approx(0.25, abs=0.05)
    assert rate(0.25, False) / rate(1.0, False) == pytest.approx(1.0, abs=0.03)


def test_sim0_chay_voi_20_tai_khoan_nhan_io():
    world, meta = sv.make_world(SEED, 0, 2.0, dict(T13["world"], n_coord=20))
    assert world.loc[world["label"].eq(1), "accountid"].nunique() == 20 and meta["n_coord_actions"] == 0


@pytest.mark.parametrize("sim", [1, 2, 3])
def test_kich_ban_phoi_hop_can_dung_6_tai_khoan(sim):
    with pytest.raises(ValueError, match="6 tài khoản"):
        sv.make_world(SEED, sim, 2.0, dict(T13["world"], n_coord=20))


# 3. Control rút theo bài
def small_world(hits):
    """2 IO dùng hashtag h; tài khoản thường k có hits[k] bài dùng h và một bài khác."""
    rows = [("io0", "hashtag", "h", 1), ("io1", "hashtag", "h", 1)]
    for account, n in hits.items():
        rows += [(account, "hashtag", "h", 0)] * n + [(account, "mention", "m", 0)]
    return pd.DataFrame([dict(accountid=a, t=t, day=0, action=action, content=c, label=label, is_coord_action=False) for t, (a, action, c, label) in enumerate(rows)])


def test_hashtag_post_uu_tien_tai_khoan_nhieu_bai():
    world = small_world({"n0": 1, "n1": 1, "n2": 1, "n3": 9})
    picks = [sv.select_controls(world, 0, "hashtag_post", np.random.default_rng(seed)) for seed in range(400)]
    assert all(len(set(found[0][0])) == 2 and found[1:] == (0, 2) for found in picks)
    share = np.mean(["n3" in found[0][0] for found in picks])
    uniform = np.mean(["n3" in sv.select_controls(world, 0, "hashtag", np.random.default_rng(seed))[0][0] for seed in range(400)])
    expected = 1 - 3 / 12 * 2 / 11  # xác suất cả hai lượt đều không rút n3
    assert share == pytest.approx(expected, abs=0.03) and uniform == pytest.approx(0.5, abs=0.08)


@pytest.mark.parametrize("hits", [{"n0": 3, "n1": 0, "n2": 0}, {"n0": 0, "n1": 0, "n2": 0}])
def test_hashtag_post_thieu_ung_vien_thi_bo_sung(hits):
    n_match = sum(value > 0 for value in hits.values())
    picks, filled, needed = sv.select_controls(small_world(hits), 0, "hashtag_post", np.random.default_rng(SEED))
    assert len(set(picks[0])) == needed == 2 and filled == 2 - n_match and (not n_match or "n0" in picks[0])


# Lưới và một thế giới
def test_luoi_36_o_va_so_dong_du_kien():
    cells, expected, n_seeds = sg.vol_cells(CFG), CFG["expected_rows"], len(CFG["world"]["data_seeds"])
    assert len(cells) == 2 * expected["cells"] == 72 and len(rv.worlds(CFG)) * n_seeds == expected["worlds"]
    assert expected["units"] == 36 * n_seeds * 6 and expected["world"] == 36 * n_seeds
    assert expected["per_seed_if_all_valid"] == rv.ROWS_VALID * expected["units"] and expected["null_g_if_all_valid"] == rv.NULLS_VALID * expected["units"]
    assert {(w["scenario"], w["n_coord"], w["window_day_index"]) for w in rv.worlds(CFG)} == {("sim0", 20, 6), ("sim1", 6, 1), ("sim2", 6, 1)}


@pytest.fixture(scope="module")
def part(tmp_path_factory):
    """Một thư mục phần của hai data seed phát triển, một mode, hai seed lấy mẫu."""
    world = dict(rv.worlds(CFG)[6], modes=["vol_uniform"])
    assert SEED not in CFG["world"]["data_seeds"] and 2 not in CFG["world"]["data_seeds"]
    folder = tmp_path_factory.mktemp("vol") / "part"
    run = lambda seeds: rv.run_cell(folder, [world], seeds, CFG, W1, T13, dict(part="x", commit="c"), dict(machine="m"), [0, 1], progress=lambda _: None)  # noqa: E731
    return world, run([1, 2]), run


def test_mot_phan_du_don_vi_va_chay_tiep(part):
    world, store, run = part
    assert world["scenario"] == "sim1" and store.run["complete"] and store.run["gates"]["rows"]["passed"]
    per = store.read("per_seed")
    assert per.drop_duplicates(rv.UNIT_KEYS).groupby("protocol").size().to_dict() == {"W1": 2, "W1_VM": 4}
    assert set(per.loc[per["protocol"].eq("W1"), "sampling_seed"]) == {""} and per["episode"].eq(per["data_seed"]).all()
    assert store.read("world")[["raised_share_coord_days", "fill_share"]].ne("").all().all()
    before = store.path("per_seed").read_bytes()
    run([1, 2])
    assert store.path("per_seed").read_bytes() == before


def test_ghep_trong_run_unit_dung_ham_ghep_va_khoa_data_seed():
    t = rv.world_config(dict(rv.worlds(CFG)[6], modes=["vol_uniform"]), CFG, T13)
    stream = world_jobs(SEED, 1, 2.0, t["world"], t)[2]["vol_uniform"][2]["stream"]
    stream_d = stream.loc[stream["day"].eq(sv.START + pd.Timedelta(days=1))]
    seen = []
    rs.run_unit(("x", "sim1", "vol_uniform", "on", 1), world_jobs(SEED, 1, 2.0, t["world"], t)[2], SEED, W1, t, 8.0, day_match=lambda frame: seen.append(frame) or frame)
    pd.testing.assert_frame_equal(seen[0], stream_d)
    draws = [tuple(matched_stream(stream_d, 0, 5, extra).index) for extra in ((1,), (2,), (1,))]
    assert draws[0] == draws[2] != draws[1]


def test_mode_moi_trung_mode_cu_cua_t13():
    world, meta = sv.make_world(SEED, 1, 2.0, T13["world"])
    new = sv.make_modes(world, meta, CFG["modes"], T13["ctrl_cap_per_day"], CFG["clean_sample_from"])
    old_modes = sv.make_modes(world, meta, T13["modes"], T13["ctrl_cap_per_day"], T13["clean_sample_from"])
    for name, other in CFG["same_as"].items():
        pd.testing.assert_frame_equal(new[name][0], old_modes[other][0], check_exact=True)


# Cổng G7, G8
def test_cong_g7_g8_dung_so_don_vi_va_bat_duoc_lech():
    for name, spec in (("G7", CFG["gates"]["G7"]), ("G8", CFG["gates"]["G8"])):
        ref = rv.gate_reference(CFG, name)
        assert len(ref.drop_duplicates(rs.UNIT)) == spec["units"] and set(ref["mode"]) == set(CFG["same_as"])
        assert rv.gate_result(ref, ref, spec["units"], CFG)["passed"]
        assert not rv.gate_result(ref.iloc[:-1], ref, spec["units"], CFG)["passed"]
        wrong = ref.copy()
        row = wrong.index[wrong["beta_hashtag"].ne("")][0]
        wrong.loc[row, "beta_hashtag"] = str(float(wrong.loc[row, "beta_hashtag"]) + 1e-8)
        found = rv.gate_result(wrong, ref, spec["units"], CFG)
        assert not found["passed"] and found["failed"] == {"beta_hashtag": 1}


def test_run_tu_choi_khi_chua_co_cong(tmp_path):
    with pytest.raises(SystemExit, match="cổng G7 chưa đạt"):
        rv.require_gates(tmp_path, dict(commit="c"), CFG)


# Dòng đọc
def auc_table(values=None, short=()):
    """Bảng auc giả của 18 ô sim0: mặc định 0,5; values {(shape, tỷ lệ, mode): trung vị}; short: ô thiếu seed."""
    rows = []
    for cell in sg.vol_cells(CFG):
        if cell["scenario"] == "sim0" and cell["protocol"] == "W1":
            key = (cell["gamma_shape"], cell["io_ratio"], cell["mode"])
            rows.append(dict(cell, score="TRIV_actions_per_active_day_low", auc_median=(values or {}).get(key, 0.5), insufficient_seeds=key in short))
    return pd.DataFrame(rows)


def compare_stub():
    return pd.DataFrame([dict(cell, method="B1_chuan", leiden_seed=42, verdict="vượt") for cell in sg.vol_cells(CFG)])


@pytest.mark.parametrize("values,short,line", [
    ({(2.0, 1.0, "vol_hashtag"): 0.9}, [(0.5, 0.25, "vol_uniform")], "vol_insufficient"),
    ({(0.5, 1.0, "vol_hashtag"): 0.8, (2.0, 0.25, "vol_uniform"): 0.95}, [], "vol_selection"),
    ({(2.0, 0.5, "vol_uniform"): 0.8}, [], "vol_activity"),
    ({(2.0, 0.25, "vol_uniform"): 0.81}, [], "vol_activity"),
    ({(2.0, 1.0, "vol_hashtag"): 0.8 - 1e-9}, [], "vol_none"),
])
def test_dong_doc_sim_vol(values, short, line):
    found = sg.reading_vol(auc_table(values, short), compare_stub(), CFG)
    assert found["id"] == line and found["when"] == READ[line]["when"]
    assert len(found["sim1_sim2"]["cells"]) == 36


def test_dong_doc_neu_shape_kieu_chon_va_gia_dinh_them():
    found = sg.reading_vol(auc_table({(0.5, 1.0, "vol_hashtag_post"): 0.85}), compare_stub(), CFG)
    assert "shape 0,5, rút theo bài" in found["read"] and READ["vol_selection"]["only_post"] in found["read"]
    both = sg.reading_vol(auc_table({(0.5, 1.0, "vol_hashtag_post"): 0.85, (2.0, 1.0, "vol_uniform"): 0.85}), compare_stub(), CFG)
    assert READ["vol_selection"]["only_post"] not in both["read"] and "shape 2, rút đều" in both["read"]


def test_o_khong_co_dong_auc_la_thieu_seed():
    assert sg.reading_vol(auc_table().iloc[1:], compare_stub(), CFG)["id"] == "vol_insufficient"


# Tổng hợp trên bảng giả
def fake_frames(n_seeds, b1_gain=0.2, bad_sampling=False):
    """Bảng per_seed, null_g giả của một phần lưới: sim1 shape 2 tỷ lệ 1, vol_uniform."""
    rng, per, null = np.random.default_rng(0), [], []
    cfg = copy.deepcopy(CFG)
    cfg["runs"], cfg["io_activity_ratios"], cfg["modes"] = [cfg["runs"][2]], [1.0], {"vol_uniform": cfg["modes"]["vol_uniform"]}
    for protocol, samples in (("W1", [np.nan]), ("W1_VM", [0, 1, 2, 3, 4 - bad_sampling])):
        for seed in range(1, n_seeds + 1):
            for sampling in samples:
                base = dict(protocol=protocol, sampling_seed=sampling, io_ratio=1.0, n_coord=6, scenario="sim1", mode="vol_uniform", gamma_shape=2.0, data_seed=seed, eligible=True)
                for method in ("B1_chuan", "B1_goc", "B0_K2", "B0_K3"):
                    for leiden in (42, 43, 44):
                        per.append(dict(base, method=method, leiden_seed=leiden, f1_star=0.6 + (b1_gain if method == "B1_chuan" else 0) + 0.01 * rng.random(), auc=np.nan))
                        if method != "B1_goc":
                            null.append(dict(base, method=method, leiden_seed=leiden, g_observed=0.3 + 0.01 * rng.random(), g_null_mean=0.1))
                for score in ("first_seen", "actions_per_active_day", "zero_delta_repost", "days_episode", "days_history"):
                    for direction in ("high", "low"):
                        per.append(dict(base, method=f"TRIV_{score}_{direction}", leiden_seed=np.nan, f1_star=0.6 + 0.01 * rng.random(), auc=0.5))
    return pd.DataFrame(per), pd.DataFrame(null), cfg


@pytest.mark.parametrize("n_seeds,verdict", [(20, "vượt"), (19, INCONCLUSIVE)])
def test_tong_hop_sim_vol(monkeypatch, n_seeds, verdict):
    monkeypatch.setattr(sg, "reading_vol", lambda *_: {})
    per, null, cfg = fake_frames(n_seeds)
    tables, _ = sg.summarize_vol(per, null, cfg)
    for name in ("compare", "g_excess"):
        main = tables[name].loc[tables[name]["method"].eq("B1_chuan") & tables[name]["leiden_seed"].eq(42)]
        assert main["verdict"].tolist() == [verdict] * 2 and main["n"].tolist() == [n_seeds] * 2 and tables[name]["p_holm"].isna().all()
        assert main["insufficient_seeds"].tolist() == [n_seeds < 20] * 2
    assert tables["compare"].loc[tables["compare"]["method"].eq("B1_goc"), "verdict"].eq("chỉ mô tả").all()


def test_thieu_mot_seed_lay_mau_thi_bao_loi(monkeypatch):
    monkeypatch.setattr(sg, "reading_vol", lambda *_: {})
    per, null, cfg = fake_frames(20, bad_sampling=True)
    with pytest.raises(ValueError):
        sg.summarize_vol(per, null, cfg)


# Config
def test_tham_chieu_phan_giai_duoc_va_du_hash():
    raw = wx.read_json(wx.ROOT / rv.PATHS[rv.CONFIG_KEY])
    names = set(re.findall(r'"file": "(configs/[\w/]+\.json)"', str(raw).replace("'", '"')))
    assert names and names <= set(rv.config_hashes()) and not re.search(r"'file': 'configs", str(CFG))
    assert CFG["common"]["compare"]["min_valid_seeds"] == 20 and CFG["protocols"]["W1_VM"]["sampling_seeds"] == [0, 1, 2, 3, 4]
    assert "seckin_control_check" in raw["hashtag_post_note"] and raw["seen"] and raw["not_seen"]


@pytest.mark.parametrize("command", [rv.cmd_gate, rv.cmd_run, rv.cmd_merge])
def test_lenh_chinh_thuc_tu_choi_khi_ma_khac_tag(monkeypatch, tmp_path, command):
    monkeypatch.setattr(wx, "RUN_TAG", "khong-co")
    monkeypatch.setenv("KLTN_MACHINE", "may_khoa")
    with pytest.raises(SystemExit, match="TỪ CHỐI"):
        command(argparse.Namespace(work_dir=str(tmp_path), output_dir=None, cell=None), CFG, W1, T13)
    assert not list(tmp_path.iterdir())
