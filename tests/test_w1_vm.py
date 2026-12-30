"""W1-VM: hàm ghép khối lượng, gộp 5 × 3 lượt, TRIV_LOCO, H9, H10, cổng A, B, C, G9, dòng đọc. Chỉ dùng luồng giả; không cần data/."""
import argparse
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_w1_real import START, make_frame

from scripts import run_sim_vol as rv, run_w1_ext as re1, run_w1_real as rw, run_w1_vm as vm, summarize_b2 as sb, summarize_gd2 as sg, summarize_p1_extra as p1, summarize_w1_ext as sx
from src.eval import w1_extras as wx
from src.eval.protocol_v3 import DESCRIPTIVE, INCONCLUSIVE, LOSE, WIN
from src.eval.seckin_protocol import MODEL_COLUMNS, EpisodeRules, build_events, daily_coverage, make_episodes
from src.eval.volume_match import check_matched, match_volume, matched_stream, vm_stream
from src.eval.w1 import covered_days

CFG, VOL = vm.load_cfg(), rv.load_cfg()
NAMES, VERDICT = vm.campaigns_of(CFG), CFG["campaigns"]["verdict"]
SEEDS, LEIDEN = CFG["matching"]["sampling_seeds"], CFG["common"]["protocol"]["leiden_seeds"]


# 4. Hàm ghép (Review-2026-12-26 §A.4)
def frame_of(n, n_io, seed, day="2020-01-01"):
    """Một ngày giả: n[k] bài của tài khoản k, n_io tài khoản đầu là IO; giờ đều trong ngày, cùng phân phối ở hai nhóm; ID hoán vị ngẫu nhiên."""
    rng = np.random.default_rng([seed, 99])
    who = rng.permutation(np.repeat(np.arange(len(n)), n))  # xáo để giờ không đi theo thứ tự tài khoản
    frame = pd.DataFrame(dict(accountid=rng.permutation(len(n))[who], is_control=who >= n_io, t_min=np.sort(rng.integers(0, 1440, len(who))), day=pd.Timestamp(day)))
    return frame.assign(t_min=frame["day"] + pd.to_timedelta(frame["t_min"], unit="min"))


def fake_day(seed, n_io=12, n_ctrl=20):
    rng = np.random.default_rng(seed)
    return frame_of(np.r_[1 + rng.poisson(1, n_io), 1 + rng.poisson(29, n_ctrl)], n_io, seed)


def volume_auc(frame):
    users = frame.groupby("accountid")
    return roc_auc_score(~users["is_control"].first(), -users.size())


@pytest.mark.parametrize("make", [
    fake_day,
    lambda seed: fake_day(seed, 5, 200),
    lambda seed: fake_day(seed, 200, 5),
    lambda seed: frame_of(np.r_[30 + np.random.default_rng(seed).poisson(5, 12), np.ones(20, dtype=int)], 12, seed),
    lambda seed: frame_of(np.full(30, 4), 12, seed),
], ids=["A4", "5_so_voi_200", "200_so_voi_5", "IO_nhieu_bai_hon", "hoa_het"])
def test_ghep_can_bang_khoi_luong_va_giu_tai_khoan(make):
    aucs = []
    for seed in range(50):
        before = make(seed)
        after = matched_stream(before, seed)
        assert set(after["accountid"]) == set(before["accountid"]) and after["t_min"].is_monotonic_increasing
        aucs.append(volume_auc(after))
    assert 0.45 <= np.mean(aucs) <= 0.55


def test_ghep_giam_lech_that_su():
    before = fake_day(0)
    assert volume_auc(before) > 0.95 and len(vm_stream(before, 0)) < len(before)


def test_ghep_hoa_het_thi_khong_bo_bai_nao():
    before = frame_of(np.full(30, 4), 12, 0)
    pd.testing.assert_frame_equal(vm_stream(before, 0), before)


def test_ghep_tinh_tay():
    """IO 1, 1, 1; control 1, 3, 9: phân vị giữa như nhau nên control giữ min(số bài, 1) = 1."""
    before = frame_of(np.array([1, 1, 1, 1, 3, 9]), 3, 0)
    after = match_volume(before, np.random.default_rng(0))
    assert after.groupby("accountid").size().eq(1).all() and len(after) == 6


def two_days(small=4):
    return pd.concat([fake_day(1), fake_day(2, small, 20).assign(day=pd.Timestamp("2020-01-02"), t_min=lambda f: f["t_min"] + pd.Timedelta(days=1))], ignore_index=True)


def test_ngay_duoi_min_each_giu_nguyen_va_seed_doi_ket_qua():
    before = two_days()
    after = matched_stream(before, 3)
    last = before["day"].eq(pd.Timestamp("2020-01-02"))
    pd.testing.assert_frame_equal(after.loc[after["day"].eq(pd.Timestamp("2020-01-02"))], before.loc[last])
    assert len(after) < len(before) and not vm_stream(before, 4).equals(after)
    assert vm_stream(before, 3).equals(after) and not vm_stream(before, 3, extra=(7,)).equals(after)


@pytest.mark.parametrize("harm,message", [
    (lambda f: f.loc[f["accountid"].ne(f["accountid"].iloc[0])], "tập"),
    (lambda f: pd.concat([f, f.iloc[[-1]]]), "không tăng"),
    (lambda f: f.iloc[::-1], "t_min"),
    (lambda f: f.loc[~(f["day"].eq(pd.Timestamp("2020-01-02")) & f.duplicated(["accountid", "day"]))], "min_each"),
])
def test_assert_sau_khi_ghep_bat_duoc_loi(harm, message):
    before = two_days()
    with pytest.raises(AssertionError, match=message):
        check_matched(before, harm(before))


# 5. Thời điểm xuất hiện đầu tiên không thành tín hiệu mới
def test_first_seen_khong_thanh_tin_hieu():
    aucs = []
    for seed in range(200):
        users = matched_stream(fake_day(seed), seed).groupby("accountid")
        aucs.append(roc_auc_score(~users["is_control"].first(), users["t_min"].min().astype("int64")))
    assert 0.45 <= np.mean(aucs) <= 0.55


# 6. Gộp 5 × 3 lượt
def runs_table():
    return pd.DataFrame([dict(campaign="X", episode=1, day=day, method="B1_chuan", sampling_seed=s, leiden_seed=l, f1_star=0.1 * s + (l - 42) + 10 * d) for d, day in enumerate("ab") for s in SEEDS for l in LEIDEN])


def test_gop_15_luot_tinh_tay():
    runs = dict(sampling_seed=SEEDS, leiden_seed=LEIDEN)
    found = sg.average_runs(runs_table(), ["campaign", "episode", "day", "method"], ["f1_star"], runs)
    assert found["f1_star"].tolist() == pytest.approx([0.2 + 1, 0.2 + 1 + 10])


@pytest.mark.parametrize("harm", [lambda f: f.iloc[1:], lambda f: pd.concat([f, f.iloc[[0]]]), lambda f: f.assign(sampling_seed=f["sampling_seed"].replace(4, 5)), lambda f: f.assign(f1_star=f["f1_star"].where(f.index > 0))])
def test_thieu_thua_hoac_la_mot_luot_thi_bao_loi(harm):
    with pytest.raises(ValueError):
        sg.average_runs(harm(runs_table()), ["campaign", "episode", "day", "method"], ["f1_star"], dict(sampling_seed=SEEDS, leiden_seed=LEIDEN))


# 7. TRIV_LOCO và bảng tổng hợp trên bảng giả
def fake_tables(b1=0.75, gain=0.2, best=None):
    """Ba bảng giả của W1-VM: mỗi đợt một ngày hợp lệ, số đợt như config. best: {chiến dịch: (điểm, chiều)} có F1* 0,9 ở riêng chiến dịch đó."""
    rng, day, null = np.random.default_rng(0), [], []
    for campaign in NAMES:
        for episode in range(1, CFG["expected_days"][campaign][2] + 1):
            for s in SEEDS:
                base = dict(campaign=campaign, protocol="GOC", episode=episode, day=f"d{episode}", sampling_seed=s, eligible=True, n_io=3, n_ctrl=4, floor=0.6)
                for method in ("B1_chuan", "B0_K2", "B0_K3"):
                    for leiden in LEIDEN:
                        shift = 0.01 * rng.random()
                        day.append(dict(base, method=method, direction=np.nan, leiden_seed=leiden, f1_star=(b1 if method == "B1_chuan" else 0.6) + shift, g=0.1, f1_mean20=np.nan, auc=np.nan))
                        null.append(dict(campaign=campaign, protocol="GOC", episode=episode, day=f"d{episode}", sampling_seed=s, method=method, leiden_seed=leiden, g_observed=(gain if method == "B1_chuan" else 0.0) + shift, g_null_mean=0.05))
                for score in ("first_seen", "actions_per_active_day", "zero_delta_repost", "days_episode", "days_history"):
                    for direction in ("high", "low"):
                        top = (best or {}).get(campaign) == (score, direction)
                        value = 0.9 if top else 0.61 if (score, direction) == ("first_seen", "low") else 0.6
                        day.append(dict(base, method=f"TRIV_{score}", direction=direction, leiden_seed=np.nan, f1_star=value, g=0.0, f1_mean20=value, auc=0.5))
    seeds = pd.DataFrame(columns=["sampling_seed", *rw.EPISODE_COLUMNS])
    return pd.DataFrame(day), seeds, pd.DataFrame(null)


def test_triv_loco_khong_dung_chinh_dich_va_mot_lua_chon():
    day, _, _ = fake_tables(best={"Catalonia": ("days_history", "high"), "Bangladesh": ("zero_delta_repost", "high")})
    choices = sg.vm_choices(sg.triv_table(day, CFG), CFG)
    assert list(choices) == NAMES
    assert choices["Catalonia"] == ("first_seen", "low")  # lợi thế riêng của Catalonia không được tính cho chính nó
    assert {choices[name] for name in ("Iran_5", "Russia_5", "Thailand", "Ghana_Nigeria", "Spain")} == {("days_history", "high")}
    assert choices["Bangladesh"] == ("days_history", "high")  # Bangladesh không vào nhóm chọn


@pytest.fixture(scope="module")
def summary():
    return sg.summarize_vm(*fake_tables(), CFG, True)


def test_bang_tong_hop_w1_vm(summary):
    tables, reading = summary
    compare, excess = tables["compare"], tables["g_excess"]
    assert compare["family"].eq("H9").sum() == 5 and excess["family"].eq("H10").sum() == 5
    assert compare.loc[compare["family"].eq("H9"), "holm_m"].eq(5).all()
    outside = pd.concat([compare.loc[compare["family"].ne("H9")], excess.loc[excess["family"].ne("H10")]])
    assert outside["p_holm"].isna().all() and set(outside.loc[outside["campaign"].isin(CFG["campaigns"]["descriptive"]), "verdict"]) == {DESCRIPTIVE}
    assert compare.set_index("campaign")["n"].to_dict() == {name: CFG["expected_days"][name][2] for name in NAMES}
    row = excess.loc[excess["method"].eq("B1_chuan") & excess["campaign"].eq("Iran_5")].iloc[0]
    assert row["g_excess_norm"] == pytest.approx(row["mean"] / 0.95)
    assert list(reading["campaigns"]) == VERDICT and set(tables["loco_choice"]["campaign"]) == set(NAMES)


def test_chuan_hoa_trung_binh_truoc_khi_chia_tinh_tay():
    """Đợt 1 ngày a: G 0,6 và 0,2, null 0,2 và 0 → (0,4 − 0,1)/0,9 = 1/3; chuẩn hóa từng lượt trước cho 0,35. Ngày b: 0,5. Đợt 2: 0,1."""
    rows = [(1, "a", 0, 0.6, 0.2), (1, "a", 1, 0.2, 0.0), (1, "b", 0, 0.5, 0.0), (1, "b", 1, 0.5, 0.0), (2, "c", 0, 0.1, 0.0), (2, "c", 1, 0.1, 0.0)]
    null = pd.DataFrame([dict(campaign="X", method="B1_chuan", episode=e, day=d, sampling_seed=s, leiden_seed=42, g_observed=g, g_null_mean=n) for e, d, s, g, n in rows])
    runs = dict(sampling_seed=[0, 1], leiden_seed=[42])
    found = sg.model_norm(null, runs)
    assert found.tolist() == pytest.approx([(1 / 3 + 0.5) / 2, 0.1]) and found.iloc[0] != pytest.approx((0.35 + 0.5) / 2)
    with pytest.raises(ValueError):
        sg.model_norm(null.iloc[1:], runs)


def test_chuan_hoa_triv_tinh_tay():
    """F1 0,8 và 0,6 ở hai seed lấy mẫu, sàn 0,6: G = (0,7 − 0,6)/0,4 = 0,25."""
    rows = [dict(campaign="X", episode=1, day="a", method="TRIV_first_seen", direction="low", sampling_seed=s, eligible=True, f1_mean20=f, auc=0.5, floor=0.6, n_io=3, n_ctrl=4) for s, f in ((0, 0.8), (1, 0.6))]
    cfg = dict(CFG, matching=dict(CFG["matching"], sampling_seeds=[0, 1]))
    g_null = p1.null_gain_of_score(3, 4)
    assert sg.triv_norm(sg.triv_table(pd.DataFrame(rows), cfg)).tolist() == pytest.approx([(0.25 - g_null) / (1 - g_null)])
    with pytest.raises(ValueError, match="đổi giữa các lượt"):
        sg.triv_table(pd.DataFrame(rows).assign(n_ctrl=[4, 5]), cfg)


def test_mot_seed_lay_mau_trung_cach_gop_w1_cua_p1_extra(monkeypatch):
    rng, (day, seeds, null) = np.random.default_rng(1), fake_tables()
    day, null = (frame.loc[frame["sampling_seed"].eq(0)].copy() for frame in (day, null))
    null["g_null_mean"] = 0.3 * rng.random(len(null))
    day["f1_mean20"] += 0.05 * rng.random(len(day))
    more = lambda frame: pd.concat([frame, frame.assign(day=frame["day"] + "b")], ignore_index=True)  # noqa: E731
    day, null = more(day), more(null)
    null.loc[null["day"].str.endswith("b"), "g_null_mean"] /= 2
    tables, _ = sg.summarize_vm(day, seeds, null, dict(CFG, matching=dict(CFG["matching"], sampling_seeds=[0])), True)
    choice = tables["loco_choice"].set_index("campaign")
    monkeypatch.setattr(sb, "ref_w1_choice", lambda refs, protocol, campaign: tuple(choice.loc[campaign, ["score", "direction"]]))
    for campaign, row in tables["compare"].set_index("campaign").iterrows():
        b1, triv, leiden, _ = p1.w1_cell(None, null, day, "GOC", campaign)
        assert leiden == tuple(LEIDEN)
        assert row["g_norm_method"] == pytest.approx(p1.episode_stats(b1)["g_norm"].mean(), abs=1e-12)
        assert row["g_norm_ref"] == pytest.approx(p1.episode_stats(triv)["g_norm"].mean(), abs=1e-12)


def test_chuan_hoa_chi_mo_ta(summary):
    """Bản chuẩn hóa có cho B1 và TRIV_LOCO ở cả 8 chiến dịch, theo đợt và gộp; không có cột verdict hay p riêng."""
    tables, _ = summary
    compare, per = tables["compare"], tables["per_episode"]
    assert compare[["g_norm_method", "g_norm_ref"]].notna().all().all() and [c for c in compare if "norm" in c] == ["g_norm_method", "g_norm_ref"]
    assert [c for c in tables["g_excess"] if "norm" in c] == ["g_excess_norm"]
    triv = per.loc[per["row_kind"].eq("triv")].groupby("campaign")["g_excess_norm"].mean()
    assert triv[compare["campaign"]].tolist() == pytest.approx(compare["g_norm_ref"].tolist())


def test_cong_c_truot_thi_khong_co_dong_doc():
    tables, reading = sg.summarize_vm(*fake_tables(), CFG, False)
    assert reading["campaigns"] == {} and reading["note"] == CFG["gates"]["C"]["on_fail"]
    for name in ("compare", "g_excess"):
        assert set(tables[name]["verdict"]) == {DESCRIPTIVE} and tables[name][["p", "p_holm"]].isna().all().all()


# 8. Giới hạn p_Holm đã ghi
def holm_of(p):
    rows = [dict(sx.blank(sg.VM_COMPARE), family="H9", campaign=str(k), p=value, p_min=value) for k, value in enumerate(p)]
    return sx.with_holm(rows, sg.VM_COMPARE, ["family"])["p_holm"].tolist()


def test_gioi_han_p_holm_h9_h10():
    russia, bangladesh = 2.0**-6, 2.0**-5
    assert holm_of([russia, 1e-6, 1e-5, 0.5, 0.5])[0] < 0.05 <= holm_of([russia, 1e-6, 0.5, 0.5, 0.5])[0]
    assert holm_of([bangladesh, 1e-6, 1e-5, 1e-4, 1e-3])[0] < 0.05 <= holm_of([bangladesh, 1e-6, 1e-5, 1e-4, 0.5])[0]


# 9. Dòng đọc
def reading_tables(null=("vượt", 0.01, False, "vượt"), triv=(WIN, 0.01, False, WIN), campaign="Iran_5"):
    """Hai bảng giả: ô của campaign nhận (verdict, p_holm, ci_dependent, verdict_t); bốn ô còn lại không vượt null."""
    tables = []
    for name, value, other in (("H9", triv, (INCONCLUSIVE, 0.5, False, INCONCLUSIVE)), ("H10", null, ("chưa kết luận", 0.5, False, "chưa kết luận"))):
        tables.append(pd.DataFrame([dict(family=name, campaign=item, **dict(zip(["verdict", "p_holm", "ci_dependent", "verdict_t"], value if item == campaign else other))) for item in VERDICT]))
    return tables


@pytest.mark.parametrize("null,triv,line", [
    (("vượt", 0.01, False, "vượt"), (WIN, 0.01, False, WIN), "vm_both"),
    (("vượt", 0.01, False, "vượt"), (WIN, 0.05, False, WIN), "vm_both_weak"),
    (("vượt", 0.01, True, "chưa kết luận"), (WIN, 0.01, False, WIN), "vm_both_weak"),
    (("vượt", 0.01, False, "vượt"), (LOSE, 0.01, False, LOSE), "vm_null_only"),
    (("vượt", 0.01, False, "vượt"), (INCONCLUSIVE, 0.5, False, INCONCLUSIVE), "vm_null_only"),
    (("vượt", 0.2, False, "vượt"), (LOSE, 0.01, False, LOSE), "vm_null_only_weak"),
    (("chưa kết luận", 0.5, False, "chưa kết luận"), (WIN, 0.01, False, WIN), "vm_not_null"),
    (("dưới", 0.01, False, "dưới"), (LOSE, 0.01, False, LOSE), "vm_not_null"),
])
def test_dong_doc_w1_vm(null, triv, line):
    found = sg.checked_vm(*reading_tables(null, triv), CFG)["campaigns"]
    row = found["Iran_5"]
    assert row["id"] == line and row["vs_triv"] == triv[0] and row["vs_null"] == null[0]
    assert (row["note"] == "B1 dưới null.") == (null[0] == "dưới")
    assert "{" not in row["read"] and found["Catalonia"]["id"] == "vm_not_null"


def test_dong_doc_phu_thuoc_loai_ci():
    row = sg.checked_vm(*reading_tables(triv=(WIN, 0.01, True, INCONCLUSIVE)), CFG)["campaigns"]["Iran_5"]
    assert row["id"] == "vm_both_weak" and row["ci_check"]["changed"] and row["ci_check"]["cells"] == ["H9 Iran_5"]


# 10. Cổng
def describe_table(value=0.5, campaign=None, other=0.6):
    return pd.DataFrame([dict(campaign=name, sampling_seed=s, episode=1, day="a", auc_low=other if name == campaign else value) for name in NAMES for s in SEEDS])


def test_cong_a():
    assert sg.gate_a(describe_table(), CFG)["passed"] and sg.gate_a(describe_table(0.55), CFG)["passed"]
    failed = sg.gate_a(describe_table(campaign="Spain"), CFG)
    assert not failed["passed"] and [row["campaign"] for row in failed["rows"] if not row["passed"]] == ["Spain"]
    assert not sg.gate_a(describe_table().loc[lambda f: f["campaign"].ne("Armenia")], CFG)["passed"]
    with pytest.raises(ValueError):
        sg.gate_a(describe_table().iloc[1:], CFG)


def test_cong_a_trung_binh_seed_ngay_dot():
    """Đợt 1 có hai ngày 0,4 và 0,6, đợt 2 một ngày 0,7: (0,5 + 0,7) / 2 = 0,6."""
    rows = [dict(campaign="Iran_5", sampling_seed=s, episode=e, day=d, auc_low=v + 0.01 * (s - 2)) for e, d, v in ((1, "a", 0.4), (1, "b", 0.6), (2, "c", 0.7)) for s in SEEDS]
    found = sg.gate_a(pd.DataFrame(rows), CFG)
    assert found["rows"][0]["auc_low"] == pytest.approx(0.6) and len(found["missing"]) == 7


def vol_table(changes=None, **default):
    rows = [dict(cell, method="B1_chuan", leiden_seed=42, insufficient_seeds=False, **default) for cell in sg.vol_cells(VOL)]
    for row in rows:
        row.update((changes or {}).get((row["scenario"], row["io_ratio"], row["mode"], row["protocol"]), {}))
    return pd.DataFrame(rows)


CELL_B, CELL_C = ("sim0", 0.5, "vol_hashtag", "W1_VM"), ("sim2", 1.0, "vol_uniform", "W1_VM")


@pytest.mark.parametrize("change,passed", [
    ({}, True),
    (dict(mean=0.3, lo=-0.01, hi=0.6), True),   # trung bình ≥ 0,10 nhưng CI chứa 0
    (dict(mean=-0.3, lo=-0.4, hi=-0.2), True),  # CI nằm dưới 0
    (dict(mean=0.09, lo=0.05, hi=0.12), True),
    (dict(mean=0.10, lo=0.05, hi=0.15), False),
    (dict(insufficient_seeds=True), False),
])
def test_cong_b(change, passed):
    found = sg.gate_b(vol_table({CELL_B: change}, mean=0.0, lo=-0.1, hi=0.1), CFG, VOL)
    assert found["passed"] == passed and len(found["rows"]) == 18


def test_cong_b_khong_doc_o_w1_khong_ghep_va_bat_thieu_o():
    other = (*CELL_B[:3], "W1")
    assert sg.gate_b(vol_table({other: dict(mean=0.9, lo=0.8, hi=1.0)}, mean=0.0, lo=-0.1, hi=0.1), CFG, VOL)["passed"]
    table = vol_table(mean=0.0, lo=-0.1, hi=0.1)
    assert not sg.gate_b(table.loc[~(table["scenario"].eq("sim0") & table["io_ratio"].eq(0.25))], CFG, VOL)["passed"]


@pytest.mark.parametrize("change,passed", [({}, True), (dict(verdict=INCONCLUSIVE), False), (dict(verdict=LOSE), False), (dict(verdict_t=INCONCLUSIVE), True), (dict(insufficient_seeds=True), False)])
def test_cong_c(change, passed):
    found = sg.gate_c(vol_table({CELL_C: change}, verdict=WIN, verdict_t=WIN), CFG, VOL)
    assert found["passed"] == passed and len(found["rows"]) == 2


STATE, ENV = dict(commit="c"), dict(machine="may_khoa")


def write_gates(tmp_path, auc=0.5, g9=True, b_mean=0.0, c_verdict=WIN, run_tag=None, env=ENV, part=("A", "G9", "SIM")):
    """Thư mục làm việc và thư mục SIM-vol giả, đủ các cổng theo tham số."""
    work, sim = tmp_path / "work", tmp_path / "SIM_vol"
    for folder in (work, sim):
        folder.mkdir()
    if "A" in part:
        table = describe_table(auc).assign(n_io=5, n_ctrl=5, auc_events_low=0.5, kept_share_io=1.0, kept_share_ctrl=1.0)
        for name in NAMES:
            store = wx.PartStore(vm.part_a(work, name), vm.TABLES_A, vm.identity_of("gate_a", name, STATE, CFG), ENV)
            store.add("a", 1, dict(describe=table.loc[table["campaign"].eq(name)].to_dict("records")), 0.0)
            store.save(gates=dict(rows=dict(passed=True)), complete=True)
    if "G9" in part:
        wx.PartStore(work / "gate__G9", vm.TABLES, vm.identity_of("gate", "G9", STATE, CFG), ENV).save(gates=dict(G9=dict(passed=g9)), complete=True)
    if "SIM" in part:
        vol_table(verdict=c_verdict, verdict_t=c_verdict).to_csv(sim / VOL["outputs"]["compare"], index=False)
        vol_table(mean=b_mean, lo=b_mean - 0.01, hi=b_mean + 0.01).to_csv(sim / VOL["outputs"]["g_excess"], index=False)
        (sim / "run.json").write_text(json.dumps(dict(run_tag=run_tag or wx.RUN_TAG, code_dirty=False, config_sha256=rv.config_hashes(), machines={"may_khoa": env})), encoding="utf-8")
    return work, sim


def test_du_cong_thi_chay_va_c_truot_van_chay(tmp_path):
    work, sim = write_gates(tmp_path, c_verdict=INCONCLUSIVE)
    found = vm.require_gates(work, sim, STATE, CFG, ENV)
    assert [found[name]["passed"] for name in ("A", "G9", "B", "C")] == [True, True, True, False]


@pytest.mark.parametrize("args,message", [
    (dict(part=("G9", "SIM")), "thiếu phần gate_a__"),
    (dict(auc=0.6), "cổng A trượt"),
    (dict(part=("A", "SIM")), "cổng G9 chưa đạt"),
    (dict(g9=False), "cổng G9 chưa đạt"),
    (dict(part=("A", "G9")), "chưa có kết quả SIM-vol"),
    (dict(run_tag="tag-khac"), "cùng RUN_TAG"),
    (dict(env=dict(machine="khac")), "khác config hoặc môi trường"),
    (dict(b_mean=0.5), "cổng B trượt"),
])
def test_cong_truoc_chua_dat_thi_tu_choi(tmp_path, args, message):
    work, sim = write_gates(tmp_path, **args)
    with pytest.raises(SystemExit, match=message):
        vm.require_gates(work, sim, STATE, CFG, ENV)


# Một phần trên luồng giả
@pytest.fixture(scope="module")
def data():
    rules, frame = EpisodeRules(), make_frame()
    daily = daily_coverage(frame, rules)
    stream, episodes = make_episodes(frame, daily, rules, 1)
    return stream, covered_days(daily, episodes, 1)


@pytest.fixture(scope="module")
def base():
    base = re1.load_base()
    w1, t7 = re1.variant_setup(re1.FULL, base["w1"], base["t7"], re1.load_cfgs())
    return dict(w1=w1, t7=t7)


def test_phep_ghep_tat_trung_run_w1_real(tmp_path, data, base):
    """G9 trên luồng giả: dòng ngày trùng run_episode, và cổng bắt được lệch β."""
    stream, units = data
    store = vm.run_vm_part(wx.PartStore(tmp_path / "off", vm.TABLES, STATE), stream, units, "Iran_5", None, CFG, base)
    direct = wx.as_text(rw.run_episode(stream, units, "Iran_5", "GOC", "tau_end", base["w1"], base["t7"], pair_store="edges")[0], rw.DAY_COLUMNS)
    cfg = dict(CFG, gates=dict(CFG["gates"], G9=dict(rows=len(direct))))
    per = store.read("per_day")
    assert set(per["sampling_seed"]) == {""} and vm.gate_g9(per, direct, cfg)["passed"] and not vm.gate_g9(per, direct, CFG)["passed"]
    wrong = direct.copy()
    row = wrong.index[wrong["beta_retweet"].ne("")][0]
    wrong.loc[row, "beta_retweet"] = str(float(wrong.loc[row, "beta_retweet"]) + 1e-8)
    assert vm.gate_g9(per, wrong, cfg)["failed"] == {"beta_retweet": 1}


def test_mot_phan_da_ghep(tmp_path, data, base):
    stream, units = data
    store = vm.run_vm_part(wx.PartStore(tmp_path / "s1", vm.TABLES, STATE), stream, units, "Iran_5", 1, CFG, base)
    per = store.read("per_day")
    assert set(per["sampling_seed"]) == {"1"} and len(per) == 2 * 20 + 14 and len(store.read("null_g")) == 18 and len(store.read("per_episode")) == 9
    cfg = dict(CFG, expected_days={"Iran_5": [3, 2, 1]})
    assert vm.finish_part(store, "Iran_5", cfg).run["gates"]["rows"]["passed"]


def test_bang_mo_ta_chi_co_ngay_hop_le(tmp_path, data, base):
    stream, units = data
    valid = re1.valid_table(stream, units, "Iran_5", "GOC", base["w1"])
    layers = tuple(base["t7"]["ds1_layers"])
    store = vm.describe_part(wx.PartStore(tmp_path / "a", vm.TABLES_A, STATE), "Iran_5", stream, valid, CFG, layers)
    table = vm.numbers(store.read("describe"))
    assert store.run["gates"]["rows"]["passed"] and len(table) == 2 * 5 and set(table["day"]) == set(valid.loc[valid["valid"].astype(bool), "day"])
    first = table.iloc[0]
    before = stream.loc[stream["day"].eq(START)]
    after = matched_stream(stream, int(first["sampling_seed"])).loc[lambda f: f["day"].eq(START)]
    io = ~after.groupby("accountid")["is_control"].first()
    events = build_events(after[MODEL_COLUMNS], layers).groupby("user_id").size().reindex(io.index, fill_value=0)
    assert first["auc_low"] == pytest.approx(volume_auc(after)) and first["auc_events_low"] == pytest.approx(roc_auc_score(io, -events))
    assert first["kept_share_io"] == pytest.approx((~after["is_control"]).sum() / (~before["is_control"]).sum())


# Config
def test_config_va_so_dong_du_kien():
    days = [CFG["expected_days"][name] for name in NAMES]
    rows = [vm.part_rows(name, CFG) for name in NAMES]
    assert [5 * sum(row[key] for row in rows) for key in ("per_day", "null_g", "per_episode")] == list(CFG["expected_rows"].values()) and len(days) == 8
    assert "ngày hợp lệ" in CFG["gates"]["A"]["measure"] and set(VOL["gates"]) == {"G7", "G8", "note"}
    names = set(vm.identity_of("run", "x", STATE, CFG)["config_sha256"])
    assert {"configs/w1_vm.json", "configs/w1.json", "configs/w1_ext.json", "configs/sim_vol.json", "configs/t9c/vc.json"} <= names


@pytest.mark.parametrize("command", [vm.cmd_gate_a, vm.cmd_gate, vm.cmd_run, vm.cmd_merge])
def test_lenh_chinh_thuc_tu_choi_khi_ma_khac_tag(monkeypatch, tmp_path, command):
    monkeypatch.setattr(wx, "RUN_TAG", "khong-co")
    monkeypatch.setenv("KLTN_MACHINE", "may_khoa")
    args = argparse.Namespace(work_dir=str(tmp_path), output_dir=None, sim_dir=None, campaign=None, sampling_seed=None)
    with pytest.raises(SystemExit, match="TỪ CHỐI"):
        command(args, CFG)
    assert not list(tmp_path.iterdir())
