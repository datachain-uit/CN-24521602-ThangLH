"""B2-cfg2, B2-cfg3 (Review-2026-12-12 §6.1, §6.3; Review-2026-12-20 §6.1, §6.2): configs/b2.json bản b2-v4 có đủ khóa, tham chiếu có thật, ô rỗng do thiết kế khớp mã, nofilter đăng ký đúng."""
import importlib
import json
from pathlib import Path

from src.graph.b2_filters import VARIANTS, na_by_design

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/b2.json").read_text(encoding="utf-8"))
SV = CFG["sv_decisions"]
NOF = CFG["sensitivity"]["nofilter"]
ANSWERS = [("sv_decisions.b2_loco.applicable_pool_rule", "A1"), ("sv_decisions.b2_loco.applicable_pool_rule.limitation", "A1"), ("sv_decisions.reading_rule", "A2"), ("reporting.compare_tests.holm_family", "A3"), ("reporting.g_excess_rule.v4", "A4"), ("reporting.compare_tests.role", "B1"), ("sv_decisions.coretweet_grouping", "A5"), ("sv_decisions.reading_rule.flag_report", "A6")]


def lookup(tree, dotted):
    for part in dotted.split("."):
        tree = tree[part]
    return tree


def dicts(node):
    """Mọi dict lồng trong config."""
    if isinstance(node, dict):
        yield node
    for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        yield from dicts(child)


def test_new_keys_are_present():
    for key in ("changes_b2_v2", "changes_b2_v3", "changes_b2_v4", "sensitivity.nofilter", "outputs.files.raw_weight_dist", "outputs.expected_rows", "literature", "questions_review_08", "sensitivity.triv_loco_v4_pool4", "sensitivity.repo.insertion_order", "reporting.g_excess_rule", "reporting.compare_tests", "run_order.stages", "outputs.files.filter_counts", "outputs.files.na_cells"):
        assert lookup(CFG, key), key
    assert CFG["review"].startswith("Review-2026-12-20; Review-2026-12-12")
    assert [item["id"] for item in CFG["literature"]] == [61, 62, 63, 64, 65]
    assert all(set(item) == {"key", "old", "new", "source"} for item in CFG["changes_b2_v2"])
    assert [item["key"] for item in CFG["changes_b2_v3"]] == ["note", "sv_decisions.coretweet_grouping", "reference_deviations.c_weekly_window", "questions_review_08"]
    assert all(set(item) == ({"key", "old", "new", "source", "reason"} if item["key"] == "sv_decisions.coretweet_grouping" else {"key", "old", "new", "source"}) for item in CFG["changes_b2_v3"])
    assert all(set(item) == {"key", "old", "new", "source"} for item in CFG["changes_b2_v4"])
    assert {"sensitivity.nofilter", "sv_decisions.reading_rule", "reporting.compare_tests"} <= {item["key"] for item in CFG["changes_b2_v4"]}
    grouping = SV["coretweet_grouping"]
    assert grouping["params"]["on_fail"] == "ghi nhận" and grouping["params"]["check_unique_source"] is True and "assert" not in CFG["reference_deviations"]["c_weekly_window"]["handling"]
    assert "chưa thấy chỉ số B2 nào" in grouping["diagnosis"]["note"] and len(grouping["diagnosis"]["network_effect"]["rows"]) == 16
    assert all(CFG["reference_deviations"][k]["paper_appendix"] is True and "bae7b15" in CFG["reference_deviations"][k]["cite"] for k in ("a_disparity_filter", "b_neighbor_overlap"))


def test_b2_loco_role_and_pairs():
    assert SV["b2_loco"]["role"]["B2_LOCO"] == "chỉ dùng cho so sánh B1 với baseline đơn lớp tốt nhất"
    assert SV["comparison"]["params"]["pairs"] == [["B2_coRT_LOCO", "TRIV_LOCO"], ["B2_hseq_LOCO", "TRIV_LOCO"], ["B1_chuan", "B2_LOCO"]]


def test_empty_cells_are_excluded_but_counted():
    params = SV["empty_flag_rule"]["params"]
    assert params["na_conditions"] == ["by_design", "no_flag_any_unit"]
    assert (params["in_loco"], params["in_compare"], params["in_null"], params["count_in_table"]) == (False, False, False, True)


def test_impl_functions_exist():
    impls = [d["impl"] for d in dicts(CFG) if "impl" in d]
    assert len(impls) >= 4
    for impl in impls:
        assert impl["module"] == "src.graph.b2_filters"
        assert all(callable(getattr(importlib.import_module(impl["module"]), name)) for name in impl["functions"])


def test_file_key_references_resolve():
    refs = [d for d in dicts(CFG) if "file" in d and "key" in d]
    assert refs
    for ref in refs:
        lookup(json.loads((ROOT / ref["file"]).read_text(encoding="utf-8")), ref["key"])
    assert (ROOT / CFG["reporting"]["g_excess_rule"]["config"]["file"]).is_file()


def test_statuses():
    assert not [d["status"] for d in dicts(CFG) if "hỏi GVHD ở review 07" in str(d.get("status", ""))]
    assert not [d["status"] for d in dicts(CFG) if "hỏi GVHD ở review 08" in str(d.get("status", ""))]


def test_questions_review_08_are_answered():
    assert [(q["key"], q["answered_by"]) for q in CFG["questions_review_08"]] == [(key, f"Review-2026-12-20 §6.1 {code}") for key, code in ANSWERS]
    assert all(q["answer"] for q in CFG["questions_review_08"])
    for key, code in ANSWERS:
        status = lookup(CFG, key.removesuffix(".limitation"))["status"]
        assert status.startswith("GVHD xác nhận (Review-2026-12-20 §6.1, ") and code in status, key
    assert "B2" in CFG["reporting"]["g_excess_rule"]["holm_family"]["status"]


def test_nofilter_has_no_parameters_and_is_not_in_loco():
    assert NOF["name"] == "B2_coRT_nofilter" and NOF["config_id"] == "coRT_nofilter"
    assert NOF["params"] == {} and NOF["in_loco"] is False
    loco = SV["b2_loco"]["params"]
    assert not [name for pool in loco["pools"].values() for name in pool if "nofilter" in name] and not [name for name in loco["names"] if "nofilter" in name]
    assert not [name for method in CFG["methods"].values() for name in method["grid"]["configs"] if "nofilter" in name]
    assert NOF["impl"] == {"module": "src.graph.b2_filters", "functions": ["coretweet_filter"], "variant": "nofilter"} and "nofilter" in VARIANTS


def test_nofilter_registration_and_reading_table():
    """So nguyên văn Review-2026-12-20 §6.2."""
    assert NOF["registration"]["text"] == "thêm ngày 20/12/2026 theo review 08, sau khi đã thấy số đếm không dùng nhãn của giai đoạn A, trước mọi chỉ số"
    assert NOF["registration"]["tag_rule"] == "Gắn tag b2-v4 trước khi chạy giai đoạn B."
    table = NOF["reading_table"]
    assert table["columns"] == ["B2_coRT (chính)", "B2_coRT_nofilter", "Câu viết trong bài 1"]
    assert table["rows"] == [
        ["thua", "thua", '"Co-retweet thua điểm số tầm thường, không phụ thuộc bộ lọc backbone."'],
        ["thua", "không thua", '"Co-retweet thua chủ yếu do bộ lọc backbone trên đồ thị nhỏ; đồ thị thô không thua điểm số tầm thường."'],
        ["không thua", "bất kỳ", "Báo theo kết quả chính; nofilter chỉ ở phụ lục."],
        ["không áp dụng", "bất kỳ", '"B2_coRT không áp dụng"; báo nofilter ở dạng mô tả, không kết luận.'],
    ]
    assert table["lead"] == '"Thua", "không thua" theo cùng quy tắc đọc hiệu với TRIV đã dùng cho B1 (CI bootstrap theo đợt, kèm p, p_Holm), xét từng ô rồi tổng hợp như A2.'
    assert NOF["sv_interpretation"]["status"] == "cách hiểu của SV, hỏi GVHD ở review 09"


def test_nofilter_is_outside_the_main_conclusion():
    pair = NOF["compare"]["pair"]
    assert pair == ["B2_coRT_nofilter", "TRIV_LOCO"] and pair not in SV["comparison"]["params"]["pairs"]
    assert "không tính chung họ" in NOF["compare"]["holm_family"]
    assert SV["reading_rule"]["params"]["methods"] == ["B2_coRT_LOCO", "B2_hseq_LOCO"]
    assert "coRT_nofilter" in CFG["null_g"]["scope"] and "_nofilter" in SV["empty_flag_rule"]["variants"]
    rule, report = SV["reading_rule"], SV["reading_rule"]["flag_report"]
    assert "mọi ô có áp dụng có verdict 'thua'" in rule["value"] and "'không vượt'" in rule["value"]
    assert list(report["columns"]) == ["n_units_flagged", "n_units", "flagged_share"] and list(report["columns_all"]) == ["n_units_flagged_all", "flagged_share_all"]
    assert set(report["columns"]) | set(report["columns_all"]) <= set(CFG["outputs"]["compare_note"]["new_columns"])
    texts = [x for d in dicts(CFG) for v in d.values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)]
    assert len([x for x in texts if "không kết luận" in x and "chưa kết luận" in x]) == 1


def test_holm_impl_exists():
    module, name = CFG["reporting"]["compare_tests"]["holm_impl"].rsplit(".", 1)
    assert callable(getattr(importlib.import_module(module), name))


def test_expected_rows_follow_from_config():
    pre, exp = CFG["pre_registration_counts"], CFG["outputs"]["expected_rows"]
    cols = [pre["columns"].index(name) for name in ("v4_n_marks", "w1_n_valid_days")]
    units = sum(row[c] for row in pre["rows"] for c in cols)
    n_seeds = len(lookup(json.loads((ROOT / CFG["clustering"]["seeds"]["file"]).read_text(encoding="utf-8")), CFG["clustering"]["seeds"]["key"]))
    base = sum(len(method["grid"]["configs"]) for method in CFG["methods"].values()) + 1  # lưới và coRT_repo
    cells = len(pre["rows"]) * len(CFG["protocols"]["modes"])
    n_campaigns, loco = cells // 4, SV["b2_loco"]["params"]
    expected = dict(n_units=units, flag_summary=units * (base + 1), na_cells=(base + 1) * cells, per_unit=units * (base * (n_seeds + 1) + n_seeds), loco_choice=sum(map(len, loco["pools"].values())) * cells, compare=(len(SV["comparison"]["params"]["pairs"]) + 1) * cells + 2 * 2 * n_campaigns + 2, g_excess=(len(loco["names"]) + 2 * base + 1) * cells, raw_weight_dist=cells)
    assert {key: item["value"] for key, item in exp.items() if key != "note"} == expected


def test_by_design_expected_matches_code():
    k_c = json.loads((ROOT / "configs/t9c/vc.json").read_text(encoding="utf-8"))["k_c"]
    campaigns, grid = CFG["campaigns_main"] + CFG["campaigns_descriptive"], CFG["methods"]["hashtag_seq"]["grid"]["L"]
    actual = {(c, p, m, L) for c in campaigns for p in CFG["protocols"]["streams"] for m in CFG["protocols"]["modes"] for L in grid if na_by_design("hashtag_seq", {"L": L}, p, k_c[c])}
    expected = SV["empty_flag_rule"]["by_design_expected"]
    assert actual == {tuple(cell) for cell in expected["cells"]} and len(actual) == len(expected["cells"]) == expected["n"] == 8
