"""Ghép khối lượng cho W1-VM và SIM-vol (configs/w1_vm.json, khối matching): bớt bài ngẫu nhiên trong từng ngày để hai nhóm có cùng phân phối số bài, không loại tài khoản nào.

Nhãn chỉ dùng ở bước dựng dữ liệu này; detector không thấy nhãn.
"""
import numpy as np
import pandas as pd


def match_volume(stream_d, rng):
    """Một ngày: tài khoản ở phân vị p của nhóm mình giữ ngẫu nhiên min(số bài của mình, số bài ở phân vị p của nhóm kia)."""
    users = stream_d.groupby("accountid")
    n, ctrl = users.size(), users["is_control"].first()
    keep = pd.Series(0, index=n.index)
    for label in (False, True):
        x, y = n[ctrl.eq(label)], n[ctrl.ne(label)]
        order = np.lexsort((rng.random(len(x)), x.to_numpy()))  # hòa: thứ tự ngẫu nhiên
        p = np.empty(len(x))
        p[order] = (np.arange(len(x)) + 0.5) / len(x)
        other = np.quantile(y, p, method="inverted_cdf")
        keep[x.index] = np.minimum(x.to_numpy(), other).astype(int)
    draw = pd.Series(rng.random(len(stream_d)), index=stream_d.index)
    rank = draw.groupby(stream_d["accountid"]).rank(method="first")
    return stream_d.loc[rank.le(stream_d["accountid"].map(keep))]


def day_sizes(stream):
    """Số tài khoản (n_io, n_ctrl) của từng ngày."""
    users = stream.drop_duplicates(["day", "accountid"])
    return pd.DataFrame(dict(n_io=(~users["is_control"].astype(bool)).groupby(users["day"]).sum(), n_ctrl=users["is_control"].astype(bool).groupby(users["day"]).sum()))


def vm_stream(stream, seed, min_each=5, extra=()):
    """Ghép từng ngày có ≥ min_each tài khoản ở mỗi nhóm; ngày khác giữ nguyên. Khóa RNG = [seed, *extra, ngày]; mô phỏng truyền extra = (data seed,)."""
    if not stream.index.is_unique:
        raise ValueError("Luồng phải có chỉ số dòng duy nhất.")
    sizes, parts = day_sizes(stream).min(axis=1), []
    for day, part in stream.groupby("day", sort=True):
        if sizes[day] >= min_each:
            part = match_volume(part, np.random.default_rng([seed, *extra, pd.Timestamp(day).toordinal()]))
        parts.append(part)
    return pd.concat(parts)


def check_matched(before, after, min_each=5):
    """Mọi assert của khối matching trên một luồng đã ghép (trừ tính lặp lại, xem matched_stream)."""
    keys = ["accountid", "day"]
    old, new = before.groupby(keys).size(), after.groupby(keys).size()
    if not old.index.equals(new.index):
        raise AssertionError("Ghép khối lượng làm đổi tập (tài khoản, ngày).")
    if new.gt(old).any() or new.lt(1).any():
        raise AssertionError("Số bài mỗi tài khoản–ngày phải ≥ 1 và không tăng.")
    if not after["t_min"].is_monotonic_increasing:
        raise AssertionError("Luồng đã ghép không còn tăng theo t_min.")
    if not after.index.is_unique or not after.index.isin(before.index).all():
        raise AssertionError("Luồng đã ghép có dòng không thuộc luồng gốc.")
    a, b = day_sizes(before), day_sizes(after)
    if not a.equals(b):
        raise AssertionError("Ghép khối lượng làm đổi tập ngày hợp lệ.")
    small = a.index[a.min(axis=1).lt(min_each)]
    if not before.loc[before["day"].isin(small)].equals(after.loc[after["day"].isin(small)]):
        raise AssertionError("Ngày dưới min_each phải giữ nguyên từng dòng.")


def matched_stream(stream, seed, min_each=5, extra=()):
    """vm_stream kèm mọi assert, gồm chạy lại cùng seed cho cùng kết quả."""
    found = vm_stream(stream, seed, min_each, extra)
    check_matched(stream, found, min_each)
    if not vm_stream(stream, seed, min_each, extra).equals(found):
        raise AssertionError("Chạy lại cùng seed cho kết quả khác.")
    return found
