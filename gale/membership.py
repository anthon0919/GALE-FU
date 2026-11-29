"""Membership-inference AUC."""

from __future__ import annotations
import numpy as np


def rank_auc(member: np.ndarray, nonmember: np.ndarray) -> float:
    member = np.asarray(member, dtype=np.float64)
    nonmember = np.asarray(nonmember, dtype=np.float64)
    if member.ndim != 1 or nonmember.ndim != 1 or not len(member) or not len(nonmember):
        raise ValueError("member and nonmember scores must be non-empty one-dimensional arrays")
    if not np.isfinite(member).all() or not np.isfinite(nonmember).all():
        raise ValueError("MIA scores must be finite")
    values = np.concatenate([member, nonmember])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    n_pos, n_neg = len(member), len(nonmember)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
