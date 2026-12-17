"""Evaluation metrics: overlap, calibration (reliability diagram, ECE, Brier) and ranking."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .inference import dice  # noqa: F401 - re-exported


@dataclass
class Reliability:
    """Accumulates pixel-wise calibration statistics in equal-width probability bins.

    Pixels can be added slice by slice, so whole datasets fit in memory. ``ece`` is the usual expected
    calibration error for the positive (liver) class: sum over bins of |frequency - mean probability|,
    weighted by the share of pixels in the bin.
    """

    n_bins: int = 15
    count: np.ndarray = field(default=None)
    sum_prob: np.ndarray = field(default=None)
    sum_pos: np.ndarray = field(default=None)
    sq_err: float = 0.0

    def __post_init__(self):
        self.count = np.zeros(self.n_bins, np.int64)
        self.sum_prob = np.zeros(self.n_bins)
        self.sum_pos = np.zeros(self.n_bins)

    def add(self, prob: np.ndarray, target: np.ndarray, where: np.ndarray | None = None) -> None:
        p = prob.ravel().astype(np.float64)
        t = target.ravel().astype(np.float64)
        if where is not None:
            w = where.ravel().astype(bool)
            p, t = p[w], t[w]
        b = np.minimum((p * self.n_bins).astype(int), self.n_bins - 1)
        self.count += np.bincount(b, minlength=self.n_bins)
        self.sum_prob += np.bincount(b, weights=p, minlength=self.n_bins)
        self.sum_pos += np.bincount(b, weights=t, minlength=self.n_bins)
        self.sq_err += float(((p - t) ** 2).sum())

    @property
    def n(self) -> int:
        return int(self.count.sum())

    @property
    def mean_prob(self) -> np.ndarray:
        return np.divide(self.sum_prob, self.count, out=np.full(self.n_bins, np.nan), where=self.count > 0)

    @property
    def frequency(self) -> np.ndarray:
        return np.divide(self.sum_pos, self.count, out=np.full(self.n_bins, np.nan), where=self.count > 0)

    @property
    def ece(self) -> float:
        ok = self.count > 0
        return float((self.count[ok] / self.n * np.abs(self.frequency[ok] - self.mean_prob[ok])).sum())

    @property
    def brier(self) -> float:
        return self.sq_err / max(self.n, 1)


def roc_auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties counted half). ``label`` is 1 for positives."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.r_[pos, neg], kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.r_[pos, neg][order]
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
