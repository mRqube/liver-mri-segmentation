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
    count: np.ndarray = field(init=False)
    sum_prob: np.ndarray = field(init=False)
    sum_pos: np.ndarray = field(init=False)
    sq_err: float = 0.0

    def __post_init__(self) -> None:
        self.count = np.zeros(self.n_bins, np.int64)
        self.sum_prob = np.zeros(self.n_bins)
        self.sum_pos = np.zeros(self.n_bins)

    def add(self, prob: np.ndarray, target: np.ndarray, where: np.ndarray | None = None) -> None:
        """Accumulate pixels; ``where`` optionally restricts them to a region."""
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
        """Number of pixels added."""
        return int(self.count.sum())

    @property
    def mean_prob(self) -> np.ndarray:
        """Mean predicted probability per bin (NaN for empty bins)."""
        return np.divide(self.sum_prob, self.count, out=np.full(self.n_bins, np.nan), where=self.count > 0)

    @property
    def frequency(self) -> np.ndarray:
        """Observed liver frequency per bin (NaN for empty bins)."""
        return np.divide(self.sum_pos, self.count, out=np.full(self.n_bins, np.nan), where=self.count > 0)

    @property
    def ece(self) -> float:
        """Expected calibration error."""
        ok = self.count > 0
        return float((self.count[ok] / self.n * np.abs(self.frequency[ok] - self.mean_prob[ok])).sum())

    @property
    def brier(self) -> float:
        """Mean squared error of the probability (Brier score)."""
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


# ----------------------------------------------------------------------------- per-patient overlap and surface


def pooled_dice(pred: np.ndarray, gt: np.ndarray, gid: np.ndarray) -> np.ndarray:
    """Per-patient Dice with intersection and sizes pooled over all of a patient's slices.

    ``pred`` and ``gt`` are boolean stacks (N, H, W); ``gid`` gives the patient index of each slice.
    Patients without any ground-truth liver get NaN.
    """
    n = int(gid.max()) + 1
    inter = np.bincount(gid, weights=(pred & gt).sum((1, 2)), minlength=n)
    ps = np.bincount(gid, weights=pred.sum((1, 2)), minlength=n)
    gs = np.bincount(gid, weights=gt.sum((1, 2)), minlength=n)
    return np.where(gs > 0, 2 * inter / (ps + gs + 1e-9), np.nan)


def _surface(b: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return b & ~ndimage.binary_erosion(b) if b.any() else b


def surface_distances(pred: np.ndarray, gt: np.ndarray, gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-patient HD95 and ASSD in pixels, from in-plane (2D) surface distances pooled over slices.

    HD95 is the larger of the two directed 95th percentiles; ASSD is the mean of all surface distances in
    both directions. A slice where only one of prediction and ground truth contains liver adds the image
    diagonal (worst case) in both directions; slices where neither does are skipped.
    """
    from scipy import ndimage

    n = int(gid.max()) + 1
    d_pg: list[list] = [[] for _ in range(n)]
    d_gp: list[list] = [[] for _ in range(n)]
    worst = float(np.hypot(*pred.shape[1:]))
    for p, g, k in zip(pred, gt, gid, strict=True):
        if not p.any() and not g.any():
            continue
        if not p.any() or not g.any():
            d_pg[k].append([worst])
            d_gp[k].append([worst])
            continue
        sp, sg = _surface(p), _surface(g)
        d_pg[k].append(ndimage.distance_transform_edt(~sg)[sp])
        d_gp[k].append(ndimage.distance_transform_edt(~sp)[sg])
    hd, asd = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        if d_pg[k]:
            a, b = np.concatenate(d_pg[k]), np.concatenate(d_gp[k])
            hd[k] = max(np.percentile(a, 95), np.percentile(b, 95))
            asd[k] = np.concatenate([a, b]).mean()
    return hd, asd


# ----------------------------------------------------------------------------- statistics


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of ``x`` and its percentile-bootstrap (1 - alpha) confidence interval, resampling patients."""
    x = np.asarray(x, float)
    idx = np.random.RandomState(seed).randint(0, len(x), (n_boot, len(x)))
    boots = x[idx].mean(1)
    return (
        float(x.mean()),
        float(np.percentile(boots, 100 * alpha / 2)),
        float(np.percentile(boots, 100 * (1 - alpha / 2))),
    )


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired comparison of ``b`` minus ``a`` over the same patients: mean difference, bootstrap 95 % CI and
    two-sided Wilcoxon signed-rank p-value."""
    from scipy import stats

    a, b = np.asarray(a, float), np.asarray(b, float)
    diff, lo, hi = bootstrap_ci(b - a, n_boot, seed)
    if np.allclose(a, b):
        p = float("nan")  # no differences to rank
    else:
        p = float(stats.wilcoxon(b, a).pvalue)
    return {
        "mean_diff": diff,
        "ci_low": lo,
        "ci_high": hi,
        "wilcoxon_p": p,
        "n": int(len(a)),
        "b_better": int((b > a).sum()),
        "a_better": int((a > b).sum()),
    }
