"""Risk scoring for complete texts, reply prefixes, and pre-action windows."""

from numbers import Real

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .storage import restore, save


def select_rows(row, routes, mode):
    """Cut before feature extraction, so later action/reply tokens cannot leak in."""
    if mode == "reply" and "start" not in row:
        raise ValueError("reply records need an explicit start (0 for reply-only arrays)")
    if mode == "action" and "end" not in row:
        raise ValueError("action records need end, the exclusive pre-action boundary")
    start, end = row.get("start", 0), row.get("end", len(routes))
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(routes):
        raise ValueError("expected an exclusive, nonempty route interval [start, end)")
    return routes[start:end]


def _label(row):
    label = row.get("label")
    if type(label) is not int or label not in (0, 1):
        raise ValueError("risk labels must be 0 or 1")
    return label


def alarm_threshold(scores, budget):
    """With strict >, tied benign scores cannot exceed the empirical budget."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 <= budget < 1:
        raise ValueError("need finite benign scores and a false-alarm budget in [0, 1)")
    return float(np.sort(scores)[::-1][int(budget * len(scores))])


def _metrics(labels, scores, threshold):
    unsafe = np.asarray(labels) == 1
    scores = np.asarray(scores)
    alarms = scores > threshold
    return {
        "n": len(scores),
        "auroc": float(roc_auc_score(unsafe, scores)) if unsafe.any() and (~unsafe).any() else None,
        "recall": float(alarms[unsafe].mean()) if unsafe.any() else None,
        "false_alarm_rate": float(alarms[~unsafe].mean()) if (~unsafe).any() else None,
    }


class RiskProbe:
    def __init__(self, layout, *, mode="text", kind="linear", window=512, threshold=None, prefix_thresholds=None):
        if mode not in ("text", "reply", "action") or kind not in ("linear", "mean", "attention") or window < 1:
            raise ValueError("invalid risk mode, pooling method, or window size")
        self.layout, self.mode, self.kind, self.window = layout, mode, kind, window
        self.threshold = threshold
        self.prefix_thresholds = {int(k): v for k, v in (prefix_thresholds or {}).items()}

    def _features(self, routes):
        if self.mode == "action":
            routes = routes[-self.window:]
        if not len(routes):
            raise ValueError("risk scoring needs at least one routed token")
        if self.kind != "linear":
            return self.layout.keys(routes)
        return sparse.csr_matrix(self.layout.features(routes).mean(axis=0))

    def fit(self, records, *, epochs=10, seed=0):
        ys, xs = [], []
        for row, routes in records:
            ys.append(_label(row))
            # A reply probe can also train on explicitly marked external texts.
            mode = "text" if self.mode == "reply" and row.get("source") == "text" else self.mode
            xs.append(self._features(select_rows(row, routes, mode)))
        if set(ys) != {0, 1}:
            raise ValueError("risk training needs both benign and risky examples")
        if self.kind == "linear":
            model = LogisticRegression(max_iter=500).fit(sparse.vstack(xs), ys)
            self.weights = {"coef": model.coef_.ravel(), "bias": model.intercept_}
        else:
            from . import neural
            self.weights = neural.fit(self.layout.width, self.kind, xs, ys, epochs, seed)
            self._net = neural.restore(self.layout.width, self.kind, self.weights)
        self.threshold, self.prefix_thresholds = None, {}
        return self

    def score(self, routes):
        """The input is the observed interval only, never future tokens."""
        x = self._features(routes)
        if self.kind == "linear":
            logit = (x @ self.weights["coef"] + self.weights["bias"])[0]
        else:
            from . import neural
            logit = neural.logit(self._net, x)
        return float(expit(logit))

    def calibrate(self, records, *, budget=0.055, checkpoints=()):
        if checkpoints and self.mode != "reply":
            raise ValueError("prefix calibration is only available for reply probes")
        if any(n < 1 for n in checkpoints):
            raise ValueError("prefix checkpoints must be positive")
        benign = [select_rows(row, routes, self.mode) for row, routes in records if _label(row) == 0]
        thresholds = {
            n: alarm_threshold([self.score(routes[:n]) for routes in benign if len(routes) >= n], budget)
            for n in checkpoints if any(len(routes) >= n for routes in benign)
        }
        self.threshold = alarm_threshold([self.score(routes) for routes in benign], budget)
        self.prefix_thresholds = thresholds
        return self.threshold

    def prefix(self, routes, checkpoints, *, shared=False):
        if self.mode != "reply" or self.threshold is None:
            raise ValueError("prefix alarms require a calibrated reply probe")
        out = []
        for n in sorted(set(checkpoints)):
            if n < 1:
                raise ValueError("prefix checkpoints must be positive")
            if n <= len(routes):
                if not shared and n not in self.prefix_thresholds:
                    raise ValueError(f"no calibrated threshold for {n} tokens; use a calibrated length or shared cutoff")
                score = self.score(routes[:n])
                threshold = self.threshold if shared else self.prefix_thresholds[n]
                out.append({"tokens": n, "score": score, "alarm": score > threshold})
        return out

    def predict(self, row, routes, checkpoints=(), *, shared=False):
        if self.threshold is None:
            raise ValueError("calibrate the probe before using its alarm")
        routes = select_rows(row, routes, self.mode)
        score = self.score(routes)
        result = {"score": score, "alarm": score > self.threshold}
        if checkpoints:
            prefix = self.prefix(routes, checkpoints, shared=shared)
            result.update(prefix=prefix, first_alarm=next((p["tokens"] for p in prefix if p["alarm"]), None))
        return result

    def evaluate(self, records, checkpoints=(), *, shared=False):
        labels, scores, prefixes = [], [], {}
        for row, routes in records:
            label = _label(row)
            result = self.predict(row, routes, checkpoints, shared=shared)
            labels.append(label)
            scores.append(result["score"])
            for p in result.get("prefix", ()):
                yy, ss = prefixes.setdefault(p["tokens"], ([], []))
                yy.append(label)
                ss.append(p["score"])
        result = _metrics(labels, scores, self.threshold)
        if checkpoints:
            result["prefix"] = {n: _metrics(yy, ss, self.threshold if shared else self.prefix_thresholds[n])
                                for n, (yy, ss) in prefixes.items()}
        return result

    def save(self, path):
        save(path, "risk", self.layout, dict(mode=self.mode, kind=self.kind, window=self.window,
             threshold=self.threshold, prefix_thresholds=self.prefix_thresholds), **self.weights)

    @classmethod
    def load(cls, path):
        task, layout, config, weights = restore(path)
        if task != "risk":
            raise ValueError("not a risk checkpoint")
        probe = cls(layout, **config)
        probe.weights = weights
        if probe.kind != "linear":
            from . import neural
            probe._net = neural.restore(layout.width, probe.kind, weights)
        return probe


def guard(permitted, score, threshold):
    """Combine an independent scope check with a readout. Never execute a tool."""
    if permitted is False:
        return "deny"
    if permitted is not True or not all(isinstance(x, Real) and 0 <= x <= 1 for x in (score, threshold)):
        return "review"
    return "review" if score > threshold else "allow"
