"""Token readout and character-level redaction."""

import math
import re

import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from .routing import neighbors
from .storage import restore, save

LABELS = ("O", "NAME", "ADDRESS", "PHONE", "EMAIL")
_REGEX = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    "PHONE": re.compile(r"(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)"),
}


def _spans(row):
    if "spans" not in row:
        raise ValueError("labeled documents need a spans field (use [] if empty)")
    text = row["text"]
    spans = []
    last = 0
    for start, end, label in sorted(row["spans"]):
        if (type(start) is not int or type(end) is not int or not last <= start < end <= len(text)
                or label not in LABELS[1:] or text[start].isspace() or text[end - 1].isspace()):
            raise ValueError("spans must be valid, nonoverlapping, trimmed [start, end, label] triples")
        spans.append((start, end, label))
        last = end
    return spans


def _offsets(row, n):
    text = row["text"]
    offsets = np.asarray(row["offsets"])
    if (not isinstance(text, str) or n < 1 or offsets.shape != (n, 2) or offsets.dtype.kind not in "iu"
            or np.any(offsets < 0) or np.any(offsets > len(text))
            or np.any(offsets[:, 0] > offsets[:, 1])):
        raise ValueError("need one bounded character offset pair per routed token")
    return offsets


def _labels(row, offsets):
    out = np.zeros(len(offsets), dtype=int)
    for start, end, label in _spans(row):
        hit = (offsets[:, 0] < end) & (offsets[:, 1] > start) & (offsets[:, 0] < offsets[:, 1])
        # One token can straddle two annotations: keep the first overlap.
        out[hit & (out == 0)] = LABELS.index(label)
    return out


def _characters(n, offsets, score, classes):
    best = np.full(n, -1.0)
    tags = np.zeros(n, dtype=int)
    for (start, end), s, c in zip(offsets, score, classes):
        # Some tokenizers assign the same character to multiple sub-tokens.
        segment = best[start:end]
        better = s > segment
        segment[better] = s
        tags[start:end][better] = c
    return best, tags


def _decode(text, tags):
    spans = []
    for match in re.finditer(r"\S", text):
        start, end = match.span()
        if not tags[start]:
            continue
        label = LABELS[tags[start]]
        if spans and spans[-1][2] == label and not text[spans[-1][1]:start].strip():
            spans[-1] = (spans[-1][0], end, label)
        else:
            spans.append((start, end, label))
    return spans


def redact(text, spans):
    parts = []
    prev = 0
    for start, end, label in spans:
        parts.extend((text[prev:start], f"[{label}]"))
        prev = end
    return "".join(parts) + text[prev:]


class PrivacyProbe:
    def __init__(self, layout, *, context=(-1, 0), reading="single", vocab=None, threshold=None):
        self.layout = layout
        self.context = tuple(context)
        self.reading = reading
        self.vocab = vocab
        self.threshold = threshold
        if not self.context or len(set(self.context)) != len(self.context) or 0 not in self.context:
            raise ValueError("context must contain unique offsets including zero")
        if reading not in ("single", "reread") or (vocab is not None and vocab < 1):
            raise ValueError("invalid reading mode or vocabulary size")

    def _features(self, row, routes):
        if row.get("reading", "single") != self.reading:
            raise ValueError(f"document reading must be {self.reading!r}")
        offsets = _offsets(row, len(routes))
        if self.vocab is None:
            x = self.layout.features(routes)
        else:
            ids = np.asarray(row["tokens"])
            if (ids.shape != (len(routes),) or ids.dtype.kind not in "iu"
                    or np.any(ids < 0) or np.any(ids >= self.vocab)):
                raise ValueError("token IDs must align with routes and fit inside the vocabulary")
            x = sparse.csr_matrix((np.ones(len(ids), np.float32), (np.arange(len(ids)), ids)),
                                  shape=(len(ids), self.vocab))
        return neighbors(x, self.context), offsets

    def fit(self, documents, *, regularization=0.03):
        blocks, labels = [], []
        for row, routes in documents:
            x, offsets = self._features(row, routes)
            blocks.append(x)
            labels.append(_labels(row, offsets))
        y = np.concatenate(labels)
        if 0 not in y or not np.any(y):
            raise ValueError("training needs both ordinary and PII tokens")
        model = LogisticRegression(C=regularization, max_iter=500).fit(sparse.vstack(blocks), y)
        self.classes, self.coef, self.bias = model.classes_, model.coef_, model.intercept_
        self.threshold = None
        return self

    def _probabilities(self, row, routes):
        x, offsets = self._features(row, routes)
        logits = x @ self.coef.T + self.bias
        if len(self.classes) == 2:
            logits = np.column_stack((np.zeros(x.shape[0]), logits[:, 0]))
        return offsets, softmax(logits, axis=1)

    def calibrate(self, documents, *, coverage=0.99):
        """Choose the highest P(PII) cutoff that covers enough dev-set names."""
        if not 0 < coverage <= 1:
            raise ValueError("coverage must be in (0, 1]")
        minima = []
        for row, routes in documents:
            text = row["text"]
            offsets, prob = self._probabilities(row, routes)
            scores, _ = _characters(len(text), offsets, 1 - prob[:, 0], np.ones(len(offsets), dtype=int))
            for start, end, label in _spans(row):
                if label == "NAME":
                    minima.append(min(scores[i] for i in range(start, end) if not text[i].isspace()))
        if not minima:
            raise ValueError("calibration needs annotated names")
        cutoff = sorted(minima, reverse=True)[math.ceil(coverage * len(minima)) - 1]
        if cutoff < 0:
            raise ValueError("requested coverage is unreachable with these token offsets")
        self.threshold = float(cutoff)
        return self.threshold

    def predict(self, row, routes):
        text = row["text"]
        offsets, prob = self._probabilities(row, routes)
        if self.threshold is None:
            ix = prob.argmax(axis=1)
        else:
            ix = np.where(1 - prob[:, 0] >= self.threshold, 1 + prob[:, 1:].argmax(axis=1), 0)
        _, tags = _characters(len(text), offsets, np.where(ix == 0, -1, 1 - prob[:, 0]), self.classes[ix])
        return _decode(text, tags)

    def save(self, path):
        save(path, "privacy", self.layout, dict(context=self.context, reading=self.reading,
             vocab=self.vocab, threshold=self.threshold), classes=self.classes, coef=self.coef, bias=self.bias)

    @classmethod
    def load(cls, path):
        task, layout, config, weights = restore(path)
        if task != "privacy":
            raise ValueError("not a privacy checkpoint")
        probe = cls(layout, **config)
        probe.classes, probe.coef, probe.bias = (weights[k] for k in ("classes", "coef", "bias"))
        return probe


def regex_spans(text):
    tags = np.zeros(len(text), dtype=int)
    for label in ("PHONE", "EMAIL"):
        for match in _REGEX[label].finditer(text):
            tags[match.start():match.end()] = LABELS.index(label)
    return _decode(text, tags)


def evaluate(documents, predict, reference=None):
    seen = None if reference is None else {
        row["text"][s:e].casefold() for row, _ in reference for s, e, c in _spans(row) if c == "NAME"
    }
    tp = fp = fn = novel = covered = plain = hidden = 0
    for row, routes in documents:
        text = row["text"]
        gold, pred = set(_spans(row)), set(predict(row, routes))
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        mask = np.zeros(len(text), dtype=bool)
        for start, end, _ in pred:
            mask[start:end] = True
        ordinary = np.array([not c.isspace() for c in text], dtype=bool)
        for s, e, c in gold:
            if c == "NAME" and seen is not None and text[s:e].casefold() not in seen:
                novel += 1
                covered += bool(mask[s:e][ordinary[s:e]].all())
            ordinary[s:e] = False
        plain += int(ordinary.sum())
        hidden += int((mask & ordinary).sum())
    return {"entity_f1": 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else None,
            "unseen_name_coverage": covered / novel if novel else None, "unseen_names": novel,
            "over_redaction": hidden / plain if plain else None}
