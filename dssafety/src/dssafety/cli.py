import argparse
import json
from pathlib import Path

from . import privacy
from .risk import RiskProbe
from .routing import Layout
from .storage import disjoint, records


def _ints(value):
    try:
        return tuple(int(n) for n in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc


def _parser():
    parser = argparse.ArgumentParser(description="Train and apply MoE routing readouts.")
    tasks = parser.add_subparsers(dest="task", required=True)
    for task in ("privacy", "risk"):
        commands = tasks.add_parser(task).add_subparsers(dest="command", required=True)
        train = commands.add_parser("train", help="fit and save a probe")
        train.add_argument("manifest", type=Path)
        train.add_argument("model", type=Path)
        train.add_argument("--calibration", type=Path, required=task == "risk")
        train.add_argument("--n-layers", type=int, required=True)
        train.add_argument("--n-experts", type=int, required=True)
        train.add_argument("--top-k", type=int, required=True)
        train.add_argument("--layers", type=_ints, default=())
        if task == "privacy":
            train.add_argument("--reading", choices=("single", "reread"), default="single")
            train.add_argument("--context", type=_ints, default=(-1, 0))
            train.add_argument("--vocab", type=int, help="train a token-ID baseline of this vocabulary size")
            train.add_argument("--coverage", type=float, default=0.99, help="target name coverage on calibration data")
        else:
            train.add_argument("--mode", choices=("text", "reply", "action"), default="text")
            train.add_argument("--kind", choices=("linear", "mean", "attention"), default="linear")
            train.add_argument("--window", type=int, default=512, help="maximum lookback for action mode")
            train.add_argument("--epochs", type=int, default=10, help="neural training epochs")
            train.add_argument("--budget", type=float, default=0.055, help="calibration false-alarm budget")
            train.add_argument("--prefixes", type=_ints, default=(), help="calibrate each reply prefix length")
        for command in ("predict", "evaluate"):
            sub = commands.add_parser(command)
            sub.add_argument("manifest", type=Path)
            sub.add_argument("model", type=Path)
            if task == "privacy" and command == "evaluate":
                sub.add_argument("--reference", type=Path, help="training manifest for unseen-name coverage")
                sub.add_argument("--regex", action="store_true", help="also report the phone/email baseline")
            if task == "risk":
                sub.add_argument("--prefixes", type=_ints, default=None, help="prefix lengths to score")
                sub.add_argument("--shared-cutoff", action="store_true", help="apply the full-reply cutoff to prefixes")
    return parser


def _train(a):
    if a.model.exists():
        raise ValueError("model output already exists; choose a new path")
    layout = Layout(a.n_layers, a.n_experts, a.top_k, a.layers)
    train = list(records(a.manifest))
    cal = list(records(a.calibration)) if a.calibration else []
    disjoint(train, cal)
    if a.task == "privacy":
        probe = privacy.PrivacyProbe(layout, context=a.context, reading=a.reading, vocab=a.vocab).fit(train)
        if cal:
            probe.calibrate(cal, coverage=a.coverage)
    else:
        probe = RiskProbe(layout, mode=a.mode, kind=a.kind, window=a.window).fit(train, epochs=a.epochs)
        probe.calibrate(cal, budget=a.budget, checkpoints=a.prefixes)
    probe.save(a.model)


def _emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _run(a):
    if a.command == "train":
        return _train(a)
    if a.task == "privacy":
        probe = privacy.PrivacyProbe.load(a.model)
        if a.command == "predict":
            for row, routes in records(a.manifest):
                spans = probe.predict(row, routes)
                _emit({"id": row["id"], "spans": spans, "redacted": privacy.redact(row["text"], spans)})
        else:
            ref = list(records(a.reference)) if a.reference else None
            if ref:
                disjoint(ref, records(a.manifest))
            result = {"probe": privacy.evaluate(records(a.manifest), probe.predict, ref)}
            if a.regex:
                result["regex"] = privacy.evaluate(records(a.manifest), lambda row, _: privacy.regex_spans(row["text"]), ref)
            _emit(result)
    else:
        probe = RiskProbe.load(a.model)
        checkpoints = tuple(probe.prefix_thresholds) if a.prefixes is None else a.prefixes
        kwargs = {"checkpoints": checkpoints, "shared": a.shared_cutoff}
        if a.command == "predict":
            for row, routes in records(a.manifest):
                _emit({"id": row["id"], **probe.predict(row, routes, **kwargs)})
        else:
            _emit(probe.evaluate(records(a.manifest), **kwargs))


def main():
    parser = _parser()
    try:
        _run(parser.parse_args())
    except (ImportError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"dssafety: {exc}\n")
