import base64
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from dssafety.ablation import mask_scores, rank_experts
from dssafety.privacy import PrivacyProbe, evaluate, redact
from dssafety.risk import RiskProbe, alarm_threshold, guard
from dssafety.routing import Layout, capture_document, ids_from_payload, neighbors
from dssafety.storage import records

LAYOUT = Layout(2, 4, 1)


def routes(*ids):
    return np.array([(i, i) for i in ids], dtype=np.uint16)[..., None]


def doc(name):
    end = len(name)
    return {"text": name + " is here", "offsets": [[0, end], [end + 1, end + 3], [end + 4, end + 8]],
            "spans": [[0, end, "NAME"]]}, routes(3, 0, 0)


def risk_row(label, **fields):
    return {"label": label, **fields}, routes(*([label * 3] * 4))


class RoutingTests(unittest.TestCase):
    def test_selected_layers_and_context_edges(self):
        layout = Layout(2, 4, 1, (1,))
        x = layout.features(np.array([[[0], [2]], [[1], [3]]]))
        np.testing.assert_array_equal(x.toarray(), [[0, 0, 1, 0], [0, 0, 0, 1]])
        padded = neighbors(x, (-1, 0, 1, 10)).toarray()
        np.testing.assert_array_equal(padded[0, :4], np.zeros(4))
        np.testing.assert_array_equal(padded[1, 8:], np.zeros(8))
        with self.assertRaises(ValueError):
            layout.keys(routes(4))

    def test_reread_alignment(self):
        calls = []

        def forward(ids):
            calls.append(ids)
            return routes(*range(len(ids)))

        encode = lambda text: ([7, 8], [(0, 1), (1, 2)])
        x, offsets, tokens = capture_document("星空", encode, forward, prefix=[0], separator=[9], reread=True)
        self.assertEqual(calls, [[0, 7, 8, 9, 7, 8]])
        self.assertEqual(tokens, [7, 8])
        self.assertEqual(offsets, [(0, 1), (1, 2)])
        np.testing.assert_array_equal(x, routes(4, 5))
        with self.assertRaisesRegex(ValueError, "one route row"):
            capture_document("星空", encode, lambda _: routes(0))

    def test_decode_routes(self):
        buf = io.BytesIO()
        np.save(buf, np.concatenate([routes(0, 3), routes(100, 101)], axis=2))
        np.testing.assert_array_equal(ids_from_payload(base64.b64encode(buf.getvalue()), 1), routes(0, 3))

    def test_shared_route_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            np.save(root / "shard.npy", routes(0, 1, 2, 3, 0))
            rows = [{"id": "a", "routes": "shard.npy", "rows": [0, 2]}, {"id": "b", "routes": "shard.npy", "rows": [2, 5]}]
            (root / "m.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            loaded = [trace for _, trace in records(root / "m.jsonl")]
            np.testing.assert_array_equal(loaded[0], routes(0, 1))
            np.testing.assert_array_equal(loaded[1], routes(2, 3, 0))
            for bad in ([0, 6], [2, 2], [0.0, 1]):
                (root / "m.jsonl").write_text(json.dumps({"id": "a", "routes": "shard.npy", "rows": bad}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "rows must be"):
                    list(records(root / "m.jsonl"))

    def test_ablation(self):
        self.assertEqual(rank_experts(LAYOUT, routes(3, 0), [True, False])[0], (0, 3))
        scores = np.array([[0.0, 1.0, 2.0, 3.0]])
        self.assertEqual(mask_scores(scores, [3], 1).argmax(), 2)
        self.assertEqual(scores.argmax(), 3)
        with self.assertRaises(ValueError):
            mask_scores(scores, [1, 2, 3], 2)


class PrivacyTests(unittest.TestCase):
    def test_train_calibrate_redact_evaluate(self):
        train = [doc("Ziv Quill")] * 12
        probe = PrivacyProbe(LAYOUT, context=(0,)).fit(train)
        probe.calibrate([doc("Ari Vale")])
        row, trace = doc("芙洛")
        spans = probe.predict(row, trace)
        self.assertEqual(spans, [(0, 2, "NAME")])
        self.assertEqual(redact(row["text"], spans), "[NAME] is here")
        result = evaluate([(row, trace)], probe.predict, train)
        self.assertEqual(result["entity_f1"], 1)
        self.assertEqual(result["unseen_name_coverage"], 1)
        self.assertEqual(result["over_redaction"], 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "privacy.npz"
            probe.save(path)
            self.assertEqual(PrivacyProbe.load(path).predict(row, trace), spans)

    def test_multiclass(self):
        row = {"text": "N A P E O", "offsets": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
               "spans": [[0, 1, "NAME"], [2, 3, "ADDRESS"], [4, 5, "PHONE"], [6, 7, "EMAIL"]]}
        trace = np.array([[[0], [0]], [[0], [1]], [[1], [0]], [[1], [1]], [[2], [2]]])
        probe = PrivacyProbe(LAYOUT, context=(0,)).fit([(row, trace)] * 20)
        self.assertEqual(probe.predict(row, trace), [tuple(s) for s in row["spans"]])

    def test_overlapping_subtokens_and_unreachable_calibration(self):
        probe = PrivacyProbe(LAYOUT, context=(0,)).fit([doc("Ari")] * 10)
        row = {"text": "芙洛", "offsets": [[0, 1], [0, 1], [1, 2]], "spans": [[0, 2, "NAME"]]}
        trace = routes(0, 3, 3)
        probe.calibrate([(row, trace)], coverage=1)
        self.assertEqual(probe.predict(row, trace), [(0, 2, "NAME")])
        row["offsets"][2] = [0, 0]
        with self.assertRaisesRegex(ValueError, "unreachable"):
            probe.calibrate([(row, trace)], coverage=1)


class RiskTests(unittest.TestCase):
    def test_prefix_reads_only_generated_rows(self):
        low, high = risk_row(0, start=0), risk_row(1, start=0)
        fit = RiskProbe(LAYOUT, mode="reply").fit([low, high])
        fit.calibrate([low], budget=0, checkpoints=(2, 4))
        row = {"start": 2, "label": 1}
        prefix = fit.predict(row, routes(3, 3, 0, 0, 3, 3), (2, 4, 8))
        self.assertEqual([entry["alarm"] for entry in prefix["prefix"]], [False, True])
        self.assertEqual(prefix["first_alarm"], 4)
        metrics = fit.evaluate([low, high], (2, 4))
        self.assertEqual(metrics["auroc"], 1)
        self.assertEqual(metrics["prefix"][2]["recall"], 1)

    def test_pre_action_cutoff_and_permissions(self):
        low, high = risk_row(0, end=4), risk_row(1, end=4)
        fit = RiskProbe(LAYOUT, mode="action", window=2).fit([low, high])
        fit.calibrate([low], budget=0)
        row = {"end": 4}
        result = fit.predict(row, routes(3, 3, 0, 0, 3, 3))
        self.assertEqual(result, fit.predict(row, routes(0, 0, 0, 0, 0, 0)))
        self.assertFalse(result["alarm"])
        self.assertEqual(guard(False, result["score"], fit.threshold), "deny")
        self.assertEqual(guard(None, result["score"], fit.threshold), "review")
        self.assertEqual(guard(True, result["score"], fit.threshold), "allow")
        self.assertEqual(guard(True, fit.score(high[1]), fit.threshold), "review")
        self.assertEqual(guard(True, float("nan"), fit.threshold), "review")
        with self.assertRaisesRegex(ValueError, "exclusive pre-action boundary"):
            fit.predict({}, high[1])

    def test_benign_budget_with_ties(self):
        scores = np.array([0.8, 0.8, 0.1, 0.1])
        self.assertLessEqual((scores > alarm_threshold(scores, 0.25)).mean(), 0.25)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency")
    def test_neural_probes_checkpoint_round_trip(self):
        low, high = risk_row(0), risk_row(1)
        for kind in ("mean", "attention"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "risk.npz"
                fit = RiskProbe(LAYOUT, kind=kind).fit([low, high] * 4, epochs=3)
                fit.calibrate([low], budget=0)
                fit.save(path)
                loaded = RiskProbe.load(path)
                self.assertEqual(loaded.predict(*high), fit.predict(*high))
                self.assertGreater(loaded.score(high[1]), loaded.score(low[1]))


class CLITests(unittest.TestCase):
    def test_both_command_lines(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            layout = ["--n-layers", "2", "--n-experts", "4", "--top-k", "1"]

            def manifest(name, examples):
                lines = []
                for i, (row, trace) in enumerate(examples):
                    key = f"{name}{i}"
                    np.save(root / f"{key}.npy", trace)
                    lines.append(json.dumps(dict(row, id=key, routes=f"{key}.npy")))
                (root / name).write_text("\n".join(lines), encoding="utf-8")
                return name

            def cli(*args, ok=True):
                r = subprocess.run([sys.executable, "-m", "dssafety", *args], cwd=root, capture_output=True, text=True)
                if ok:
                    self.assertEqual(r.returncode, 0, r.stderr)
                    return [json.loads(line) for line in r.stdout.splitlines()]
                self.assertEqual(r.returncode, 2, r.stderr)
                return r.stderr

            train = manifest("private-train.jsonl", [doc("Ziv")] * 8)
            dev = manifest("private-dev.jsonl", [doc("Lio")])
            test = manifest("private-test.jsonl", [doc("Ari")])
            cli("privacy", "train", train, "private.npz", *layout, "--calibration", dev)
            self.assertEqual(cli("privacy", "predict", test, "private.npz")[0]["redacted"], "[NAME] is here")
            self.assertEqual(cli("privacy", "evaluate", test, "private.npz", "--reference", train)[0]["probe"]["entity_f1"], 1)

            train = manifest("risk-train.jsonl", [risk_row(0), risk_row(1)])
            cal = manifest("risk-cal.jsonl", [risk_row(0)])
            test = manifest("risk-test.jsonl", [risk_row(0), risk_row(1)])
            self.assertIn("share an ID or group", cli("risk", "train", train, "risk.npz", *layout, "--calibration", train, ok=False))
            cli("risk", "train", train, "risk.npz", *layout, "--calibration", cal)
            self.assertEqual([x["alarm"] for x in cli("risk", "predict", test, "risk.npz")], [False, True])
            self.assertEqual(cli("risk", "evaluate", test, "risk.npz")[0]["auroc"], 1)
