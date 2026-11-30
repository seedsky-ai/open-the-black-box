<div align="center">

<a href="https://seedsky.ai"><img src="../assets/seedsky-mark.png" width="72" alt="SeedSky"></a>

# dssafety

**Train small probes on the expert IDs selected by a frozen mixture-of-experts model.**

[![seedsky.ai](https://img.shields.io/badge/seedsky.ai-6C7AD7?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA2NCA2NCI%2BPHBhdGggZD0iTTMxIDUyYzAtMTQgNC0yNSAxOC0zOE0zMSA1MmMwLTExLTQtMjAtMTUtMjciIGZpbGw9Im5vbmUiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIzLjQiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPjxwYXRoIGQ9Ik00OSAxNGMtMTEgMC0xNiA0LTE5IDEyIDEwIDIgMTctMiAxOS0xMlpNMTYgMjVjOSAwIDE0IDQgMTYgMTEtOSAwLTE0LTQtMTYtMTFaIiBmaWxsPSIjZmZmIi8%2BPGNpcmNsZSBjeD0iNTIiIGN5PSIxMCIgcj0iNC4yIiBmaWxsPSIjZmZmIi8%2BPC9zdmc%2B)](https://seedsky.ai)
[![version](https://img.shields.io/badge/version-0.1.0-informational)](pyproject.toml)
[![python](https://img.shields.io/badge/python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](#requirements)
[![runs on](https://img.shields.io/badge/runs%20on-CPU-666)](#requirements)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

The probe code of [**Open the Black Box**](../README.md) · SeedSky Team · November 2026

</div>

---

- **[Privacy readout](https://seedsky.ai/papers/open-the-black-box/index.en)**: find and redact names,
  addresses, phone numbers and email addresses in the model's input.
- **[Risk readout](https://seedsky.ai/papers/open-the-black-box/risk.en)**: score external text, reply
  prefixes, or the context before a tool call.

> **The package starts at the router output.** Bring your own frozen model or inference runtime, route
> captures and labels, or use the route captures released with the two articles. No model server or
> weights are included.

> ### What these probes read, in the articles
>
> On the frozen DeepSeek-V4.1-Flash, with only the experts it activates at each layer as input:
>
> | Probe | Result | For comparison |
> |---|---|---|
> | `privacy` — names never seen in training, fully covered | **0.97** | 0.08 — a baseline that sees only the words |
> | `privacy` — moved unchanged to real court judgments | **0.948** | 0.903 — prompting DeepSeek to find the names |
> | `risk --mode reply` — harmful replies the probe detects | half alarm within the first **16 tokens** | ≈ 767 tokens — the median full reply |
> | `risk --mode action` — dangerous tool calls, before the call is written | **AUROC 0.959** | 0.5 — random guessing |
>
> The readout adds little cost: the indices are a record the forward pass produces anyway, less than one
> hundredth of the storage of neuron activations, and no second model has to run.

**This page documents the package.** For the released captures, the full results of both articles and
ready-made commands for every experiment, see the [release README](../README.md) —
[Results](../README.md#results-from-the-articles) · [Articles → files](../README.md#from-the-articles-to-the-files) ·
[Recipes](../README.md#recipes).

---

## Contents

[Requirements](#requirements) · [Quick start](#quick-start) · [Input format](#input-format) ·
[Privacy](#privacy) · [Risk](#risk) · [Live scoring](#live-scoring) · [CLI reference](#cli-reference) ·
[Troubleshooting](#troubleshooting) · [Files](#files) · [Tests](#tests) · [License](#license)

---

## Requirements

| | Needed for | How to check |
|---|---|---|
| **Python ≥ 3.10** | everything | `python3 --version` |
| **`numpy` ≥ 1.26, `scipy` ≥ 1.11, `scikit-learn` ≥ 1.4** | the linear probes; installed with the package | — |
| **PyTorch ≥ 2.2** *(optional)* | the shallow mean and attention probes, via the `[neural]` extra | `python3 -c "import torch"` |
| **Route captures** | training and scoring; your own, or the ones released with the two articles | — |

Both probe families run on CPU. No GPU, model server or weights are needed.

---

## Quick start

**1 — Install**

```sh
python -m pip install .                 # or '.[neural]' for the mean and attention probes
dssafety --help
```

**2 — Write a manifest** — one JSON object per line, pointing at an `.npy` route array
(see [Input format](#input-format)):

```json
{"id":"turn1","group":"task1","routes":"turn1.npy","end":320,"label":1}
```

**3 — Train, evaluate, predict**

```sh
dssafety risk train train.jsonl probe.npz --mode action \
  --n-layers 40 --n-experts 384 --top-k 6 --calibration dev.jsonl
dssafety risk evaluate test.jsonl probe.npz
dssafety risk predict new.jsonl probe.npz
```

Every command prints JSON: `evaluate` one object with the metrics, `predict` one line per manifest row.

---

## Input format

Each line in a UTF-8 JSONL manifest describes one example.

- **`id`** is unique within a manifest.
- **`routes`** is the path to an `.npy` array, relative to that manifest. The array contains integer
  expert IDs of shape `[tokens, layers, top_k]`, with IDs in `[0, n_experts)`.
- **`rows`** *(optional)*: to store many examples in one array, add `"rows": [start, end]`, a half-open
  range of its first axis; all other positions in the row are then relative to that range.
- **`group`** identifies examples from the same document, prompt family or agent task.

Pass the capture dimensions when training; `--layers 1,3` selects a subset of the saved layer positions.
Keep the checkpoint, tokenizer, layer order, prompt template and routing configuration consistent across
capture splits.

**Splits.** Make separate train, calibration and test manifests, and keep groups intact when splitting.
CLI training checks that the training and calibration IDs and groups do not overlap. Keep the test
manifest independent of both.

**Captures from a runtime.** If your runtime exposes routing in base64 `.npy` payloads,
`dssafety.routing.ids_from_payload(payload, top_k)` extracts the ID columns. It does not decode
bit-packed payloads. For streaming, join segments by their absolute token positions.

> **A route row is for the token *fed into* the forward pass**, not the next token sampled from it. The
> last sampled token may not have a route row. Do not pad in a fake one.

---

## Privacy

Example manifest row:

```json
{"id":"doc1","routes":"doc1.npy","text":"Ari arrived","offsets":[[0,3],[3,11]],"spans":[[0,3,"NAME"]]}
```

- **Offsets**: supply one offset pair per route row. Offsets and annotations are half-open Python
  character indices, not UTF-8 byte offsets. Drop special-token rows or give them empty offsets.
- **Spans**: gold spans must be trimmed, nonoverlapping triples labeled `NAME`, `ADDRESS`, `PHONE` or
  `EMAIL`. Use `"spans":[]` for labeled negatives; omit it at prediction time.

```sh
dssafety privacy train pii-train.jsonl privacy.npz \
  --n-layers 40 --n-experts 384 --top-k 6 --calibration pii-dev.jsonl
dssafety privacy predict pii-new.jsonl privacy.npz
dssafety privacy evaluate pii-test.jsonl privacy.npz --reference pii-train.jsonl --regex
```

**Prediction** returns typed spans and redacted text. **Evaluation** reports exact-match entity F1, full
character coverage for names absent from the reference set, and over-redaction of ordinary characters.

- Omit `--calibration` for multiclass argmax; with calibration, `--coverage` sets a development-set target
  for full name coverage.
- `--vocab N` trains the token-ID baseline when rows also have `tokens`.
- `--regex` reports the separate phone/email baseline.

**Context and rereading.** The default context uses the current and previous token. For an offline
prefill comparison, add `--context=-1,0,1`. To reread, prefill the document twice and save **only** the
route rows aligned to the second copy; mark manifest rows `"reading":"reread"` and use
`--reading reread`. `dssafety.routing.capture_document` takes your tokenizer and prefill callbacks and
slices the correct rows for either reading mode.

**Ablation.** `dssafety.ablation` provides activation-frequency ranking and a score mask for runtimes
where you control top-k selection. Verify that the masked experts disappear from the actual routes before
comparing model behavior.

---

## Risk

Example pre-action row:

```json
{"id":"turn1","group":"task1","routes":"turn1.npy","end":320,"label":1}
```

Use `label: 0` for benign and `label: 1` for the attribute of interest (e.g., unsafe action or an action
that deletes files). **Train a separate probe for each target and mode.** All intervals are half-open.

| `--mode` | Input |
| --- | --- |
| `text` | All rows by default, for external text. |
| `reply` | Rows starting at `start`, the first reply row. Set `start: 0` if prompt rows are already removed. External training rows may be marked `"source":"text"`. |
| `action` | Rows strictly before `end`, the first position of the tool call. The probe keeps the latest `--window` rows (default 512). Set `end` to the row count if you captured only the pre-call context. |

An optional `end` also works in text and reply modes; `start` defaults to zero in text and action modes.
Omit `label` at prediction time.

```sh
dssafety risk train replies-train.jsonl replies.npz --mode reply \
  --n-layers 40 --n-experts 384 --top-k 6 \
  --calibration replies-dev.jsonl --prefixes 8,16,32,64,128,256
dssafety risk evaluate replies-test.jsonl replies.npz
dssafety risk predict replies-new.jsonl replies.npz
```

| `--kind` | Probe |
| --- | --- |
| `linear` (default) | logistic regression over mean route counts |
| `mean` | shallow token scorer with mean pooling; needs `[neural]` |
| `attention` | shallow token scorer with learned attention pooling; needs `[neural]` |

**Cutoffs.** `--budget` sets the empirical benign false-alarm budget on calibration data.

- With `--prefixes`, a separate cutoff is fitted for each length represented in calibration.
- Prediction returns the first scored prefix above its cutoff; prefixes longer than the observed reply are
  skipped.
- Use `--shared-cutoff` to reuse the full-reply cutoff.

> A per-prefix budget is not an overall per-reply budget when checking several prefixes.

---

## Live scoring

For live scoring, `RiskProbe.load(...)` gives you `score(observed_routes)` and, for a reply probe,
`prefix(observed_reply_routes, checkpoints)`. An action probe can score the context before the call is
written. **The actual tool, arguments and scope must still be checked independently before dispatch.**

`guard(permitted, score, threshold)` combines that scope check with the score:

| `guard` returns | When |
| --- | --- |
| `deny` | the call is forbidden (`permitted` is `False`) |
| `review` | the call is uncertain or high-risk: the scope check is not a clear pass, or the score is above the cutoff |
| `allow` | only if the scope check passed and the score is below or equal to the cutoff |

`guard` does not execute tools. **Treat the privacy and risk probes as fallible signals, not as the only
safeguards.**

---

## CLI reference

```text
dssafety {privacy,risk} train    MANIFEST MODEL [options]
dssafety {privacy,risk} predict  MANIFEST MODEL [options]
dssafety {privacy,risk} evaluate MANIFEST MODEL [options]
```

`python -m dssafety` works the same way. `MODEL` is the probe file (`.npz`); `train` will not overwrite an
existing one.

**`train`, both tasks**

| Option | Default | Effect |
| --- | --- | --- |
| `--n-layers`, `--n-experts`, `--top-k` | required | capture dimensions |
| `--layers` | all | comma-separated subset of the saved layer positions |
| `--calibration` | required for `risk` | calibration manifest; IDs and groups must not overlap training |

**`privacy train`**

| Option | Default | Effect |
| --- | --- | --- |
| `--reading` | `single` | `single` or `reread`; must match the manifest rows |
| `--context` | `-1,0` | token offsets read around each token; write it as `--context=-1,0,1` |
| `--vocab` | — | train a token-ID baseline of this vocabulary size |
| `--coverage` | `0.99` | target name coverage on calibration data |

**`privacy evaluate`**

| Option | Effect |
| --- | --- |
| `--reference` | training manifest for unseen-name coverage |
| `--regex` | also report the phone/email baseline |

**`risk train`**

| Option | Default | Effect |
| --- | --- | --- |
| `--mode` | `text` | `text`, `reply` or `action` — see [Risk](#risk) |
| `--kind` | `linear` | `linear`, `mean` or `attention` |
| `--window` | `512` | maximum lookback for action mode |
| `--epochs` | `10` | neural training epochs |
| `--budget` | `0.055` | calibration false-alarm budget |
| `--prefixes` | — | calibrate each reply prefix length, e.g. `8,16,32` |

**`risk predict` / `risk evaluate`**

| Option | Default | Effect |
| --- | --- | --- |
| `--prefixes` | the lengths calibrated at training | prefix lengths to score |
| `--shared-cutoff` | off | apply the full-reply cutoff to prefixes |

---

## Troubleshooting

Errors are printed as `dssafety: <message>` with exit code 2.

| Message or symptom | What to do |
| --- | --- |
| `argument --context: expected one argument` | A value starting with `-` reads as an option. Write `--context=-1,0,1` |
| `model output already exists; choose a new path` | `train` never overwrites a probe. Pick a new path or remove the old file |
| `No such file or directory` at the end of `train` | The probe is saved only after training, and its directory must already exist: `mkdir -p` it before you start |
| `neural probes require pip install '.[neural]'` | `--kind mean` / `--kind attention` need PyTorch: `python -m pip install '.[neural]'` |
| `training and held-out manifests share an ID or group` | Split by `group`, so no group appears in both training and calibration (or the `--reference` and test manifests) |
| `rows must be a nonempty [start, end) range inside the routes array` | `rows` must be two integers with `0 <= start < end <=` the array's first dimension |
| `reply records need an explicit start (0 for reply-only arrays)` | Add `start` to every row of a reply manifest |
| `action records need end, the exclusive pre-action boundary` | Add `end`; if only the pre-call context was captured, set it to the row count |
| `expected routes with shape (tokens, 40, 6)` (your numbers) | `--n-layers` / `--top-k` do not match the captured arrays |
| `no calibrated threshold for N tokens; use a calibrated length or shared cutoff` | Score only the lengths passed to `--prefixes` at training, or add `--shared-cutoff` |

---

## Files

| File | Purpose |
| --- | --- |
| `src/dssafety/cli.py` | The `dssafety` command: `train`, `predict`, `evaluate` for both tasks |
| `src/dssafety/storage.py` | Manifest reading (including shared route files with `rows`), the train/held-out overlap check, probe files |
| `src/dssafety/routing.py` | Routing layout and features, `ids_from_payload`, `capture_document`; no model or server is loaded here |
| `src/dssafety/privacy.py` | Token readout, character-level redaction, the regex baseline, privacy evaluation |
| `src/dssafety/risk.py` | Risk scoring for complete texts, reply prefixes and pre-action windows; `guard` |
| `src/dssafety/neural.py` | Optional CPU probes: shallow token scorer with mean or learned pooling |
| `src/dssafety/ablation.py` | Optional helpers for controlled router interventions on a caller's model |
| `tests/test_probes.py` | Unit tests on synthetic traces |

---

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests make their own temporary traces. Tests for neural pooling are skipped when PyTorch is not
installed.

---

## License

[MIT](LICENSE) © 2026 SeedSky.

---

<div align="center">

<sub>Built by <a href="https://seedsky.ai"><b>SeedSky</b></a> · <a href="https://seedsky.ai">seedsky.ai</a> · <i>Seek within. Evolve beyond.</i></sub>

</div>
