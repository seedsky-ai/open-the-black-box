import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .routing import Layout


def _rows(row, n):
    if "rows" not in row:
        return slice(None)
    span = row["rows"]
    if (not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span)
            or not 0 <= span[0] < span[1] <= n):
        raise ValueError("rows must be a nonempty [start, end) range inside the routes array")
    return slice(*span)


def records(path):
    path = Path(path)
    seen = set()
    arrays = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                name = row["id"]
                group = row.get("group", name)
                if any(not isinstance(s, str) or not s for s in (name, group)) or name in seen:
                    raise ValueError("IDs must be unique, and IDs and groups must be nonempty strings")
                if not isinstance(row["routes"], str) or Path(row["routes"]).suffix != ".npy":
                    raise ValueError("routes must point to a .npy file")
                # Many rows can share one file; open each file once.
                file = path.parent / row["routes"]
                if file not in arrays:
                    arr = np.load(file, allow_pickle=False, mmap_mode="r")
                    if not isinstance(arr, np.ndarray):
                        arr.close()
                        raise ValueError("routes must be a single .npy array")
                    arrays[file] = arr
                arr = arrays[file][_rows(row, len(arrays[file]))]
                seen.add(name)
            except (TypeError, KeyError, ValueError, OSError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield row, arr
    if not seen:
        raise ValueError(f"{path}: empty manifest")


def disjoint(train, heldout):
    ids = {row["id"] for row, _ in train}
    groups = {row.get("group", row["id"]) for row, _ in train}
    if any(row["id"] in ids or row.get("group", row["id"]) in groups for row, _ in heldout):
        raise ValueError("training and held-out manifests share an ID or group")


def save(path, task, layout, config, **weights):
    metadata = json.dumps({"version": 1, "task": task, "layout": asdict(layout), **config}, allow_nan=False)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, metadata=np.array(metadata), **weights)


def restore(path):
    with np.load(path, allow_pickle=False) as archive:
        config = json.loads(archive["metadata"].item())
        if config.pop("version") != 1:
            raise ValueError("unsupported checkpoint version")
        task = config.pop("task")
        layout = Layout(**config.pop("layout"))
        weights = {key: archive[key] for key in archive.files if key != "metadata"}
    return task, layout, config, weights
