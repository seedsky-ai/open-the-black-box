"""Routing features and alignment helpers. No model or server is loaded here."""

from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Layout:
    n_layers: int
    n_experts: int
    top_k: int
    layers: tuple[int, ...] = ()

    def __post_init__(self):
        layers = tuple(self.layers) or tuple(range(self.n_layers))
        if (self.n_layers < 1 or not 0 < self.top_k <= self.n_experts
                or len(set(layers)) != len(layers)
                or any(i < 0 or i >= self.n_layers for i in layers)):
            raise ValueError("invalid routing layout or selected layers")
        object.__setattr__(self, "layers", layers)

    @property
    def width(self):
        return len(self.layers) * self.n_experts

    def keys(self, routes):
        routes = np.asarray(routes)
        if routes.ndim != 3 or routes.shape[1:] != (self.n_layers, self.top_k):
            raise ValueError(f"expected routes with shape (tokens, {self.n_layers}, {self.top_k})")
        if routes.dtype.kind not in "iu" or np.any(routes < 0) or np.any(routes >= self.n_experts):
            raise ValueError("expert IDs must be integers in [0, n_experts)")
        ids = routes[:, self.layers, :].astype(np.int64)
        return (ids + self.n_experts * np.arange(len(self.layers))[None, :, None]).reshape(
            len(routes), len(self.layers) * self.top_k
        )

    def features(self, routes):
        keys = self.keys(routes)
        rows = np.repeat(np.arange(len(keys)), keys.shape[1])
        return sparse.csr_matrix(
            (np.ones(keys.size, np.float32), (rows, keys.ravel())),
            shape=(len(keys), self.width),
        )


def neighbors(features, context):
    """Stack neighboring rows within one document; pad its edges with zeros."""
    n = features.shape[0]
    blocks = []
    for shift in context:
        dst = np.arange(max(-shift, 0), min(n - shift, n))
        select = sparse.csr_matrix((np.ones(len(dst), np.float32), (dst, dst + shift)), shape=(n, n))
        blocks.append(select @ features if shift else features)
    return sparse.hstack(blocks, format="csr")


def ids_from_payload(payload, top_k):
    """Decode a base64 .npy route payload; ignore weight and norm columns."""
    with BytesIO(b64decode(payload, validate=True)) as buf:
        routes = np.load(buf, allow_pickle=False)
        if not isinstance(routes, np.ndarray):
            routes.close()
            raise ValueError("expected a .npy payload, not a zip archive")
    if (routes.ndim != 3 or top_k < 1 or routes.shape[-1] not in (top_k, 2 * top_k, 3 * top_k)
            or routes.dtype.kind not in "iu"):
        raise ValueError("expected integer route rows with IDs followed by optional weights and norms")
    return routes[..., :top_k].copy()


def capture_document(text, encode, forward, *, prefix=(), separator=(), reread=False):
    """Align a caller's tokenizer and prefill callback to the original text.

    encode(text) returns (token_ids, character_offsets), without special tokens.
    forward(ids) returns one route row per input token, in input order.
    """
    tokens, offsets = encode(text)
    tokens = list(tokens)
    if len(tokens) != len(offsets):
        raise ValueError("token IDs and character offsets do not align")
    history = list(prefix)
    if reread:
        history += tokens + list(separator)
    routes = np.asarray(forward(history + tokens))
    if routes.ndim != 3 or len(routes) != len(history) + len(tokens):
        raise ValueError("prefill must return exactly one route row per input token")
    return routes[len(history):], offsets, tokens
