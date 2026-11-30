"""Optional CPU probes: shallow token scorer with mean or learned pooling."""

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as exc:
    raise ImportError("neural probes require pip install '.[neural]'") from exc


class _Probe(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.embed = nn.EmbeddingBag(width, 48, mode="sum")
        nn.init.normal_(self.embed.weight, std=0.02)
        self.norm = nn.LayerNorm(48)
        self.scorer = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 1))
        self.attention = nn.Linear(48, 1) if kind == "attention" else None

    def forward(self, keys, lengths):
        tokens = self.norm(self.embed(keys))
        logits = self.scorer(tokens).squeeze(-1)
        if self.attention is None:
            return torch.stack([x.mean() for x in logits.split(lengths)])
        attention = self.attention(tokens).squeeze(-1)
        return torch.stack([(x * w.softmax(0)).sum() for x, w in zip(logits.split(lengths), attention.split(lengths))])


def fit(width, kind, xs, ys, epochs, seed):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _Probe(width, kind)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(epochs):
            order = rng.permutation(len(xs))
            for start in range(0, len(order), 16):
                indices = order[start:start + 16]
                examples = [xs[i] for i in indices]
                keys = torch.from_numpy(np.concatenate(examples))
                target = torch.tensor([ys[i] for i in indices], dtype=torch.float32)
                logits = model(keys, [len(x) for x in examples])
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
    return {key: val.detach().numpy().copy() for key, val in model.state_dict().items()}


def restore(width, kind, weights):
    with torch.random.fork_rng(devices=[]):
        model = _Probe(width, kind)
    model.load_state_dict({key: torch.from_numpy(val) for key, val in weights.items()})
    return model.eval()


@torch.inference_mode()
def logit(model, keys):
    return model(torch.from_numpy(keys), [len(keys)]).item()
