
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    data_dir: str = "GENERATED_DATA"
    rule_start: int = 100
    rule_end_exclusive: int = 140

    lattice_width: int = 32      # must match generation size
    patch_size: int = 8          # 8-bit patches => vocab 256
    window_T: int = 32           # number of time rows per sample

    # model
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dropout: float = 0.1

    # training
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    epochs: int = 15

    train_frac_runs: float = 0.9  # split by runs (per rule)
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------
# Tokenization: bits -> patch tokens
# ----------------------------
def bits_to_patches(bits: List[int], patch_size: int) -> List[int]:
    assert len(bits) % patch_size == 0
    out = []
    for i in range(0, len(bits), patch_size):
        v = 0
        for b in bits[i:i + patch_size]:
            v = (v << 1) | int(b)
        out.append(v)
    return out  # in [0, 2^patch_size - 1]


# ----------------------------
# Dataset: space-time windows -> rule label
# ----------------------------
class CARuleWindowDataset(Dataset):
    """
    Each sample is a window of T consecutive states from one run.
    Input tokens are flattened: [CLS] + (T * S) patch tokens.
      - T = window_T
      - S = lattice_width / patch_size
    Label is rule_id in [0..num_rules-1].
    Split is done outside this dataset (by runs) to avoid leakage.
    """
    def __init__(
        self,
        runs_by_rule: Dict[int, List[dict]],
        rule_to_label: Dict[int, int],
        lattice_width: int,
        patch_size: int,
        window_T: int,
        cls_token_id: int,
    ):
        self.rule_to_label = rule_to_label
        self.lattice_width = lattice_width
        self.patch_size = patch_size
        self.window_T = window_T
        self.cls_token_id = cls_token_id

        if lattice_width % patch_size != 0:
            raise ValueError("lattice_width must be divisible by patch_size")
        self.S = lattice_width // patch_size  # patches per row

        # Pre-tokenize all runs as patch-rows: run_rows[t] = [patch tokens length S]
        self.tokenized: List[Tuple[List[List[int]], int]] = []
        # Each entry: (rows_patches, label)
        for rule, runs in runs_by_rule.items():
            label = rule_to_label[rule]
            for r in runs:
                rows_bits = r["output"]  # list over time of [0/1]*width
                if len(rows_bits) < window_T:
                    continue
                if len(rows_bits[0]) != lattice_width:
                    raise ValueError(
                        f"Width mismatch in rule {rule}: got {len(rows_bits[0])}, expected {lattice_width}"
                    )
                rows_patches = [bits_to_patches(row, patch_size) for row in rows_bits]
                self.tokenized.append((rows_patches, label))

        # Build index of all possible windows (run_idx, start_t)
        self.index: List[Tuple[int, int]] = []
        for run_idx, (rows_patches, _label) in enumerate(self.tokenized):
            T_total = len(rows_patches)
            for start in range(0, T_total - window_T + 1):
                self.index.append((run_idx, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        run_idx, start = self.index[idx]
        rows_patches, label = self.tokenized[run_idx]

        window = rows_patches[start : start + self.window_T]  # list length T, each length S
        flat_tokens = [self.cls_token_id]
        for row in window:
            flat_tokens.extend(row)

        x = torch.tensor(flat_tokens, dtype=torch.long)  # (1 + T*S,)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


# ----------------------------
# Transformer classifier
# ----------------------------
class TransformerRuleClassifier(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, num_classes: int,
                 d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.seq_len = seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)

        # classify from CLS token
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, seq_len) token ids
        returns logits: (B, num_classes)
        """
        B, L = x.shape
        if L != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {L}")

        h = self.tok_emb(x) + self.pos_emb
        h = self.encoder(h)
        h = self.ln_f(h)

        cls = h[:, 0, :]             # (B, d_model)
        logits = self.head(cls)      # (B, num_classes)
        return logits

    @torch.no_grad()
    def predict_topk(self, x: torch.Tensor, k: int = 5):
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, k=min(k, probs.size(-1)), dim=-1)
        return top_i, top_p


# ----------------------------
# Helpers: load + split runs per rule
# ----------------------------
def load_runs_for_rule(json_path: Path) -> List[dict]:
    # your generator saves a list of runs
    return json.loads(json_path.read_text())


def split_runs(runs: List[dict], train_frac: float, seed: int) -> Tuple[List[dict], List[dict]]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(runs), generator=g).tolist()
    n_train = max(1, int(train_frac * len(runs)))
    train = [runs[i] for i in perm[:n_train]]
    val = [runs[i] for i in perm[n_train:]]
    # if val ends up empty, steal one from train
    if len(val) == 0 and len(train) > 1:
        val = [train.pop()]
    return train, val


@torch.no_grad()
def eval_topk(model, loader, device, k_list=(1, 3, 5)):
    model.eval()
    total = 0
    correct = {k: 0 for k in k_list}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=-1)
        total += y.size(0)

        for k in k_list:
            topk = torch.topk(probs, k=min(k, probs.size(-1)), dim=-1).indices  # (B,k)
            hit = (topk == y.unsqueeze(-1)).any(dim=-1).sum().item()
            correct[k] += hit

    model.train()
    return {k: correct[k] / max(total, 1) for k in k_list}


# ----------------------------
# Main training
# ----------------------------
def main(cfg: Config):
    torch.manual_seed(cfg.seed)

    # Load data for rules in range
    data_dir = Path(cfg.data_dir)
    rules = list(range(cfg.rule_start, cfg.rule_end_exclusive))

    train_runs_by_rule: Dict[int, List[dict]] = {}
    val_runs_by_rule: Dict[int, List[dict]] = {}

    for rule in rules:
        p = data_dir / f"rule_{rule}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Generate it first.")
        runs = load_runs_for_rule(p)
        tr, va = split_runs(runs, cfg.train_frac_runs, seed=cfg.seed + rule)
        train_runs_by_rule[rule] = tr
        val_runs_by_rule[rule] = va

    rule_to_label = {r: i for i, r in enumerate(rules)}
    label_to_rule = {i: r for r, i in rule_to_label.items()}

    # CLS token id is placed after patch vocab: patch vocab = 2^patch_size
    patch_vocab = 2 ** cfg.patch_size  # 256
    cls_token_id = patch_vocab
    vocab_size = patch_vocab + 1       # 257

    S = cfg.lattice_width // cfg.patch_size
    seq_len = 1 + cfg.window_T * S     # [CLS] + T*S

    train_ds = CARuleWindowDataset(
        runs_by_rule=train_runs_by_rule,
        rule_to_label=rule_to_label,
        lattice_width=cfg.lattice_width,
        patch_size=cfg.patch_size,
        window_T=cfg.window_T,
        cls_token_id=cls_token_id,
    )
    val_ds = CARuleWindowDataset(
        runs_by_rule=val_runs_by_rule,
        rule_to_label=rule_to_label,
        lattice_width=cfg.lattice_width,
        patch_size=cfg.patch_size,
        window_T=cfg.window_T,
        cls_token_id=cls_token_id,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = TransformerRuleClassifier(
        vocab_size=vocab_size,
        seq_len=seq_len,
        num_classes=len(rules),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
    ).to(cfg.device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

        metrics = eval_topk(model, val_loader, cfg.device, k_list=(1, 3, 5))
        print(
            f"epoch {epoch:02d} | "
            f"top1={metrics[1]*100:.1f}% | top3={metrics[3]*100:.1f}% | top5={metrics[5]*100:.1f}%"
        )

    # Quick demo: pick one batch from val and print top-5 predicted rules for 1 sample
    model.eval()
    x, y = next(iter(val_loader))
    x = x[:1].to(cfg.device)
    y_true = y[0].item()
    top_i, top_p = model.predict_topk(x, k=5)
    top_i = top_i[0].tolist()
    top_p = top_p[0].tolist()

    print("\nExample inference (1 sample):")
    print("True rule:", label_to_rule[y_true])
    for rank, (li, pr) in enumerate(zip(top_i, top_p), start=1):
        print(f"  #{rank}: rule {label_to_rule[li]}  prob={pr:.3f}")


if __name__ == "__main__":
    cfg = Config(
        data_dir="GENERATED_DATA",
        rule_start=100,
        rule_end_exclusive=140,
        lattice_width=32,
        patch_size=8,
        window_T=16,
        epochs=15,
    )
    main(cfg)
    print("Done.")
