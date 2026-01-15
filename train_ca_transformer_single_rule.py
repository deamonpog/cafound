
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    json_path: str = "rule_110.json"   # change to your file
    lattice_width: int = 128
    patch_size: int = 8               # tokens are 8-bit patches => vocab 256
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dropout: float = 0.1
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.1
    max_epochs: int = 30
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42


# ----------------------------
# Tokenization: bits -> 8-bit patch tokens
# ----------------------------
def bits_to_patches(bits: List[int], patch_size: int) -> List[int]:
    assert len(bits) % patch_size == 0, "lattice_width must be divisible by patch_size"
    out = []
    for i in range(0, len(bits), patch_size):
        val = 0
        for b in bits[i:i + patch_size]:
            val = (val << 1) | int(b)
        out.append(val)
    return out  # each in [0, 2^patch_size - 1]


def patches_to_bits(patches: List[int], patch_size: int) -> List[int]:
    # inverse, useful for Hamming metrics
    bits = []
    for p in patches:
        for shift in reversed(range(patch_size)):
            bits.append((p >> shift) & 1)
    return bits


# ----------------------------
# Dataset: (state_t -> state_{t+1})
# ----------------------------
class CAOneStepDataset(Dataset):
    def __init__(self, states_bits: List[List[int]], patch_size: int):
        """
        states_bits: list of states, each state is list of 0/1 bits (length = lattice_width)
        Creates pairs (t -> t+1)
        """
        self.patch_size = patch_size
        self.states_patches = [bits_to_patches(s, patch_size) for s in states_bits]
        # pairs for all consecutive steps
        self.pairs = [(i, i + 1) for i in range(len(self.states_patches) - 1)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        x = torch.tensor(self.states_patches[i], dtype=torch.long)  # (S,)
        y = torch.tensor(self.states_patches[j], dtype=torch.long)  # (S,)
        return x, y


# ----------------------------
# Model: Transformer encoder, per-position classification over 256 tokens
# ----------------------------
class CATransformerOneStep(nn.Module):
    def __init__(self, seq_len: int, vocab_size: int = 256, d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, S) patch tokens
        returns logits: (B, S, V)
        """
        B, S = x.shape
        if S != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {S}")
        h = self.tok_emb(x) + self.pos_emb
        h = self.encoder(h)
        h = self.ln_f(h)
        logits = self.head(h)
        return logits

    @torch.no_grad()
    def predict_next(self, x: torch.Tensor) -> torch.Tensor:
        """Greedy next-state prediction."""
        logits = self.forward(x)              # (B,S,V)
        yhat = torch.argmax(logits, dim=-1)   # (B,S)
        return yhat


# ----------------------------
# Metrics
# ----------------------------
@torch.no_grad()
def eval_rollout(model: CATransformerOneStep, start_state: torch.Tensor,
                 true_states_bits: List[List[int]], patch_size: int,
                 steps: int, device: str) -> Tuple[float, float]:
    """
    start_state: (1,S) patch tokens at t=0
    true_states_bits: list of bit-states length >= steps+1
    returns:
      exact_match_rate over steps
      avg_hamming_error_rate over steps (fraction of differing cells)
    """
    model.eval()
    x = start_state.to(device)  # (1,S)

    exact = 0
    ham_sum = 0.0
    S = x.shape[1]
    lattice_width = len(true_states_bits[0])

    for t in range(steps):
        # Predict next
        yhat = model.predict_next(x)  # (1,S)
        pred_patches = yhat[0].tolist()
        pred_bits = patches_to_bits(pred_patches, patch_size)

        # True next
        true_bits = true_states_bits[t + 1]
        # Exact match
        if pred_bits == true_bits:
            exact += 1
        # Hamming
        diff = sum(int(a != b) for a, b in zip(pred_bits, true_bits))
        ham_sum += diff / lattice_width

        # advance
        x = yhat

    exact_rate = exact / max(steps, 1)
    avg_ham = ham_sum / max(steps, 1)
    return exact_rate, avg_ham


# ----------------------------
# Training loop
# ----------------------------
def main(cfg: Config):
    torch.manual_seed(cfg.seed)

    path = Path(cfg.json_path)
    data = json.loads(path.read_text())

    # Use 'output' = list of bit arrays
    states_bits = data["output"]
    if len(states_bits[0]) != cfg.lattice_width:
        raise ValueError(f"JSON lattice width {len(states_bits[0])} != cfg.lattice_width {cfg.lattice_width}")

    if cfg.lattice_width % cfg.patch_size != 0:
        raise ValueError("lattice_width must be divisible by patch_size")

    seq_len = cfg.lattice_width // cfg.patch_size  # 128/8 = 16
    ds = CAOneStepDataset(states_bits, cfg.patch_size)

    # Simple split: first 80% train, last 20% val (time-ordered)
    n = len(ds)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val],
                                                     generator=torch.Generator().manual_seed(cfg.seed))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = CATransformerOneStep(
        seq_len=seq_len,
        vocab_size=2 ** cfg.patch_size,  # 256
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
    ).to(cfg.device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def run_val():
        model.eval()
        losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(cfg.device), y.to(cfg.device)
                logits = model(x)  # (B,S,V)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                losses.append(loss.item())
        model.train()
        return sum(losses) / max(len(losses), 1)

    # Pick a rollout test segment from the end
    rollout_steps = min(200, len(states_bits) - 2)
    start_bits = states_bits[0]
    start_state = torch.tensor([bits_to_patches(start_bits, cfg.patch_size)], dtype=torch.long)  # (1,S)

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_loss = run_val()
        exact_rate, avg_ham = eval_rollout(
            model,
            start_state=start_state,
            true_states_bits=states_bits,
            patch_size=cfg.patch_size,
            steps=rollout_steps,
            device=cfg.device,
        )

        print(
            f"epoch {epoch:02d} | val_loss={val_loss:.4f} | "
            f"rollout_exact={exact_rate*100:.1f}% | rollout_avg_hamming={avg_ham*100:.2f}%"
        )

    # Final example rollout: generate next 10 steps
    model.eval()
    x = start_state.to(cfg.device)
    print("\nSample rollout (first 10 predicted patch-tokens per step):")
    for t in range(10):
        yhat = model.predict_next(x)
        print(f"t={t+1:02d}:", yhat[0].tolist())
        x = yhat


if __name__ == "__main__":
    cfg = Config(
        json_path="GENERATED_DATA/rule_110.json",   # <-- set this
        lattice_width=32,
        patch_size=8,
    )
    main(cfg)
