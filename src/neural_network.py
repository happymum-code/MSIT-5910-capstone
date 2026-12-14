import math
import time                                                                      
from copy import deepcopy                                                       
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as Fun

from flat_network import run_flat_models

ROOT = Path(__file__).resolve().parent                                              # Project paths
DATA = ROOT / "texttest"
CHECKPOINTS = ROOT / "Checkpoints_dynamic"

INPUT_LEN, OUTPUT_LEN = 16, 8                                                       # Input and output sequence lengths
HIDDEN, BATCH_SIZE = 64, 48                                                         # Hidden size and batch size
LR, EPOCHS = 0.003, 100                                                             # Learning rate and number of epochs
UNCONFIRMED = 0.5                                                                   # Neutral weight before confirmation
TRAIN_THRESHOLD = 0.1                                                               # Local connection threshold
USE_DYNAMIC_WEIGHTS = True                                                          # Use dynamic connection weights
USE_PARALLEL = False                                                                # Use parallel branches
SEED = 17                                                                           # Random seed
PAD, BOS, EOS, UNK = range(4)                                                       # Special tokens
torch.set_num_threads(4)


class FractalNetwork(nn.Module):                                                    # Neural network architecture
    def __init__(self, V):                                                          # Model components
        super().__init__()
        self.emb = nn.Embedding(V, HIDDEN, padding_idx=PAD)                         # Token embeddings
        self.compose = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.Tanh())      # Shared composition module
        self.attention = nn.MultiheadAttention(HIDDEN, 4, batch_first=True)         # Four attention heads
        self.position = nn.Embedding(INPUT_LEN, HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)
        self.local = nn.Linear(HIDDEN, HIDDEN)                                      # Local connection scoring
        self.copy_gate = nn.Linear(HIDDEN, 1)                                       # Copy mechanism
        self.links = {}                                                             # Confirmed connection records

    def combine(self, a, b, w):                                                     # Shared recursive composition
        if not USE_DYNAMIC_WEIGHTS:
            return self.compose(torch.cat((a, b), dim=-1))
        return self.compose(torch.cat((a, w * b), dim=-1))

    def edge_weights(self, keys, ref, trial):                                       # Retrieve connection weights
        if trial is not None:
            for key in keys:
                if key is not None and key not in self.links:
                    trial[key] = None
        return ref.new_tensor(
            [self.links.get(k, UNCONFIRMED) if k is not None else 0.0 for k in keys]
        ).unsqueeze(-1)

    def encode(self, x, trial):                                                     # Recursive fractal encoder
        h = self.emb(x)
        mask = x.ne(PAD).unsqueeze(-1)
        blocks = [[(t,) if t != PAD else () for t in row]
                  for row in x.tolist()]

        while h.size(1) > 1:                                                        # Repeat composition at each level
            a, b = h[:, ::2], h[:, 1::2]                                            # Combine neighboring elements
            ma, mb = mask[:, ::2], mask[:, 1::2]

            keys = [(p, q) if p and q else None
                    for row in blocks
                    for p, q in zip(row[::2], row[1::2])]

            w = None
            if USE_DYNAMIC_WEIGHTS:
                w = self.edge_weights(keys, h, trial).reshape(*a.shape[:2], 1)
            combined = self.combine(a, b, w)
            if USE_PARALLEL:
                deep = self.combine(self.local(a).tanh(), self.local(b).tanh(), w)
                combined = (combined + deep) / 2
            h = torch.where(ma & mb, combined, a * ma + b * mb)

            mask = ma | mb
            blocks = [[p + q for p, q in zip(row[::2], row[1::2])]
                      for row in blocks]

        return h[:, 0]                                                              # Final input representation

    def forward(self, x, y, trial=None):                                            # Response prediction
        tokens = self.emb(x) + self.position(torch.arange(x.size(1), device=x.device))
        padding = x.eq(PAD)
        context = tokens + self.attention(tokens, tokens, tokens,
                    key_padding_mask=padding, need_weights=False)[0]
        h = self.encode(x, trial)
        prev = Fun.pad(y[:, :-1], (1, 0), value=BOS)                                # Previous tokens with start token
        prefixes, states, copying = prev.tolist(), [], []

        for j in range(y.size(1)):
            keys = [(tuple(p[:j]), (p[j],)) if p[j] != PAD else None
                    for p in prefixes]

            if trial is not None:
                for p, t in zip(prefixes, y[:, j].tolist()):
                    key = (tuple(p[:j+1]), (t,))
                    if t != PAD and key not in self.links:
                        trial[key] = None

            b = self.emb(prev[:, j])
            w = self.edge_weights(keys, b, trial) if USE_DYNAMIC_WEIGHTS else None
            h = self.combine(h, b, w)

            attention, weights = self.attention(                                    # Attend to input context
                h[:, None], context, context,
                key_padding_mask=padding, need_weights=True)

            h = self.norm(h + attention[:, 0])
            copying.append(weights[:, 0])
            states.append(h)

        states = torch.stack(states, 1)
        scores = Fun.linear(states, self.emb.weight) / HIDDEN ** 0.5

        if USE_DYNAMIC_WEIGHTS:
            parts = [tuple(p[:j+1]) for p in prefixes
                     for j in range(y.size(1))]

            with torch.no_grad():
                h = self.local(self.represent(parts))
                local = Fun.linear(h, self.emb.weight) / HIDDEN ** 0.5

        copy = torch.zeros_like(scores).scatter_add(                                # Copy input token probabilities
            2, x[:, None, :].expand(-1, y.size(1), -1),
            torch.stack(copying, 1))

        gate = self.copy_gate(states).sigmoid()                                     # Balance generation and copying
        probs = gate * scores.softmax(-1) + (1 - gate) * copy
        if not USE_DYNAMIC_WEIGHTS:
            return probs.clamp_min(1e-12).log(), states
        return probs.clamp_min(1e-12).log() + \
               Fun.logsigmoid(local.reshape_as(scores)), states

    def represent(self, parts):                                                     # Vector representations of sequences
        emb = self.emb.weight.detach()
        ids = torch.tensor([
            list(p or (BOS,)) +
            [PAD] * (INPUT_LEN - len(p or (BOS,)))
            for p in parts
        ], device=emb.device)

        weights = ids.ne(PAD) * torch.arange(
            1, INPUT_LEN + 1, device=emb.device)

        return (emb[ids] * weights.unsqueeze(-1)).sum(1) / \
               weights.sum(1, keepdim=True)

    def observe(self, trial, known):                                                # Local error and connection confirmation
        if not trial:
            return self.emb.weight.new_zeros(())

        keys = list(trial)
        emb = self.emb.weight.detach()

        left, right = zip(*keys)
        h = self.local(self.represent(left))
        b = self.represent(right)

        positive = (h * b).sum(-1) / HIDDEN ** 0.5
        negative = (h * b.roll(1, 0)).sum(-1) / HIDDEN ** 0.5

        valid = torch.tensor([
            (a, right[i - 1]) not in known
            for i, a in enumerate(left)
        ], device=emb.device)

        errors = Fun.softplus(-positive)                                            # Calculate local errors

        for key, error, w in zip(keys, errors.detach().tolist(),
                                 positive.sigmoid().detach().tolist()):
            if error <= TRAIN_THRESHOLD:                                            # Check local error threshold
                self.links[key] = w                                                 # Save confirmed connection weight

        return errors.mean() + \
               (Fun.softplus(negative) * valid).sum() / valid.sum().clamp_min(1)

    def get_extra_state(self):                                                      # Save connection records
        return self.links

    def set_extra_state(self, state):                                               # Restore connection records
        self.links = deepcopy(state)


def load_data():                                                                    # Vocabulary and numerical token IDs
    texts = [(DATA / name).read_text(encoding="utf-8")
             for name in ("train.txt", "validation.txt", "test.txt")]
    groups = [[tuple(line.split() for line in b.splitlines())
               for b in text.strip().split("\n\n")] for text in texts]
    words = ["<pad>", "<bos>", "<eos>", "<unk>"]
    words = words + sorted(
        {w for p, r in groups[0] for w in p + r} - set(words))
    vocab = {w: i for i, w in enumerate(words)}                                     # Map tokens to IDs
    data = []
    for pairs in groups:                                                            # Prepare input and target tensors
        x = torch.tensor([[PAD] * (INPUT_LEN - len(p)) +
                          [vocab[t] for t in p] for p, r in pairs])
        y = torch.tensor([[vocab[t] for t in r] + [EOS] +
                          [PAD] * (OUTPUT_LEN - len(r) - 1) for p, r in pairs])
        data.append((x, y))
    return data, words, hashlib.sha256(repr(texts).encode()).hexdigest()


@torch.no_grad()
def evaluate(model, data):                                                          # Evaluate cross-entropy loss
    model.eval()
    scores, _ = model(*data)
    return Fun.cross_entropy(scores.transpose(1, 2), data[1],
                             ignore_index=PAD).item()


def learning_rate(epoch):                                                           # Adjust the learning rate
    fraction = epoch / max(EPOCHS - 1, 1)
    return LR * (0.05 + 0.95 * (1 + math.cos(math.pi * fraction)) / 2)


def train():                                                                        # Model training and evaluation
    folder = CHECKPOINTS if USE_DYNAMIC_WEIGHTS else ROOT / "Checkpoints_without_dynamic"
    name = "fractal_parallel" if USE_PARALLEL else "fractal"
    file = folder / f"{name}_{SEED}.pt"
    saved = torch.load(file, weights_only=True) if file.exists() else None

    data, words, data_hash = load_data()
    torch.manual_seed(SEED)
    model = FractalNetwork(len(words))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0)              # Optimizer without weight decay

    history, best, best_val = [], None, float("inf")

    if saved:                                                                       # Resume training from a checkpoint
        model.load_state_dict(saved["last_weights"])
        opt.load_state_dict(saved["optimizer"])
        history, best = saved["history"], saved["weights"]
        best_val = saved["best_val"]

    x, y = data[0]

    sequences = x.tolist() + [[BOS] + r for r in y.tolist()]
    sequences = [[t for t in s if t != PAD] for s in sequences]
    known = {                                                                       # Known token sequence connections
        (tuple(s[i:j]), tuple(s[j:k]))
        for s in sequences
        for j in range(len(s))
        for i in range(j + 1)
        for k in range(j + 1, len(s) + 1)
    }

    start = time.perf_counter()                                                     # Measure elapsed training time
    print(f"{'Epoch':>6} {'Train':>10} {'Validation':>12} {'Gap':>10} {'Links':>10}")

    for epoch in range(len(history), EPOCHS):                                       # Training loop
        model.train()
        lr = learning_rate(epoch)
        for group in opt.param_groups:
            group["lr"] = lr

        generator = torch.Generator().manual_seed(SEED + epoch)                     # Shuffle training pairs and form batches
        order = torch.randperm(len(x), generator=generator)
        for idx in order.split(BATCH_SIZE):                                         # Train in batches
            opt.zero_grad()
            trial = {} if USE_DYNAMIC_WEIGHTS else None
            scores, _ = model(x[idx], y[idx], trial=trial)
            local_loss = model.observe(trial, known) if USE_DYNAMIC_WEIGHTS else 0.0  # Local connection error
            loss = Fun.cross_entropy(scores.transpose(1, 2), y[idx],
                                     ignore_index=PAD)                              # Mean prediction error
            (loss + local_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()                                                              # Update trainable parameters

        tl, vl = evaluate(model, data[0]), evaluate(model, data[1])                 # Training and validation loss
        history.append([tl, vl])
        print(f"{epoch+1:6d} {tl:10.4f} {vl:12.4f} {vl-tl:10.4f} {len(model.links):10d}")

        if vl < best_val:                                                           # Select lowest validation loss
            best_val, best = vl, deepcopy(model.state_dict())

        checkpoint = dict(last_weights=model.state_dict(), weights=best,            # Save latest and selected model states
                          optimizer=opt.state_dict(), words=words, history=history,
                          best_val=best_val, data_hash=data_hash )
        torch.save(checkpoint, file)

    model.load_state_dict(best)                                                     # Restore selected model
    tl, vl = evaluate(model, data[0]), evaluate(model, data[1])                     # Training and validation loss
    best_epoch = min(range(len(history)), key=lambda i: history[i][1]) + 1
    print("Best epoch:", best_epoch)
    print("Training Loss:", tl)
    print("Validation Loss:", vl)
    print("Generalization Gap:", vl - tl)
    test_loss = evaluate(model, data[2])
    print("Test Loss:", test_loss)                                                  # Final test evaluation
    parameters = sum(p.numel() for p in model.parameters())
    print("Parameters:", parameters)
    elapsed = time.perf_counter() - start
    print("Time:", elapsed)
    return dict(model="Fractal", seed=SEED, epochs=len(history), best_epoch=best_epoch,
                history=history, train_loss=tl, val_loss=vl,
                test_loss=test_loss, parameters=parameters, seconds=elapsed)


def print_comparison(results):
    print("\nModel comparison")
    print(f"{'Model':<21} {'Epoch':>5} {'Train':>9} {'Validation':>11} {'Gap':>9} {'Test':>9} {'Parameters':>11} {'Run (s)':>9}")
    for r in results:
        print(f"{r['model']:<21} {r['best_epoch']:5d} {r['train_loss']:9.4f} "
              f"{r['val_loss']:11.4f} {r['val_loss'] - r['train_loss']:9.4f} "
              f"{r['test_loss']:9.4f} {r['parameters']:11d} {r['seconds']:9.2f}")


if __name__ == "__main__":
    fractal_result = train()

    USE_DYNAMIC_WEIGHTS = False
    fixed_result = train()
    fixed_result["model"] = "Fractal (no dynamic)"

    USE_PARALLEL = True
    parallel_result = train()
    parallel_result["model"] = "FractalNet-inspired"

    flat_results = run_flat_models()
    results = [fractal_result, fixed_result, parallel_result, *flat_results]
    print_comparison(results)
    torch.save(results, ROOT / "results.pt")                  # Save training results  
   
