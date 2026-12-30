import math
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as Fun

ROOT = Path(__file__).resolve().parent                                              # Project paths
DATA = ROOT / "texttest"
CHECKPOINTS = ROOT / "Checkpoints_flat"

INPUT_LEN, OUTPUT_LEN = 16, 8                                                       # Input and output sequence lengths
EMBED_DIM = 64                                                                      # Token embedding size
HIDDEN, BATCH_SIZE = 64, 48                                                         # Hidden size and batch size
LR, EPOCHS = 0.003, 100                                                             # Learning rate and number of epochs
DROPOUT, WEIGHT_DECAY = 0.2, 0.05                                                   # Regularization settings
SEED = 17                                                                           # Random seed
PAD, BOS, EOS, UNK = range(4)                                                       # Padding, start and end token IDs

VARIANTS = {                                                                        # Training settings for each flat model
    "Flat": {},
    "Flat + Dropout": {"dropout": DROPOUT},
    "Flat + Weight Decay": {"weight_decay": WEIGHT_DECAY},
}


def make_flat(vocab_size, dropout=0.0):                                             # Flat neural network architecture
    return nn.Sequential(
        nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD),                       # Token embeddings
        nn.Flatten(start_dim=2),                                                    # One input vector per prediction step
        nn.Linear((INPUT_LEN + OUTPUT_LEN) * EMBED_DIM, HIDDEN),                    # Fully connected hidden layer
        nn.ReLU(),
        nn.Dropout(dropout),                                                        # Hidden-layer dropout
        nn.Linear(HIDDEN, vocab_size),                                              # One score per vocabulary token
    )


def prediction_inputs(prompts, replies):                                            # Prepare inputs for next-token prediction
    previous = Fun.pad(replies[:, :-1], (1, 0), value=BOS)                          # Shift replies by one token
    steps = []
    for i in range(OUTPUT_LEN):
        prefix = Fun.pad(previous[:, :i + 1], (0, OUTPUT_LEN - i - 1), value=PAD)   # Use only preceding reply tokens
        steps.append(torch.cat((prompts, prefix), dim=1))
    return torch.stack(steps, dim=1)


def load_data():                                                                    # Vocabulary and numerical token IDs
    texts = [(DATA / name).read_text(encoding="utf-8")
             for name in ("train.txt", "validation.txt", "test.txt")]
    groups = [[tuple(line.split() for line in block.splitlines())
               for block in text.strip().split("\n\n")] for text in texts]
    words = ["<pad>", "<bos>", "<eos>", "<unk>"]
    words += sorted({word for prompt, reply in groups[0]
                     for word in prompt + reply} - set(words))
    vocab = {word: i for i, word in enumerate(words)}                               # Map tokens to IDs
    data = []
    for pairs in groups:                                                            # Prepare input and target tensors
        x = torch.tensor([[PAD] * (INPUT_LEN - len(prompt)) + [vocab[t] for t in prompt]
                          for prompt, _ in pairs])
        y = torch.tensor([[vocab[t] for t in reply] + [EOS] + [PAD] * (OUTPUT_LEN - len(reply) - 1)
                          for _, reply in pairs])
        data.append((prediction_inputs(x, y), y))
    return data, words


def token_loss(model, inputs, targets):                                             # Cross-entropy loss for non-padding tokens
    scores = model(inputs)
    return Fun.cross_entropy(scores.transpose(1, 2), targets, ignore_index=PAD)


@torch.no_grad()
def evaluate(model, data):                                                          # Evaluate with dropout disabled
    model.eval()
    return token_loss(model, *data).item()

def learning_rate(epoch):                                                           # Adjust the learning rate
    fraction = epoch / max(EPOCHS - 1, 1)
    return LR * (0.05 + 0.95 * (1 + math.cos(math.pi * fraction)) / 2)

def train_flat(data, words, name, dropout=0.0, weight_decay=0.0):                  # Train and evaluate one flat model
    torch.manual_seed(SEED)
    model = make_flat(len(words), dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=weight_decay)  # Optimizer with weight decay
    best_val, best_weights, best_epoch = float("inf"), None, 0
    history = []  # Store training and validation loss per epoch
    start = time.perf_counter()

    for epoch in range(EPOCHS):                                                     # Training loop
        model.train()
        lr = learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr

        generator = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(len(data[0][0]), generator=generator)

        for idx in order.split(BATCH_SIZE):
            x, y = data[0][0][idx], data[0][1][idx]
            optimizer.zero_grad()
            loss = token_loss(model, x, y)
            loss.backward()
            optimizer.step()


        val_loss = evaluate(model, data[1])                                          # Validation loss
        history.append([evaluate(model, data[0]), val_loss])                                         
        if val_loss < best_val:                                                      # Select lowest validation loss
            best_val = val_loss
            best_weights = deepcopy(model.state_dict())
            best_epoch = epoch + 1

    model.load_state_dict(best_weights)                                             # Restore selected model
    CHECKPOINTS.mkdir(exist_ok=True)
    filename = name.lower().replace(" + ", "_").replace(" ", "_")
    torch.save(model.state_dict(), CHECKPOINTS / f"{filename}_{SEED}.pt")          # Save selected model weights
    return dict(model=name, epochs=EPOCHS, best_epoch=best_epoch, history=history,
                train_loss=evaluate(model, data[0]), val_loss=evaluate(model, data[1]),
                test_loss=evaluate(model, data[2]),
                parameters=sum(p.numel() for p in model.parameters()),
                seconds=time.perf_counter() - start)


def run_flat_models():                                                              # Run all comparison models
    data, words = load_data()
    return [train_flat(data, words, name, **settings)
            for name, settings in VARIANTS.items()]
