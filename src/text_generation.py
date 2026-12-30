import torch                                                                       
from nltk.tokenize import TweetTokenizer
from neural_network import (
    CHECKPOINTS, INPUT_LEN, OUTPUT_LEN, SEED,
    TRAIN_THRESHOLD, PAD, BOS, EOS, UNK, FractalNetwork
)

tokenize = TweetTokenizer(preserve_case=False).tokenize                             # Use the same tokenizer


@torch.no_grad() 
def chat():                                                                         # Text generation
    file = CHECKPOINTS / f"fractal_{SEED}.pt"
    saved = torch.load(file, map_location="cpu", weights_only=True)                 # Load checkpoint

    words = saved["words"]                                                          # Restore vocabulary
    vocab = {word: i for i, word in enumerate(words)}
    model = FractalNetwork(len(words))
    model.load_state_dict(saved["weights"])                                         # Restore selected model
    model.eval()

    epoch = min(range(len(saved["history"])),                                       # Find the lowest validation loss
            key=lambda i: saved["history"][i][1])
    tl, vl = saved["history"][epoch]
    print("Selected epoch:", epoch + 1)
    print("Training Loss:", tl)
    print("Validation Loss:", vl)
    print("Generalization Gap:", vl - tl)
    print("Connection records:", len(model.links))

    if tl > TRAIN_THRESHOLD:                                                        # Check training loss against threshold
        print("More training is needed.")

    while True:                                                                     # Interactive dialogue
        prompt = input("You: ").strip()
        if prompt.lower() == "/quit":
            break
        if not prompt:
            continue

        ids = [vocab.get(t, UNK) for t in tokenize(prompt)][-INPUT_LEN:]            # Tokenize and encode the input
        x = torch.tensor([[PAD] * (INPUT_LEN - len(ids)) + ids])                    # Pad input sequence
        y = torch.full((1, OUTPUT_LEN), PAD)

        reply = []
        for i in range(OUTPUT_LEN):                                                 # Generate tokens one by one
            scores, _ = model(x, y)
            scores[0, i, [PAD, BOS]] = -torch.inf
            token = scores[0, i].argmax().item()                                    # Select the highest-scoring token
            if token == EOS:                                                        # Stop at the end token
                break
            y[0, i] = token                                                         # Use generated token in the next step
            reply.append(words[token])

        print("Fractal:", " ".join(reply))                                          # Display generated response


if __name__ == "__main__":
    chat()
