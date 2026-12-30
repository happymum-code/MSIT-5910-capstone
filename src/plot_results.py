from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent


def plot_results(results):                                                          # Plot training and validation losses
    import matplotlib.pyplot as plt

    colors = {
    "Fractal": "tab:blue",
    "Fractal (no dynamic)": "tab:purple",
    "FractalNet-inspired": "tab:red",
    "Flat": "gray",
    "Flat + Dropout": "tab:orange",
    "Flat + Weight Decay": "tab:green"
}

    plt.figure(figsize=(15, 7))

    for i, result in enumerate(results, 1):
        train_loss, val_loss = zip(*result["history"])
        epochs = range(1, len(train_loss) + 1)
        color = colors[result["model"]]

        plt.subplot(2, 3, i)
        plt.plot(epochs, train_loss, color=color, label='Training loss')
        plt.plot(epochs, val_loss, color=color, linestyle='--', label='Validation loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(result["model"])
        plt.legend()

    plt.tight_layout()

    n = min(result["epochs"] for result in results)                                 # Compare the gap over the same epochs
    epochs = range(1, n + 1)

    plt.figure(figsize=(8, 4))

    for result in results:
        gap = [vl - tl for tl, vl in result["history"][:n]]
        plt.plot(epochs, gap, color=colors[result["model"]], label=result["model"])

    
    plt.plot([1, n], [0, 0], linestyle='--', color='lightgray')
    plt.xlabel('Epoch')
    plt.ylabel('Validation loss - Training loss')
    plt.title('Generalization Gap')
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
    plt.subplots_adjust(left=0.1, right=0.72)
    plt.show()

if __name__ == "__main__":
    results = torch.load(ROOT / "results.pt", weights_only=True)
    plot_results(results)
