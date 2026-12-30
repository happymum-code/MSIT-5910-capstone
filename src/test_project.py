from data_preprocessing import split_dialogues, RAW, DIALOGUES
from neural_network import evaluate, FractalNetwork, load_data
from flat_network import evaluate as flat_evaluate, load_data as flat_load_data, make_flat
from plot_results import plot_results, ROOT
from text_generation import chat
from torch import load
from matplotlib import pyplot as plt

def test_split_dialogues():                                      # Test the main data preprocessing function
    groups = split_dialogues(
    [p.read_text(encoding="utf-8") for p in sorted(RAW.glob("*.txt"))],
    [p.read_text(encoding="utf-8") for p in sorted(DIALOGUES.glob("*.txt"))]
    )
    assert len(groups) == 3

def test_evaluate():                                             # Test the fractal neural network (output on the test set)
    data, words, _ = load_data()
    model = FractalNetwork(len(words))
    loss = evaluate(model, data[2])
    assert 0 <= loss < float("inf") 

def test_flat_evaluate():                                        # Test the flat neural network
    data, words = flat_load_data()
    model = make_flat(len(words))
    loss = flat_evaluate(model, data[2])     
    assert 0 <= loss < float("inf")

def test_plot_results(monkeypatch):                              # Test visualization of the results
    results = load(ROOT / "results.pt", weights_only=True)
    monkeypatch.setattr(plt, "show", lambda: None)
    plt.close("all")
    plot_results(results)
    assert len(plt.get_fignums()) == 2
    plt.close("all")

def test_chat(monkeypatch, capsys):                              # Test text generation
    inputs = iter(["hello", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    chat()
    output = capsys.readouterr().out
    assert any(line[8:].strip() for line in output.splitlines() if line.startswith("Fractal:"))
