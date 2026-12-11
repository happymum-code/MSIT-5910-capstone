
from collections import Counter                                                    
from pathlib import Path
import re
from nltk.tokenize import TweetTokenizer

ROOT = Path(__file__).resolve().parent                                              # Project paths
RAW = ROOT / "Information" / "Raw"
DIALOGUES = ROOT / "Information" / "Dialogues"
TRAIN = ROOT / "texttest"/"train.txt"
VAL = ROOT / "texttest"/"validation.txt"
TEST = ROOT / "texttest"/"test.txt"

tokenize = TweetTokenizer(preserve_case=False).tokenize                             # Tokenization (lowercase)
GREEN, RESET = '\033[32m', '\033[0m'

QUOTES = re.compile(r'“([^”]+)”|"([^"]+)"')                                         # Quotation marks
SPEECH = re.compile(                                                                # Speech markers
    r'\b(say|says|said|asked|replied|answered|cried|whispered)\b',
    re.I
)

def vocabulary(pairs):                                                              # Collect unique tokens
    return {word for prompt, reply in pairs for word in prompt + reply}

def patterns(pair):                                                                 # Shared token patterns
    return {
        tuple(tuple(None if t == w else t for t in line)
              for line in pair)
        for w in set(pair[0]) & set(pair[1]) if w.isalpha()
    }

def shorten(tokens):                                                                # Shorten literary responses
    if len(tokens) <= 7:
        return tokens[:-1] + (".",) if tokens[-1:] == (",",) else tokens
    for i in range(6, 0, -1):
        if tokens[i] in (",", ".", "!", "?", ";", ":"):
            return tokens[:i] + (".",)
    return ()

def split_dialogues(raw_texts, ready_texts):                                        # Data preprocessing
    pairs, seen, dialogues = [], set(), []

    for text in ready_texts:                                                        # Prepared dialogue blocks
        dialogues.extend(
            b.splitlines() for b in re.split(r'\n\s*\n', text.strip())
        )
    ready_count = len(dialogues)

    for text in raw_texts:                                                          # Literary text processing
        dialogues.append([])
        for paragraph in re.split(r'\n\s*\n', text):                                # Identify paragraph boundaries
            quotes = [a or b for a, b in QUOTES.findall(paragraph)]
            if quotes and (paragraph.lstrip().startswith(('“', '"'))
                           or SPEECH.search(QUOTES.sub("", paragraph))):
                speech = " ".join(quotes).strip()
                dialogues[-1].append(
                    re.split(r'(?<=[.!?])\s+', speech, maxsplit=1)[0]               # Keep the first sentence
                )
            else:
                dialogues.append([])

    for i, dialogue in enumerate(dialogues):
        lines = [tuple(tokenize(line)) for line in dialogue if line.strip()]

        for prompt, reply in zip(lines[::2], lines[1::2]):                          # Form pairs; discard an unpaired turn
            if i >= ready_count:                                                    # Shorten only literary responses
                reply = shorten(reply)

            pair = (prompt, reply)

            if len(prompt) > 16 or len(reply) > 7 or not all(pair):                  # Check sequence length
                continue

            if pair not in seen:                                                    # Remove duplicate pairs
                pairs.append(pair)
                seen.add(pair)

    words = [set(p + r) for p, r in pairs]
    forms = [patterns(pair) for pair in pairs]
    form_counts = Counter(f for fs in forms for f in fs)
    counts = Counter(w for vocab in words for w in vocab)
    prompts = Counter(p for p, r in pairs)
    held = set()
    groups = [[], [], []]
    target = round(len(pairs) * 0.15)                                               # Target: 15% per holdout set

    for i in range(len(pairs)):                                                     # Split complete pairs
        group = min(groups[1:], key=len)
        if len(group) == target:
            break
        if prompts[pairs[i][0]] > 1:                                                # Keep repeated prompts in training
            continue
        if not all(counts[w] > 1 for w in words[i]):                                 # Keep every token in training
            continue

        form_counts.subtract(forms[i])

        if not all(any(form_counts[f] >= 2 for f in forms[j])
                   for j in held | {i}):                                            # At least two training pattern examples
            form_counts.update(forms[i])
            continue

        group.append(pairs[i])
        held.add(i)
        counts.subtract(words[i])

    groups[0] = [pair for i, pair in enumerate(pairs) if i not in held]              # Remaining pairs form the training set
    train, val, test = map(set, groups)
    unknown = (vocabulary(val) | vocabulary(test)) - vocabulary(train)              # Check unknown tokens
    prompt_sets = [{p for p, _ in group} for group in groups]                        # Check prompt overlap

    if (unknown or train & val or train & test or val & test
            or prompt_sets[0] & prompt_sets[1] or prompt_sets[0] & prompt_sets[2]
            or prompt_sets[1] & prompt_sets[2] or not val or not test):
        raise ValueError(f'Train: {len(train)}, Val: {len(val)}, Test: {len(test)}, Unknown: {unknown}')

    return groups


def print_split(groups):                                                            # Preprocessing results
    train_words = vocabulary(groups[0])
    train_forms = Counter(f for pair in groups[0] for f in patterns(pair))
    total = sum(map(len, groups))

    print(f'{"Split":12} {"Pairs":>7} {"Share":>8} {"Words":>7} {"Unknown":>9} {"Coverage":>10}')
    print('-' * 60)

    for name, group in zip(('Train', 'Validation', 'Test'), groups):
        words = vocabulary(group)
        unknown = len(words - train_words)
        print(f'{name:12} {len(group):7d} {len(group)/total:7.2%} {len(words):7d} {GREEN}{unknown:9d} {(len(words)-unknown)/len(words):10.2%}{RESET}')

    pairs = list(map(set, groups))
    prompts = [{p for p, _ in group} for group in groups]

    for name, (a, b) in zip(('Train/Validation', 'Train/Test', 'Validation/Test'), ((0, 1), (0, 2), (1, 2))):
        print(f'{name:17} pairs overlap: {len(pairs[a] & pairs[b])} | prompt overlap: {len(prompts[a] & prompts[b])}')

    for name, group in zip(('Validation', 'Test'), groups[1:]):                      # Report pattern coverage
        covered = sum(any(train_forms[f] >= 2 for f in patterns(pair))
                      for pair in group)
        print(f'{name:12} pattern coverage: {GREEN}{covered}/{len(group)} ({covered/len(group):.2%}){RESET}')

    if any(len(g) != round(total * .15) for g in groups[1:]):
        print('Warning: target split proportions cannot be reached by this selection.')


if __name__ == "__main__":
    groups = split_dialogues(
        [p.read_text(encoding="utf-8") for p in sorted(RAW.glob("*.txt"))],
        [p.read_text(encoding="utf-8") for p in sorted(DIALOGUES.glob("*.txt"))]
    )

    for path, group in zip((TRAIN, VAL, TEST), groups):                              # Save the three datasets
        path.write_text("\n\n".join("\n".join(map(" ".join, pair)) for pair in group), encoding="utf-8")
    print_split(groups)
