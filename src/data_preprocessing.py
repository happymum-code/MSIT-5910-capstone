
from collections import Counter, defaultdict                                       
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

def related(prompt, reply):
    stop = {"i", "you", "he", "she", "we", "they", "it",
            "a", "the", "is", "are", "am", "do", "does",
            "what", "where", "when", "how", "yes", "no"}

    p = {w for w in prompt if w.isalpha() and w not in stop}
    r = {w for w in reply if w.isalpha() and w not in stop}

    return bool(p & r)

def shorten(tokens, minimum, maximum):                                               # Keep complete literary sentences
    abbreviations = {
        "mr", "mrs", "ms", "dr", "prof", "jr", "sr", "rev", "gen",
        "col", "capt", "lt", "sgt", "st", "mt"
    }

    for i, token in enumerate(tokens):
        if token not in (".", "!", "?"):
            continue
        if token == "." and i > 0 and tokens[i - 1].lower() in abbreviations:
            continue
        if i >= minimum or (i == len(tokens) - 1 and len(tokens) <= maximum):
            return tokens[:i + 1] if i + 1 <= maximum else ()

    return ()

def question(line):
    return bool(line and "?" in line[-1])

def dialogue_pairs(lines):
    shifted = {
        i for i in range(1, len(lines) - 1, 2)
        if question(lines[i]) and not question(lines[i + 1])
        and (not question(lines[i - 1]) or len(lines[i]) > 7)
    }
    for i in range(len(lines) - 1):
        original = i % 2 == 0 and i - 1 not in shifted and i + 1 not in shifted
        if original or i in shifted:
            yield lines[i], lines[i + 1]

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
                dialogues[-1].append(speech)                                        # Preserve speech until token checks
            else:
                dialogues.append([])

    for i, dialogue in enumerate(dialogues):
        lines = [tuple(tokenize(line)) for line in dialogue if line.strip()]

        for prompt, reply in (dialogue_pairs(lines) if i < ready_count
                              else zip(lines[::2], lines[1::2])):                          # Form pairs; discard an unpaired turn
            if i >= ready_count:                                                    # Shorten only literary dialogues
                prompt = shorten(prompt, 14, 16)
                reply = shorten(reply, 6, 7)

                if not related(prompt, reply):
                    continue

            pair = (prompt, reply)

            if len(prompt) > 16 or len(reply) > 7 or not all(pair):                  # Check sequence length
                continue

            if pair not in seen:                                                    # Remove duplicate pairs
                pairs.append(pair)
                seen.add(pair)

    prompt_groups = defaultdict(list)
    counts = Counter()
    for pair in pairs:
        prompt_groups[pair[0]].append(pair)
        counts.update(set(pair[0] + pair[1]))

    choices = list(prompt_groups.values())
    form_counts = Counter(f for pair in pairs for f in patterns(pair))
    groups = [[], [], []]
    target = round(len(pairs) * 0.15)

    for group_pairs in choices:
        used = Counter(word for pair in group_pairs
                       for word in set(pair[0] + pair[1]))
        used_forms = Counter(f for pair in group_pairs for f in patterns(pair))
        remaining_forms = form_counts - used_forms
        held_pairs = groups[1] + groups[2] + group_pairs
        group_index = 1 if len(groups[1]) <= len(groups[2]) else 2
        if (len(groups[group_index]) + len(group_pairs) <= target
                and all(counts[word] > count for word, count in used.items())
                and all(any(remaining_forms[f] >= 2 for f in patterns(pair))
                        for pair in held_pairs)):
            groups[group_index].extend(group_pairs)
            counts.subtract(used)
            form_counts.subtract(used_forms)
        else:
            groups[0].extend(group_pairs)

    train, val, test = map(set, groups)
    unknown = (vocabulary(val) | vocabulary(test)) - vocabulary(train)
    prompt_sets = [{p for p, _ in group} for group in groups]
    if (unknown or train & val or train & test or val & test
            or prompt_sets[0] & prompt_sets[1] or prompt_sets[0] & prompt_sets[2]
            or prompt_sets[1] & prompt_sets[2] or not val or not test
            or len(val) != target or len(test) != target):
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
