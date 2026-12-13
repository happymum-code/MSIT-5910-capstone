from collections import Counter, defaultdict                                       
from pathlib import Path
import re
from random import Random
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

def related(prompt, reply):                                                         # Find similar words
    stop = {"i", "you", "he", "she", "we", "they", "it",
            "a", "the", "is", "are", "am", "do", "does",
            "what", "where", "when", "how", "yes", "no"}

    p = {w for w in prompt if w.isalpha() and w not in stop}
    r = {w for w in reply if w.isalpha() and w not in stop}

    return bool(p & r)

def shorten(tokens, minimum, maximum):                                               # Keep complete literary sentences
    abbreviations = {
        "mr", "mrs", "ms", "dr", "prof", "jr", "sr", "rev", "gen",
        "col", "capt", "lt", "sgt", "st", "mt", "no", "nos", "vol",
        "fig", "dept", "gov", "sen", "hon", "maj", "adm", "ave",
        "blvd", "rd", "inc", "ltd", "co", "etc"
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
                              else zip(lines[::2], lines[1::2])):                    # Form pairs; discard an unpaired turn
            if i >= ready_count:                                                     # Shorten only literary dialogues
                prompt = shorten(prompt, 14, 16)
                reply = shorten(reply, 6, 7)

                if not related(prompt, reply):
                    continue

            pair = (prompt, reply)

            if len(prompt) > 16 or len(reply) > 7 or not all(pair):                  # Check sequence length
                continue

            if pair not in seen:                                                     # Remove duplicate pairs
                pairs.append(pair)
                seen.add(pair)

    prompt_groups = defaultdict(list)
    counts = Counter()
    pairs = [(p, r) for p, r in pairs if p[-1] == "?" and p != r]
    for pair in pairs:
        prompt_groups[pair[0]].append(pair)
        counts.update(word_roles(pair))

    choices = list(prompt_groups.values())
    form_counts = Counter(f for pair in pairs for f in patterns(pair))
    groups = [[], [], []]
    target = round(len(pairs) * 0.15)

    def score(pair):
        return max((form_counts[f] for f in patterns(pair)), default=0)

    rows = []
    for group_pairs in choices:                                                     # Keep one reply per question
        pair = max(group_pairs, key=score)
        rows.append(pair)
        for other in group_pairs:
            if other != pair:
                counts.subtract(word_roles(other))

    forms = Counter(f for pair in rows for f in patterns(pair))                     # Group questions 
    families = defaultdict(list)
    for pair in rows:
        form = max(sorted(patterns(pair), key=repr), key=forms.get, default=None)
        if forms[form] >= 3 and len(prompt_groups[pair[0]]) == 1:
            families[form].append(pair)

    rng = Random(42)
    queue = []
    for form, family in families.items():
        rng.shuffle(family)
        for i, pair in enumerate(family):
            queue.append(((i + rng.random()) / len(family), pair, form))
    queue.sort()
   
    initial_counts = counts                                                         # Recalculate the share 
    tried = set()
    while target not in tried:
        tried.add(target)
        counts = initial_counts.copy()
        form_counts = forms.copy()
        balance = Counter()

        for _, pair, form in queue:                                                 # Balance each pattern between validation and test
            if len(groups[1]) + len(groups[2]) == 2 * target:
                break
            used = word_roles(pair)
            used_forms = patterns(pair)
            protected = {form} | (used_forms & balance.keys())

            group_index = 1 if len(groups[1]) <= len(groups[2]) else 2
            if balance[form] < 0 and len(groups[1]) < target:
                group_index = 1
            elif balance[form] > 0 and len(groups[2]) < target:
                group_index = 2

            if (len(groups[group_index]) < target
                    and all(counts[word] > 1 for word in used)
                    and all(form_counts[f] >= 3 for f in protected)):
                groups[group_index].append(pair)
                counts.subtract(used)
                form_counts.subtract(used_forms)
                balance[form] += 1 if group_index == 1 else -1

        held_pairs = set(groups[1] + groups[2])
        groups[0] = [pair for pair in rows if pair not in held_pairs]
        extra = augment(groups[0], prompt_groups)
        groups[0].extend(extra)
        size = round((len(rows) + len(extra)) * 0.15)
        if size == target:
            break
        target = size
        groups[1].clear()
        groups[2].clear()
    else:
        raise ValueError("Cannot reach a stable 15% split")

    train, val, test = map(set, groups)
    unknown = (vocabulary(val) | vocabulary(test)) - vocabulary(train)
    prompt_sets = [{p for p, _ in group} for group in groups]
    if (unknown or train & val or train & test or val & test
            or prompt_sets[0] & prompt_sets[1] or prompt_sets[0] & prompt_sets[2]
            or prompt_sets[1] & prompt_sets[2] or not val or not test
            or len(val) != target or len(test) != target):
        raise ValueError(f'Train: {len(train)}, Val: {len(val)}, Test: {len(test)}, Unknown: {unknown}')

    check_split(groups)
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


def word_groups(pairs):                                                               # Collect words groups
    groups = defaultdict(set)
    for pair in pairs:
        for side, line in enumerate(pair):
            for left, word, right in zip(line, line[1:], line[2:]):
                if word.isalpha():
                    groups[side, left, right].add(word)
    return groups

def by_pattern(pairs):
    groups = defaultdict(list)
    for i, pair in enumerate(pairs):
        for form in patterns(pair):
            groups[form].append(i)
    return groups

def word_roles(pair):
    return {(0, w) for w in pair[0]} | {(1, w) for w in pair[1]}

def fill(form, word):
    return tuple(tuple(word if t is None else t for t in line) for line in form)

def augment(train, forbidden):
    groups = word_groups(train)
    choices = defaultdict(list)
    for (p, r), indices in by_pattern(train).items():
        if p.count(None) != 1 or r.count(None) != 1:
            continue
        i, j = p.index(None), r.index(None)
        if not 0 < i < len(p) - 1 or not 0 < j < len(r) - 1:
            continue
        if question(r):
            continue
        words = groups[0, p[i - 1], p[i + 1]] & groups[1, r[j - 1], r[j + 1]]
        for word in words - set(p + r):
            prompt, reply = fill((p, r), word)
            if prompt not in forbidden:
                choices[prompt].append((len(indices), reply))
    extra = [(p, max(choices[p])[1]) for p in sorted(choices)]
    return Random(43).sample(extra, len(extra))

def check_split(groups):
    target = round(sum(map(len, groups)) * 0.15)
    train, val, test = map(set, groups)
    if not val or not test or len(val) != target or len(test) != target:
        raise ValueError("Unexpected split sizes")

    rows = [pair for group in groups for pair in group]
    if len({p for p, r in rows}) != len(rows):
        raise ValueError('Repeated question')
    counts = Counter(f for pair in train for f in patterns(pair))
    known = {k for pair in train for k in word_roles(pair)}
    for p, r in rows:
        if not 0 < len(p) <= 16 or not 0 < len(r) <= 7 or p[-1] != "?":
            raise ValueError("Invalid question or answer")
    for pair in val | test:
        if word_roles(pair) - known or not any(counts[f] >= 2 for f in patterns(pair)):
            raise ValueError(f"Unknown word or pattern in {pair}")
    return groups


if __name__ == "__main__":
    groups = split_dialogues(
        [p.read_text(encoding="utf-8") for p in sorted(RAW.glob("*.txt"))],
        [p.read_text(encoding="utf-8") for p in sorted(DIALOGUES.glob("*.txt"))]
    )

    for path, group in zip((TRAIN, VAL, TEST), groups):                              # Save the three datasets
        path.write_text("\n\n".join("\n".join(map(" ".join, pair)) for pair in group), encoding="utf-8")
    print_split(groups)
