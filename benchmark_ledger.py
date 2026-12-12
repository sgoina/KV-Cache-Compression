"""Deterministic long-context cases with interleaved evidence and similar records."""

import random


def ledger_prompt(tokenizer, length, index, seed, tail_tokens=0):
    rng = random.Random(f"{seed}/{length}/{index}")
    names = rng.sample(range(1000, 10000), length // 8 + 16)
    codes = rng.sample(range(10000, 100000), len(names))
    station, route, other = names[:3]
    answer, obsolete, wrong = map(str, codes[:3])
    task = ("revision", "join", "list")[index % 3]
    tail_record = f"Withdrawn notice: the proposed access code for station {station} was {wrong}."
    if task == "revision":
        question = f"What is the published access code for station {station}? Give only its five digits."
        evidence = [f"Published access code for station {station}: {answer}.",
                    f"Expired access code for station {station}: {obsolete}."]
        targets = [answer]
        limit = 16
    elif task == "join":
        question = (f"Find the published station assignment for route {route}, then give only that station's "
                    "published five-digit access code.")
        evidence = [f"Published assignment: route {route} uses station {station}.",
                    f"Published access code for station {station}: {answer}.",
                    f"Published access code for station {other}: {wrong}."]
        tail_record = f"Withdrawn plan: route {route} would use station {other}."
        targets = [answer]
        limit = 24
    else:
        count = 6 if index // 3 % 2 == 0 else 10
        stations = names[:count]
        targets = list(map(str, codes[:count]))
        evidence = [f"Published access code for station {name}: {code}."
                    for name, code in zip(stations, targets, strict=True)]
        question = (f"Give the published access codes for stations {', '.join(map(str, stations))}. "
                    "List only the five-digit codes, in the order asked, separated by commas.")
        limit = 80

    slots = len(evidence)
    locations = [0.10 + 0.74 * i / (slots - 1) + rng.uniform(-0.025, 0.025) for i in range(slots)]
    rng.shuffle(locations)
    inserts = list(zip(locations, evidence, strict=True)) + [(0.995, tail_record)]
    marker = "__LEDGER__"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Use the station ledger. Only published entries are valid.\n"
                                    f"{marker}\n\nQuestion: {question}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    head, tail = (tokenizer.encode(part, add_special_tokens=False) for part in prompt.split(marker))
    notes = [(location, tokenizer.encode(f"\n{line}\n", add_special_tokens=False))
             for location, line in sorted(inserts)]
    remaining = length - len(head) - len(tail) - sum(len(tokens) for _, tokens in notes)
    filler = "".join(f"Published access code for station {name}: {code}.\n"
                     for name, code in zip(names[16:], codes[16:], strict=True))
    filler = tokenizer.encode(filler, add_special_tokens=False, verbose=False)
    if not 0 <= remaining <= len(filler):
        raise ValueError(f"Ledger case {task}/{index} cannot fit in {length} tokens")
    body = []
    cursor = 0
    for location, note in notes:
        offset = int(location * remaining)
        body.extend(filler[cursor:offset])
        body.extend(note)
        cursor = offset
    body.extend(filler[cursor:remaining])
    short = head + body[-tail_tokens:] + tail if tail_tokens else None
    return f"ledger/{task}/{length}/{index}", head + body + tail, targets, limit, short
