"""Measure suffix-copy opportunities on an existing greedy token trace.

Input JSON contains integer lists prompt, output and chunks. The first chunk
is the initial publication. Subsequent chunks may include a plain final step.
No model runs here. Each probe starts at an observed round boundary, so
overlapping proposals must not be added together as independent gains.
"""

import argparse
import json
from collections import defaultdict
from itertools import accumulate
from pathlib import Path


def measure(prompt, output, chunks, *, width=7, minimum=12):
    if not 3 <= minimum <= 64 or width < 2:
        raise ValueError("expected a match length in [3, 64] and width >= 2")
    if any(
        type(x) is not int or x < 0 for seq in (prompt, output, chunks) for x in seq
    ):
        raise ValueError("expected nonnegative integer IDs and lengths")
    if not chunks or min(chunks) == 0 or sum(chunks) != len(output):
        raise ValueError("positive chunks must partition the output")

    positions = defaultdict(list)
    history = []

    def extend(tokens):
        for token in tokens:
            history.append(token)
            if len(history) >= 3:
                ends = positions[tuple(history[-3:])]
                ends.append(len(history))
                if len(ends) > 32:
                    del ends[0]

    extend(prompt)
    eligible = 0
    covered = set()
    full = 0
    # Oracle restricted to recorded boundaries. A proposal can replace
    # several complete chunks if its matching prefix plus one verifier
    # token lands there. We may shorten it using hindsight. This ignores
    # the cost of wider verification and restoring the draft cache.
    boundaries = list(accumulate(chunks))
    savings = [0] * len(chunks)
    cursor = 0
    for i, chunk in enumerate(chunks[:-1]):
        savings[i + 1] = max(savings[i + 1], savings[i])
        extend(output[cursor : cursor + chunk])
        cursor += chunk
        # Reserve one output position for the verifier. Only committed
        # history participates in proposal selection, including tie breaks.
        best = minimum - 1
        source = None
        for end in reversed(positions[tuple(history[-3:])]):
            if end == len(history):
                continue
            length = 3
            while (
                length < min(end, 64)
                and history[end - length - 1] == history[-length - 1]
            ):
                length += 1
            if length > best:
                best, source = length, end
        if source is None:
            continue
        limit = min(width, len(output) - cursor - 1)
        draft = history[source : source + limit]
        if len(draft) < 2:
            continue
        eligible += 1
        matched = 0
        for offset, token in enumerate(draft):
            if output[cursor + offset] != token:
                break
            matched += 1
            covered.add(cursor + offset)
        else:
            full += 1
        for j in range(i + 2, len(chunks)):
            span = boundaries[j] - cursor
            if span > matched + 1:
                break
            if span >= 3:
                savings[j] = max(savings[j], savings[i] + j - i - 1)
    return {
        "oracle_saved": savings[-1],
        "rounds": len(chunks) - 1,
        "eligible": eligible,
        "full": full,
        "unique": len(covered),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--width", type=int, default=7)
    parser.add_argument("--minimum", type=int, default=12)
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    print(json.dumps(measure(**trace, width=args.width, minimum=args.minimum)))
