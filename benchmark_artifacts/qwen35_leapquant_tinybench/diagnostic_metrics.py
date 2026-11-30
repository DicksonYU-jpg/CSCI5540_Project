"""Metrics shared by the paired reasoning termination diagnostic."""
import re


LOOP_RULE = (
    "Before the first </think>, in the last 1,800 case-folded words or punctuation "
    "pieces from the last 16,000 characters, detect an adjacent repeat of a phrase "
    "of up to 100 pieces, at least 4 copies and at least 48 pieces in total."
)
PIECES = re.compile(r"\w+|[^\w\s]")


def loop_evidence(text):
    """Flag exact surface repetition, using the previous trace audit's rule."""
    reasoning = text.split("</think>", 1)[0]
    pieces = PIECES.findall(reasoning[-16000:].casefold())[-1800:]
    last = {}
    best_span = best_repetitions = 0
    best_phrase = None
    for i in range(len(pieces) - 3):
        signature = tuple(pieces[i:i + 4])
        j = last.get(signature)
        last[signature] = i
        if j is None:
            continue
        period = i - j
        if period > 100 or j + 4 * period > len(pieces):
            continue
        phrase = pieces[j:i]
        if not any(any(c.isalnum() for c in word) for word in phrase):
            continue
        end = i
        while pieces[end:end + period] == phrase:
            end += period
        span = end - j
        if span >= 48 and span >= 4 * period and span > best_span:
            best_span, best_repetitions = span, span // period
            best_phrase = " ".join(phrase)
    return {
        "flagged": best_phrase is not None,
        "repetitions": best_repetitions,
        "span": best_span,
        "phrase": best_phrase,
    }


def summarize(rows):
    """Counts and rates; rates are fractions, with no denominator reported as null."""
    rows = list(rows)
    capped_rows = [row for row in rows if row["finish_reason"] == "length"]
    n = len(rows)
    counts = {
        "loop": sum(r["loop"]["flagged"] for r in rows),
        "capped": len(capped_rows),
        "extracted": sum(not r["unextracted"] for r in rows),
        "think_closed": sum(r["think_closed"] for r in rows),
        "correct": sum(r["correct"] for r in rows),
    }
    capped_loop = sum(r["loop"]["flagged"] for r in capped_rows)
    return {
        "n": n,
        **counts,
        **{f"{key}_rate": count / n if n else None for key, count in counts.items()},
        "capped_loop": capped_loop,
        "loop_rate_among_capped": capped_loop / len(capped_rows) if capped_rows else None,
        "mean_output_tokens": sum(r["output_tokens"] for r in rows) / n if n else None,
    }
