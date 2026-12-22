"""Keeps the context within a token budget."""


def estimate_tokens(text):
    # Rough rule for English: about 4 characters per token.
    return len(text) // 4 + 1


def fit_to_budget(chunks, budget):
    """Keep the highest-ranked chunks that fit, then order them by time."""
    selected, used = [], 0
    for chunk in chunks:
        cost = estimate_tokens(chunk["text"]) + 10
        if used + cost <= budget:
            selected.append(chunk)
            used += cost
    return sorted(selected, key=lambda c: c["start"])


def format_sources(chunks):
    return "\n\n".join(
        f"SOURCE [{i}] (at {int(c['start'])}s)\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
