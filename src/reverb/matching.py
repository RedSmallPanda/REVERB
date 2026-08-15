from __future__ import annotations

import random
import string

from .client import ChatClient
from .prompts import MATCH_CANDIDATE, NONE_OPTION
from .schemas import MatchVerdict

LETTERS = string.ascii_uppercase


def length_ratio(a: str, b: str) -> float:
    la, lb = max(len(a.split()), 1), max(len(b.split()), 1)
    return min(la, lb) / max(la, lb)


def run_matcher(client: ChatClient, model: str, description: str, target: str,
                others: list[str], distractors: list[str], rng: random.Random,
                temperature: float, n_votes: int) -> MatchVerdict:
    votes_target = 0
    for vote in range(n_votes):
        options = [target] + others + distractors
        rng.shuffle(options)
        options.append(NONE_OPTION)
        target_idx = options.index(target)
        lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
        letters = [LETTERS[i] for i in range(len(options))]

        resp = client.chat(
            model=model,
            messages=[{"role": "user", "content": MATCH_CANDIDATE.format(
                description=description, options="\n".join(lines))}],
            temperature=temperature, max_tokens=8, sample_index=vote,
        )
        text = resp["text"].strip().upper()
        selected = next((i for i, letter in enumerate(letters)
                         if text.startswith(letter)), -1)
        if selected == target_idx:
            votes_target += 1

    return MatchVerdict(
        selected_is_target=(votes_target * 2 > n_votes),
        votes_target=votes_target,
        votes_total=n_votes,
        confidence=votes_target / n_votes,
        confidence_source="consistency",
    )
