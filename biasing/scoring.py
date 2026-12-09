"""WER split into listed-word (B-WER) and unlisted-word (U-WER) error, after Le et al. 2021.

Same accounting as fbai-speech's is21_deep_bias/score.py: a reference word counts as
"biased" if it is in that utterance's set of reference rare words; substitutions and
deletions are charged to the reference word's class; an insertion is charged to B-WER
when the inserted word is one of those rare words, otherwise to U-WER.

`listed_insertions` is an extra false-accept count: inserted words that appear anywhere
in the utterance's bias list, distractors included.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment. Returns ops ('ok'|'sub'|'del'|'ins', ref_word, hyp_word)."""
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        ri, row, prev = ref[i - 1], cost[i], cost[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + (ri != hyp[j - 1]), prev[j] + 1, row[j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


@dataclass
class BiasScore:
    b_words: int = 0
    u_words: int = 0
    b_err: int = 0
    u_err: int = 0
    b_ins: int = 0            # listed words inserted although not spoken
    b_hit: int = 0            # reference rare words transcribed correctly
    errors: dict = field(default_factory=lambda: {"sub": 0, "del": 0, "ins": 0})

    def add(self, ref: Sequence[str], hyp: Sequence[str], rare: Iterable[str],
            bias_list: Iterable[str] | None = None) -> None:
        rare = set(rare)
        listed = set(bias_list) if bias_list is not None else rare
        for op, r, h in align(ref, hyp):
            if op == "ins":
                self.errors["ins"] += 1
                if h in rare:
                    self.b_err += 1
                else:
                    self.u_err += 1
                self.b_ins += h in listed
                continue
            biased = r in rare
            if biased:
                self.b_words += 1
            else:
                self.u_words += 1
            if op == "ok":
                self.b_hit += biased
            else:
                self.errors[op] += 1
                if biased:
                    self.b_err += 1
                else:
                    self.u_err += 1

    def summary(self) -> dict:
        tot = self.b_words + self.u_words
        pct = lambda a, b: round(100.0 * a / b, 2) if b else 0.0
        return {
            "WER": pct(self.b_err + self.u_err, tot),
            "U-WER": pct(self.u_err, self.u_words),
            "B-WER": pct(self.b_err, self.b_words),
            "rare_recall": pct(self.b_hit, self.b_words),
            "listed_insertions": self.b_ins,
            "ref_words": tot,
            "rare_words": self.b_words,
        }
