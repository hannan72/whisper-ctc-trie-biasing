import itertools

import pytest
import torch

from biasing.verifier import NEG, keyword_llr, normalise_for_ctc

BLANK = 0


def collapse(path):
    out, prev = [], None
    for p in path:
        if p != prev and p != BLANK:
            out.append(p)
        prev = p
    return out


def brute_force(logp, seq):
    """Best per-token LLR over every span and every CTC alignment inside it that starts
    on the first token and ends on the last."""
    llr = logp - logp.max(dim=-1, keepdim=True).values
    t_max, vocab = logp.shape
    best = NEG
    for start in range(t_max):
        for end in range(start, t_max):
            for path in itertools.product(range(vocab), repeat=end - start + 1):
                if path[0] != seq[0] or path[-1] != seq[-1] or collapse(path) != list(seq):
                    continue
                score = sum(float(llr[start + i, p]) for i, p in enumerate(path))
                best = max(best, score)
    return best / len(seq)


def test_matches_brute_force():
    torch.manual_seed(0)
    seqs = [[1], [2, 3], [1, 1], [3, 1, 2], [2, 2, 1], [1, 2, 1]]
    for _ in range(5):
        logp = torch.log_softmax(torch.randn(6, 4) * 2, dim=-1)
        got = keyword_llr(logp, seqs, BLANK)
        for s, g in zip(seqs, got.tolist()):
            assert g == pytest.approx(brute_force(logp, s), abs=1e-4), s


def planted(tokens, vocab=8, sharp=12.0):
    """Peaky posteriors that spell `tokens` (frame labels, blanks included)."""
    logits = torch.zeros(len(tokens), vocab)
    for t, tok in enumerate(tokens):
        logits[t, tok] = sharp
    return torch.log_softmax(logits, dim=-1)


def test_spoken_keyword_scores_zero_and_absent_one_is_rejected():
    logp = planted([0, 5, 0, 0, 3, 4, 0, 6, 0])
    present, absent, partial = keyword_llr(logp, [[3, 4], [2, 1], [3, 7]], BLANK).tolist()
    assert present == pytest.approx(0.0, abs=1e-3)
    assert absent < -8
    assert partial < -4


def test_repeated_token_needs_a_blank_between():
    with_blank = planted([2, 0, 2])
    without = planted([2, 2, 2])
    assert keyword_llr(with_blank, [[2, 2]], BLANK)[0] == pytest.approx(0.0, abs=1e-3)
    assert keyword_llr(without, [[2, 2]], BLANK)[0] < -4


def test_mixed_lengths_empty_sequences_and_chunking():
    logp = planted([1, 0, 2, 3, 0, 4, 5, 6])
    seqs = [[1], [], [2, 3], [4, 5, 6], [6, 5, 4]]
    whole = keyword_llr(logp, seqs, BLANK)
    chunked = keyword_llr(logp, seqs, BLANK, chunk=2)
    assert torch.allclose(whole, chunked)
    assert whole[1] == NEG
    assert whole[0] == pytest.approx(0.0, abs=1e-3)
    assert whole[3] == pytest.approx(0.0, abs=1e-3)
    assert whole[4] < -4


def test_normalise_for_ctc():
    assert normalise_for_ctc("  Jean-Luc  PICARD's ") == "jean luc picard's"
