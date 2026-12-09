import random

import pytest
import torch

from biasing.trie import EMPTY_COUNTS, TokenTrie, TrieBiasLogitsProcessor, advance

VOCAB = 20
# Tokens 10..19 "continue a word"; 0..9 are word starts / boundaries.
CONT = torch.zeros(VOCAB, dtype=torch.bool)
CONT[10:] = True


def run_state(trie, seq, cont=CONT, max_uses=None):
    state, total = (trie.root, EMPTY_COUNTS), 0.0
    for t in seq:
        state, r = advance(trie, state, t, bool(cont[t]) if cont is not None else False, max_uses)
        total += r
    return state, total


def run(trie, seq, cont=CONT, max_uses=None):
    state, total = run_state(trie, seq, cont, max_uses)
    return state[0], total


def make():
    trie = TokenTrie(token_bonus=2.0)
    trie.add([1, 11, 12])      # three-token name
    trie.add([2, 13])          # two-token name
    trie.add([2, 13, 14])      # longer name sharing a prefix
    trie.add([3])              # single-token name
    return trie


def test_full_match_keeps_bonus_after_boundary():
    trie = make()
    node, total = run(trie, [1, 11, 12, 5])
    assert node is trie.root
    assert total == pytest.approx(6.0)


def test_broken_partial_match_nets_zero():
    trie = make()
    for seq in ([1, 5], [1, 11, 5], [1, 11, 15], [2, 0]):
        node, total = run(trie, seq)
        assert node is trie.root
        assert total == pytest.approx(0.0), seq


def test_finished_phrase_is_revoked_when_word_continues():
    trie = make()
    _, total = run(trie, [3, 15])            # " Ann" + "ette"
    assert total == pytest.approx(0.0)
    _, total = run(trie, [3, 5])             # " Ann" + " said"
    assert total == pytest.approx(2.0)
    _, total = run(trie, [3, 15], cont=None)  # boundary check off
    assert total == pytest.approx(2.0)


def test_nested_phrases():
    trie = make()
    _, short = run(trie, [2, 13, 5])
    _, long = run(trie, [2, 13, 14, 5])
    _, broken = run(trie, [2, 13, 15])       # continues as some other word
    assert short == pytest.approx(4.0)
    assert long == pytest.approx(6.0)
    assert broken == pytest.approx(0.0)


def test_mismatch_token_can_start_a_new_phrase():
    trie = make()
    node, total = run(trie, [1, 11, 3])       # broken name, then a new one starts
    assert node is trie.root.children[3]
    assert total == pytest.approx(2.0)
    _, total = run(trie, [3, 3, 5])           # two finished names back to back
    assert total == pytest.approx(4.0)


def test_first_token_scale_and_completion_bonus():
    trie = TokenTrie(token_bonus=2.0, first_token_scale=0.5, completion_bonus=3.0)
    trie.add([1, 11, 12])
    _, partial = run(trie, [1, 11])
    assert partial == pytest.approx(2.0 * 1.5)
    _, full = run(trie, [1, 11, 12, 5])
    assert full == pytest.approx(2.0 * 2.5 + 3.0)
    _, broken = run(trie, [1, 11, 5])
    assert broken == pytest.approx(0.0)


def test_repeats_stop_paying_after_max_uses():
    trie = make()
    _, unlimited = run(trie, [3, 5] * 6)
    _, capped = run(trie, [3, 5] * 6, max_uses=2)
    _, back_to_back = run(trie, [3] * 6 + [5], max_uses=2)
    assert unlimited == pytest.approx(12.0)
    assert capped == pytest.approx(4.0)
    assert back_to_back == pytest.approx(4.0)
    # Variants of one phrase share the cap.
    shared = TokenTrie(2.0)
    shared.add([3], pid=0)
    shared.add([4], pid=0)
    _, total = run(shared, [3, 5, 4, 5, 3, 5, 4, 5], max_uses=2)
    assert total == pytest.approx(4.0)


@pytest.mark.parametrize("use_cont", [True, False])
@pytest.mark.parametrize("max_uses", [None, 1, 2])
def test_processor_matches_step_for_every_token(use_cont, max_uses):
    rng = random.Random(0)
    trie = make()
    cont = CONT if use_cont else None
    proc = TrieBiasLogitsProcessor(trie, cont, num_beams=1, max_uses=max_uses)
    pool = [1, 11, 12, 2, 13, 14, 3, 3, 5, 15, 0]
    for _ in range(200):
        seq = [rng.choice(pool) for _ in range(rng.randint(0, 9))]
        state, _ = run_state(trie, seq, cont, max_uses)
        base = torch.randn(1, VOCAB)
        out = proc(torch.tensor([seq], dtype=torch.long), base.clone())
        expected = torch.tensor([
            advance(trie, state, v, bool(cont[v]) if use_cont else False, max_uses)[1]
            for v in range(VOCAB)])
        assert torch.allclose(out[0] - base[0], expected, atol=1e-5), seq


def test_processor_incremental_cache_matches_replay():
    rng = random.Random(1)
    trie = make()
    cached = TrieBiasLogitsProcessor(trie, CONT)
    pool = [1, 11, 12, 2, 13, 14, 3, 5, 15]
    seq = []
    for _ in range(60):
        seq.append(rng.choice(pool))
        ids = torch.tensor([seq], dtype=torch.long)
        fresh = TrieBiasLogitsProcessor(trie, CONT)
        zeros = torch.zeros(1, VOCAB)
        assert torch.equal(cached(ids, zeros.clone()), fresh(ids, zeros.clone()))


def test_per_utterance_tries_follow_beam_rows():
    a, b = TokenTrie(1.0), TokenTrie(5.0)
    a.add([1])
    b.add([2])
    proc = TrieBiasLogitsProcessor([a, None, b], None, num_beams=2)
    ids = torch.zeros((6, 1), dtype=torch.long)
    out = proc(ids, torch.zeros(6, VOCAB))
    assert out[0, 1] == 1.0 and out[1, 1] == 1.0 and out[0, 2] == 0.0
    assert torch.count_nonzero(out[2:4]) == 0
    assert out[4, 2] == 5.0 and out[5, 2] == 5.0 and out[4, 1] == 0.0
    with pytest.raises(ValueError):
        proc(torch.zeros((5, 1), dtype=torch.long), torch.zeros(5, VOCAB))
