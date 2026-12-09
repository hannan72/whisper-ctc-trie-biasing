"""Token-level prefix trie and a shallow-fusion logits processor with bonus revocation.

The processor adds a bonus to the decoder's log-probabilities for every token that
extends a listed phrase, and takes the accumulated bonus back as soon as a partial
match breaks. A finished phrase keeps its bonus only if the next token does not glue
more letters onto it (so " Ann" is not rewarded inside " Annette"), and each phrase is
paid for at most `max_uses` times per hypothesis, which stops the decoder from looping
on a boosted word to collect the bonus again and again.

It works with any Hugging Face seq2seq model whose `generate` accepts a
`logits_processor`; nothing here is Whisper-specific except `build_trie`'s use of a
leading space to mark a word start.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
from transformers import LogitsProcessor


class TrieNode:
    __slots__ = ("children", "depth", "terminal", "phi", "pid")

    def __init__(self, depth: int):
        self.children: dict[int, TrieNode] = {}
        self.depth = depth
        self.terminal = False
        # Bonus outstanding while a hypothesis sits on this node.
        self.phi = 0.0
        # Phrase id of a terminal node; spelling variants of one phrase share it.
        self.pid = None


class TokenTrie:
    """Prefix trie over token ids with a per-node outstanding bonus `phi`.

    phi(node) = token_bonus * (first_token_scale + depth - 1)  [+ completion_bonus if terminal]

    `first_token_scale` < 1 pays less for the first, most ambiguous token of a phrase.
    """

    def __init__(self, token_bonus: float = 2.0, first_token_scale: float = 1.0,
                 completion_bonus: float = 0.0):
        self.token_bonus = float(token_bonus)
        self.first_token_scale = float(first_token_scale)
        self.completion_bonus = float(completion_bonus)
        self.root = TrieNode(0)
        self.num_phrases = 0
        self._root_adj: dict[tuple, torch.Tensor] = {}

    def _base_phi(self, depth: int) -> float:
        return self.token_bonus * (self.first_token_scale + depth - 1) if depth else 0.0

    def add(self, tokens: Sequence[int], pid: int | None = None) -> None:
        """Add one token sequence. Pass the same `pid` for variants of one phrase."""
        if not tokens:
            return
        node = self.root
        for t in tokens:
            nxt = node.children.get(int(t))
            if nxt is None:
                nxt = TrieNode(node.depth + 1)
                nxt.phi = self._base_phi(nxt.depth)
                node.children[int(t)] = nxt
            node = nxt
        if not node.terminal:
            node.terminal = True
            node.phi += self.completion_bonus
            node.pid = pid if pid is not None else ("auto", self.num_phrases)
            self.num_phrases += 1
        self._root_adj.clear()

    def __len__(self) -> int:
        return self.num_phrases

    def step(self, node: TrieNode, token: int, is_continuation: bool = False,
             exhausted: bool = False):
        """Advance one token.

        Returns (new_node, reward added to that token's score, pid of the phrase whose
        bonus was just made permanent or None). `exhausted` says the phrase on `node`
        has already been paid for as often as allowed.
        """
        child = node.children.get(token)
        if child is not None:
            return child, child.phi - node.phi, None
        # The match ends here. A finished phrase keeps its bonus unless the next
        # token continues the same word; an unfinished one always gives it back.
        kept = node.terminal and not is_continuation and not exhausted
        reward = 0.0 if kept else -node.phi
        done = node.pid if kept else None
        start = self.root.children.get(token)
        if start is not None:
            return start, reward + start.phi, done
        return self.root, reward, done

    def root_adjustment(self, vocab_size: int, device, dtype) -> torch.Tensor:
        key = (vocab_size, str(device), str(dtype))
        adj = self._root_adj.get(key)
        if adj is None:
            adj = torch.zeros(vocab_size, device=device, dtype=dtype)
            if self.root.children:
                idx = torch.tensor(list(self.root.children), device=device, dtype=torch.long)
                val = torch.tensor([c.phi for c in self.root.children.values()],
                                   device=device, dtype=dtype)
                adj[idx] = val
            self._root_adj[key] = adj
        return adj


def phrase_variants(phrase: str) -> list[str]:
    """Surface forms to put in the trie: as given, lower-case, and Capitalised Words."""
    p = " ".join(phrase.strip().split())
    if not p:
        return []
    forms = [p, p.lower(), " ".join(w[:1].upper() + w[1:].lower() for w in p.split(" "))]
    return list(dict.fromkeys(forms))


def build_trie(phrases: Iterable[str], tokenizer, *, token_bonus: float = 2.0,
               first_token_scale: float = 1.0, completion_bonus: float = 0.0,
               case_variants: bool = True) -> TokenTrie:
    """Tokenise each phrase (with a leading space, i.e. at a word start) into a trie."""
    trie = TokenTrie(token_bonus, first_token_scale, completion_bonus)
    for pid, phrase in enumerate(phrases):
        forms = phrase_variants(phrase) if case_variants else [" ".join(phrase.split())]
        for form in forms:
            if form:
                trie.add(tokenizer.encode(" " + form, add_special_tokens=False), pid)
    return trie


EMPTY_COUNTS: dict = {}


def advance(trie: TokenTrie, state, token: int, is_continuation: bool, max_uses: int | None):
    """One decoding step for a hypothesis. state = (node, {pid: times paid}).
    Returns (new_state, reward)."""
    node, counts = state
    exhausted = (max_uses is not None and node.terminal
                 and counts.get(node.pid, 0) >= max_uses)
    new, reward, done = trie.step(node, token, is_continuation, exhausted)
    if done is not None:
        counts = {**counts, done: counts.get(done, 0) + 1}
    return (new, counts), reward


def continuation_mask(tokenizer, vocab_size: int) -> torch.Tensor:
    """True for tokens that continue the current word (start with a letter or digit, no
    leading space). Special and timestamp tokens, punctuation and space-initial tokens
    are word boundaries."""
    special = set(tokenizer.all_special_ids)
    tokens = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for i, tok in enumerate(tokens):
        if i in special or not tok:
            continue
        if tok[0] in ("Ġ", "▁", " ") or tok.startswith("<|"):
            continue
        mask[i] = tok[0].isalnum()
    return mask


class TrieBiasLogitsProcessor(LogitsProcessor):
    """Shallow fusion of one trie (shared) or one trie per utterance into beam search.

    With per-utterance tries, row r of the beam batch belongs to utterance r // num_beams,
    which is how Hugging Face beam search lays rows out.
    """

    def __init__(self, tries, continuation: torch.Tensor | None = None, num_beams: int = 1,
                 max_uses: int | None = 2):
        self.num_beams = int(num_beams)
        self.max_uses = max_uses
        self.continuation = continuation
        self._cont_np = continuation.cpu().numpy() if continuation is not None else None
        self._cont_dev: dict[tuple, torch.Tensor] = {}
        self._cache: dict[tuple, tuple] = {}
        self._last_len = 0
        self.set_tries(tries)

    def set_tries(self, tries) -> None:
        self.shared = isinstance(tries, TokenTrie) or tries is None
        self.tries = tries
        self._cache.clear()
        self._last_len = 0

    def _is_cont(self, token: int) -> bool:
        return bool(self._cont_np[token]) if self._cont_np is not None else False

    def _state(self, trie: TokenTrie, b: int, seq: np.ndarray) -> tuple:
        key = (b, seq.tobytes())
        state = self._cache.get(key)
        if state is not None:
            return state
        prev = self._cache.get((b, seq[:-1].tobytes())) if len(seq) else None
        if prev is not None:
            tok = int(seq[-1])
            return advance(trie, prev, tok, self._is_cont(tok), self.max_uses)[0]
        state = (trie.root, EMPTY_COUNTS)
        for tok in seq.tolist():
            state, _ = advance(trie, state, tok, self._is_cont(tok), self.max_uses)
        return state

    def _adjustment(self, trie: TokenTrie, state: tuple, scores: torch.Tensor) -> torch.Tensor:
        node, counts = state
        vocab = scores.shape[-1]
        root_adj = trie.root_adjustment(vocab, scores.device, scores.dtype)
        if node is trie.root:
            return root_adj
        adj = root_adj.clone()
        exhausted = (self.max_uses is not None and node.terminal
                     and counts.get(node.pid, 0) >= self.max_uses)
        if node.terminal and not exhausted:
            if self.continuation is not None:
                key = (str(scores.device), str(scores.dtype))
                cont = self._cont_dev.get(key)
                if cont is None:
                    cont = self.continuation.to(scores.device, scores.dtype)
                    self._cont_dev[key] = cont
                adj -= node.phi * cont
        else:
            adj -= node.phi
        if node.children:
            idx = torch.tensor(list(node.children), device=scores.device, dtype=torch.long)
            val = torch.tensor([c.phi - node.phi for c in node.children.values()],
                               device=scores.device, dtype=scores.dtype)
            adj[idx] = val
        return adj

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        rows = scores.shape[0]
        if not self.shared and rows != len(self.tries) * self.num_beams:
            raise ValueError(
                f"{rows} beam rows do not match {len(self.tries)} tries x {self.num_beams} beams")
        ids = np.ascontiguousarray(input_ids.detach().cpu().numpy())
        if ids.shape[1] < self._last_len:
            self._cache.clear()
        self._last_len = ids.shape[1]
        new_cache: dict[tuple, tuple] = {}
        scores = scores.clone()
        for r in range(rows):
            b = 0 if self.shared else r // self.num_beams
            trie = self.tries if self.shared else self.tries[b]
            if trie is None or not trie.root.children:
                continue
            state = self._state(trie, b, ids[r])
            new_cache[(b, ids[r].tobytes())] = state
            scores[r] += self._adjustment(trie, state, scores)
        self._cache = new_cache
        return scores
