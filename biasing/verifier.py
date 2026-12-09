"""Acoustic verification of list entries against a CTC model's frame posteriors.

For each candidate phrase we find the best-scoring place in the utterance where the
phrase's token sequence could have been spoken (CTC Viterbi with a free start and end)
and compare it with what the CTC model itself preferred on those frames. The score is
a log-likelihood ratio per token: 0 means "as likely as the model's own best guess",
strongly negative means "not acoustically supported".
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import torch

NEG = -1e30


@torch.no_grad()
def keyword_llr(logp: torch.Tensor, token_seqs: Sequence[Sequence[int]], blank: int,
                chunk: int = 4096) -> torch.Tensor:
    """Per-token log-likelihood-ratio spotting score for each token sequence.

    logp: (T, V) frame log-posteriors of one utterance.
    Returns (N,) scores <= 0; empty sequences score NEG.
    """
    out = torch.full((len(token_seqs),), NEG, dtype=torch.float32, device=logp.device)
    order = [i for i, s in enumerate(token_seqs) if len(s) > 0]
    # Frame-wise ratio against the model's own best token on that frame.
    llr = (logp - logp.max(dim=-1, keepdim=True).values).float()
    for lo in range(0, len(order), chunk):
        idx = order[lo:lo + chunk]
        seqs = [token_seqs[i] for i in idx]
        out[torch.tensor(idx, device=logp.device)] = _keyword_llr_chunk(llr, seqs, blank)
    return out


def _keyword_llr_chunk(llr: torch.Tensor, seqs: Sequence[Sequence[int]], blank: int) -> torch.Tensor:
    device = llr.device
    n = len(seqs)
    lens = torch.tensor([len(s) for s in seqs], device=device)
    u_max = int(lens.max())
    s_max = 2 * u_max - 1
    # Extended states: y1, blank, y2, blank, ..., yU (no leading or trailing blank).
    labels = torch.full((n, s_max), blank, dtype=torch.long, device=device)
    valid = torch.zeros((n, s_max), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        labels[i, 0:2 * len(s) - 1:2] = torch.tensor(list(s), device=device)
        valid[i, :2 * len(s) - 1] = True
    # A token state may be entered straight from the previous token state (skipping the
    # blank) only when the two tokens differ.
    skip_ok = torch.zeros((n, s_max), dtype=torch.bool, device=device)
    if s_max >= 3:
        skip_ok[:, 2::2] = labels[:, 2::2] != labels[:, 0:-2:2]
        skip_ok &= valid
    last = (2 * lens - 2).unsqueeze(1)

    neg = torch.full((n, 1), NEG, device=device)
    d = torch.full((n, s_max), NEG, device=device)
    best = torch.full((n,), NEG, device=device)
    for t in range(llr.shape[0]):
        emit = llr[t][labels]
        prev1 = torch.cat([neg, d[:, :-1]], dim=1)
        cand = torch.maximum(d, prev1)
        if s_max >= 3:
            prev2 = torch.cat([neg, neg, d[:, :-2]], dim=1)
            cand = torch.maximum(cand, torch.where(skip_ok, prev2, neg))
        # The phrase may start on any frame at no cost.
        cand[:, 0] = torch.clamp(cand[:, 0], min=0.0)
        d = torch.where(valid, emit + cand, neg)
        best = torch.maximum(best, d.gather(1, last).squeeze(1))
    return best / lens.float()


_KEEP = re.compile(r"[^a-z0-9' ]+")


def normalise_for_ctc(text: str) -> str:
    """Lower-case, strip punctuation: the text form Parakeet-CTC English models emit."""
    return " ".join(_KEEP.sub(" ", text.lower()).split())


class CTCKeywordVerifier:
    """Wraps a Hugging Face CTC model (default: Parakeet-CTC) as a list-entry verifier."""

    # float32 by default: Parakeet-CTC 0.6b returns NaN logits in float16.
    def __init__(self, model_name: str = "nvidia/parakeet-ctc-0.6b", device: str = "cuda",
                 dtype: torch.dtype = torch.float32):
        from transformers import AutoModelForCTC, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForCTC.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
        self.device = device
        self.dtype = dtype
        self.tokenizer = self.processor.tokenizer
        vocab = self.model.config.vocab_size
        pad = getattr(self.model.config, "pad_token_id", None)
        # CTC blank: Parakeet puts it last; other HF CTC models use the pad token.
        self.blank = pad if pad is not None and 0 <= pad < vocab else vocab - 1
        self._tok_cache: dict[str, list[int]] = {}

    def tokenize(self, phrase: str) -> list[int]:
        key = normalise_for_ctc(phrase)
        ids = self._tok_cache.get(key)
        if ids is None:
            ids = self.tokenizer(key, add_special_tokens=False)["input_ids"] if key else []
            unk = getattr(self.tokenizer, "unk_token_id", None)
            ids = [i for i in ids if i != self.blank and i != unk]
            self._tok_cache[key] = ids
        return ids

    @torch.no_grad()
    def log_posteriors(self, audios: Sequence[np.ndarray], sampling_rate: int = 16000) -> list[torch.Tensor]:
        """Frame log-posteriors (T_i, V) for each utterance, padding frames removed."""
        feats = self.processor(list(audios), sampling_rate=sampling_rate, return_tensors="pt",
                               padding=True)
        feats = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                 for k, v in feats.items()}
        logits = self.model(**feats).logits.float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("CTC model produced non-finite logits; use dtype=torch.float32")
        logp = torch.log_softmax(logits, dim=-1)
        t_max = logp.shape[1]
        longest = max(len(a) for a in audios)
        out = []
        for i, a in enumerate(audios):
            t = max(1, min(t_max, int(np.ceil(t_max * len(a) / longest))))
            out.append(logp[i, :t])
        return out

    def score(self, logp: torch.Tensor, phrases: Sequence[str]) -> torch.Tensor:
        return keyword_llr(logp, [self.tokenize(p) for p in phrases], self.blank)

    def shortlist(self, logp: torch.Tensor, phrases: Sequence[str], top_k: int = 10,
                  threshold: float | None = None) -> list[tuple[str, float]]:
        """The `top_k` best-supported phrases, dropping any below `threshold`."""
        if not phrases:
            return []
        scores = self.score(logp, phrases)
        k = min(top_k, len(phrases))
        vals, idx = torch.topk(scores, k)
        picked = [(phrases[i], float(v)) for v, i in zip(vals.tolist(), idx.tolist())]
        if threshold is not None:
            picked = [(p, s) for p, s in picked if s >= threshold]
        return picked
