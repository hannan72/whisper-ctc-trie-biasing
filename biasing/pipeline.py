"""Whisper wrapper that decodes with a prompt, a trie, or a CTC-verified per-utterance trie."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from transformers import LogitsProcessorList, WhisperForConditionalGeneration, WhisperProcessor

from .trie import TokenTrie, TrieBiasLogitsProcessor, continuation_mask, phrase_variants

# Whisper's prompt slot holds (448 // 2) - 1 tokens.
MAX_PROMPT_TOKENS = 223


class BiasedWhisper:
    def __init__(self, model_name: str = "openai/whisper-large-v3-turbo", device: str = "cuda",
                 dtype: torch.dtype = torch.float16, num_beams: int = 5,
                 language: str | None = "en"):
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype).to(device).eval()
        self.tokenizer = self.processor.tokenizer
        self.device, self.dtype = device, dtype
        self.num_beams = num_beams
        self.language = language
        self.continuation = continuation_mask(self.tokenizer, self.model.config.vocab_size)

    def make_trie(self, phrases: Sequence[str], case_variants: bool = True, **bonus) -> TokenTrie:
        """Build a trie; tokenisations are cached, so per-utterance tries are cheap."""
        if not hasattr(self, "_variant_tokens"):
            self._variant_tokens: dict[tuple, list[list[int]]] = {}
        trie = TokenTrie(**bonus)
        for pid, phrase in enumerate(phrases):
            key = (phrase, case_variants)
            seqs = self._variant_tokens.get(key)
            if seqs is None:
                forms = phrase_variants(phrase) if case_variants else [" ".join(phrase.split())]
                seqs = [self.tokenizer.encode(" " + f, add_special_tokens=False) for f in forms if f]
                self._variant_tokens[key] = seqs
            for seq in seqs:
                trie.add(seq, pid)
        return trie

    def prompt_ids(self, phrases: Sequence[str]) -> torch.Tensor | None:
        """A comma-separated list as Whisper's previous-text prompt. Phrases are taken in
        order until the 223-token slot is full; the rest are dropped."""
        kept: list[str] = []
        for p in phrases:
            ids = self.tokenizer.encode(" " + ", ".join(kept + [p]), add_special_tokens=False)
            if len(ids) > MAX_PROMPT_TOKENS:
                break
            kept.append(p)
        if not kept:
            return None
        return self.processor.get_prompt_ids(", ".join(kept), return_tensors="pt").to(self.device)

    @torch.no_grad()
    def transcribe(self, audios: Sequence[np.ndarray], tries=None, prompt_ids=None,
                   boundary_check: bool = True, max_uses: int | None = 2,
                   sampling_rate: int = 16000, max_new_tokens: int | None = None) -> list[str]:
        """Transcribe clips of up to 30 s.

        tries: None, one TokenTrie shared by the batch, or one (or None) per clip.
        max_uses: how many times one phrase may earn its bonus in a clip (None = no cap).
        prompt_ids: an optional prompt shared by the whole batch.
        """
        feats = self.processor.feature_extractor(
            list(audios), sampling_rate=sampling_rate, return_tensors="pt",
            return_attention_mask=True)
        kwargs = dict(
            input_features=feats.input_features.to(self.device, self.dtype),
            attention_mask=feats.attention_mask.to(self.device),
            num_beams=self.num_beams, task="transcribe", return_timestamps=False,
            force_unique_generate_call=True,
        )
        if self.language:
            kwargs["language"] = self.language
        if max_new_tokens:
            kwargs["max_new_tokens"] = max_new_tokens
        if prompt_ids is not None:
            kwargs["prompt_ids"] = prompt_ids
        if tries is not None:
            if not isinstance(tries, TokenTrie) and len(tries) != len(audios):
                raise ValueError("need one trie per clip")
            proc = TrieBiasLogitsProcessor(
                tries, self.continuation if boundary_check else None, self.num_beams, max_uses)
            kwargs["logits_processor"] = LogitsProcessorList([proc])
        out = self.model.generate(**kwargs)
        seqs = out if isinstance(out, torch.Tensor) else out["sequences"]
        if prompt_ids is not None:
            # The returned ids start with the prompt; keep only what follows the last
            # <|startoftranscript|>.
            sot = self.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
            cut = []
            for row in seqs.tolist():
                at = max((i for i, t in enumerate(row) if t == sot), default=-1)
                cut.append(row[at + 1:])
            seqs = cut
        return [t.strip() for t in self.tokenizer.batch_decode(seqs, skip_special_tokens=True)]
