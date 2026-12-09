"""Parakeet (NeMo) on the LibriSpeech rare-word biasing benchmark.

Configs:
  greedy       greedy decoding, no biasing
  beam         beam search, no biasing
  pb_full      beam search + NeMo GPU phrase boosting (GPU-PB / TurboBias) with the clip's
               whole bias list                                   <- NeMo's solution
  pb_ctc10     beam search + GPU-PB with only the CTC verifier's top-k entries of that list
               (the shortlist used for Whisper)                  <- our method, ported
  pb_oracle    beam search + GPU-PB with only the true rare words (upper bound)
  pbg_full, pbg_ctc10, pbg_oracle
               the same three lists with greedy decoding instead of beam search

Every clip has its own list, so biased configs decode one clip at a time and swap the
boosting tree on the beam-search computer before each clip (CUDA graphs are disabled so
the swap is safe). Encoder outputs are computed once per batch and shared.

Writes hypotheses only; scoring happens in eval/score_hyps.py with the same text
normaliser and metric code as the Whisper runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from omegaconf import open_dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libri import audio_path, load_refs  # noqa: E402


def find_fusion_holder(obj, depth=0):
    """The beam-search computer object that holds `fusion_models`."""
    if obj is None or depth > 4:
        return None
    if hasattr(obj, "fusion_models") and hasattr(obj, "fusion_models_alpha"):
        return obj
    for name in ("decoding", "decoding_computer", "search_algorithm", "_decoding_computer"):
        found = find_fusion_holder(getattr(obj, name, None), depth + 1)
        if found is not None:
            return found
    return None


def variants(word: str, cased: bool) -> list[str]:
    if not cased:
        return [word.lower()]
    w = word.lower()
    return list(dict.fromkeys([w, w[:1].upper() + w[1:]]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v2")
    ap.add_argument("--librispeech", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--split", default="test-clean")
    ap.add_argument("--distractors", type=int, default=1000)
    ap.add_argument("--shortlist", default="", help="shortlist JSON from the Whisper run")
    ap.add_argument("--configs", default="greedy,beam,pb_full,pb_ctc10,pb_oracle")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.0, help="boosting_tree_alpha")
    ap.add_argument("--context-score", type=float, default=1.0)
    ap.add_argument("--depth-scaling", type=float, default=2.0)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import nemo.collections.asr as nemo_asr
    from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
        BoostingTreeModelConfig, GPUBoostingTreeModel)

    utts = load_refs(os.path.join(args.ref_dir, f"{args.split}.biasing_{args.distractors}.tsv"))
    utts = utts[args.offset:]
    if args.limit:
        utts = utts[:args.limit]
    for u in utts:
        u["audio"], sr = sf.read(audio_path(args.librispeech, args.split, u["id"]), dtype="float32")
        assert sr == 16000
    # Same clip set as the Whisper runs (Whisper is limited to 30 s).
    utts = [u for u in utts if len(u["audio"]) <= 30 * 16000]
    order = sorted(range(len(utts)), key=lambda i: len(utts[i]["audio"]))
    shortlists = json.load(open(args.shortlist)) if args.shortlist else {}
    print(f"{len(utts)} utterances", flush=True)

    model = nemo_asr.models.ASRModel.from_pretrained(args.model).cuda().eval()
    is_ctc = not hasattr(model, "joint")
    vocab = model.tokenizer.vocab
    cased = any(any(c.isupper() for c in t) for t in vocab[:2000] if isinstance(t, str))
    print(f"model {args.model}: {'CTC' if is_ctc else 'transducer'}, cased={cased}", flush=True)

    def tree_cfg():
        return {"key_phrases_list": ["placeholder"], "context_score": args.context_score,
                "depth_scaling": args.depth_scaling}

    def set_strategy(config: str) -> None:
        cfg = model.cfg.decoding
        with open_dict(cfg):
            if config == "greedy" or config.startswith("pbg_"):
                cfg.strategy = "greedy_batch"
                # CUDA graphs capture the boosting tree's buffers, so a per-clip swap would
                # be ignored (or crash): keep them off for every biased decoder.
                cfg.greedy.allow_cuda_graphs = False
                if not is_ctc:
                    cfg.greedy.loop_labels = True
                    cfg.greedy.use_cuda_graph_decoder = False
                if config.startswith("pbg_"):
                    cfg.greedy.boosting_tree = tree_cfg()
                    cfg.greedy.boosting_tree_alpha = args.alpha
                else:
                    cfg.greedy.boosting_tree = {"key_phrases_list": None}
                    cfg.greedy.boosting_tree_alpha = 0.0
            else:
                cfg.strategy = "beam_batch" if is_ctc else "malsd_batch"
                cfg.beam.beam_size = args.beam
                cfg.beam.return_best_hypothesis = True
                cfg.beam.allow_cuda_graphs = False
                if config.startswith("pb_"):
                    cfg.beam.boosting_tree = tree_cfg()
                    cfg.beam.boosting_tree_alpha = args.alpha
                else:
                    cfg.beam.boosting_tree = {"key_phrases_list": None}
                    cfg.beam.boosting_tree_alpha = 0.0
        model.change_decoding_strategy(cfg, verbose=False)

    def tree_for(words: list[str]):
        phrases = [v for w in words for v in variants(w, cased)] or ["placeholder"]
        cfg = BoostingTreeModelConfig(key_phrases_list=phrases, context_score=args.context_score,
                                      depth_scaling=args.depth_scaling)
        return GPUBoostingTreeModel.from_config(cfg, tokenizer=model.tokenizer)

    def words_for(u, config) -> list[str]:
        kind = config.split("_", 1)[-1]
        if kind == "full":
            return u["list"]
        if kind == "ctc10":
            return [w for w, _ in shortlists[u["id"]][:args.top_k]]
        if kind == "oracle":
            return u["rare"]
        return []

    @torch.no_grad()
    def encode(idx):
        auds = [utts[i]["audio"] for i in idx]
        n = max(len(a) for a in auds)
        sig = torch.zeros(len(auds), n)
        for j, a in enumerate(auds):
            sig[j, :len(a)] = torch.from_numpy(a)
        lens = torch.tensor([len(a) for a in auds])
        out = model.forward(input_signal=sig.cuda(), input_signal_length=lens.cuda())
        return out[0], out[1]          # CTC: log_probs, lengths; transducer: encoded, lengths

    @torch.no_grad()
    def decode(enc, lens) -> list[str]:
        if is_ctc:
            res = model.decoding.ctc_decoder_predictions_tensor(enc, decoder_lengths=lens,
                                                                return_hypotheses=False)
        else:
            res = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc,
                                                                 encoded_lengths=lens,
                                                                 return_hypotheses=False)
        if isinstance(res, tuple):
            res = res[0]
        return [h.text if hasattr(h, "text") else str(h) for h in res]

    os.makedirs(args.out, exist_ok=True)
    meta = {"model": args.model, "split": args.split, "beam": args.beam, "alpha": args.alpha,
            "context_score": args.context_score, "depth_scaling": args.depth_scaling,
            "top_k": args.top_k, "gpu": torch.cuda.get_device_name(0)}
    for config in [c for c in args.configs.split(",") if c]:
        hyp_path = os.path.join(args.out, f"hyp_{config}.json")
        if os.path.exists(hyp_path):
            print(f"{config}: already done", flush=True)
            continue
        set_strategy(config)
        biased = config.startswith(("pb_", "pbg_"))
        holder = find_fusion_holder(model.decoding) if biased else None
        if biased and holder is None:
            raise RuntimeError("could not find the beam-search computer holding fusion_models")
        hyps: dict[str, str] = {}
        t0 = time.time()
        tree_secs = 0.0
        for b in range(0, len(order), args.batch_size):
            idx = order[b:b + args.batch_size]
            enc, lens = encode(idx)
            if holder is None:
                for i, h in zip(idx, decode(enc, lens)):
                    hyps[utts[i]["id"]] = h
                continue
            for j, i in enumerate(idx):
                t1 = time.time()
                holder.fusion_models[-1] = tree_for(words_for(utts[i], config))
                if getattr(holder, "cuda_graphs_mode", None) is not None:
                    raise RuntimeError("CUDA graphs are on; the tree swap would be ignored")
                tree_secs += time.time() - t1
                L = int(lens[j])
                hyps[utts[i]["id"]] = decode(enc[j:j + 1, :L] if is_ctc else enc[j:j + 1, :, :L],
                                             lens[j:j + 1])[0]
        secs = time.time() - t0
        print(f"{config}: {secs:.0f}s (tree building {tree_secs:.0f}s)", flush=True)
        json.dump(hyps, open(hyp_path, "w"), indent=0)
        json.dump({**meta, "config": config, "seconds": round(secs, 1),
                   "tree_seconds": round(tree_secs, 1)},
                  open(os.path.join(args.out, f"meta_{config}.json"), "w"))


if __name__ == "__main__":
    main()
