"""LibriSpeech rare-word biasing benchmark (lists from Le et al. 2021, fbai-speech).

Stage 1 scores every list entry against Parakeet-CTC posteriors and caches a ranked
shortlist per utterance. Stage 2 decodes with Whisper under each configuration:

  base         no biasing
  prompt_full  whole list in the prompt slot (cut at 223 tokens)
  trie_full    whole list as a trie
  ctc_prompt   CTC-verified top-k in the prompt
  ctc_trie     CTC-verified top-k as a trie          <- the method under test
  oracle_trie  only the true rare words as a trie    (upper bound)

The CTC model's own greedy transcript is scored too (ctc_greedy), to show how much of
the gain could simply come from the verifier being a better recogniser of these words.
With --shared-list N every clip gets the same N-entry list (all rare words of the
evaluated clips plus random distractors) instead of its own list.

Usage:
  python eval/run_librispeech.py --librispeech data/LibriSpeech --ref-dir data/fbai_ref \
      --split test-clean --distractors 1000 --configs base,trie_full,ctc_trie
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from biasing.pipeline import BiasedWhisper  # noqa: E402
from biasing.scoring import BiasScore  # noqa: E402
from biasing.verifier import CTCKeywordVerifier  # noqa: E402


def parse_list(cell: str) -> list[str]:
    cell = cell.strip()
    if not cell:
        return []
    try:
        return [str(x) for x in json.loads(cell)]
    except json.JSONDecodeError:
        return [str(x) for x in ast.literal_eval(cell)]


def load_refs(path: str) -> list[dict]:
    """fbai-speech ref TSV: utt_id, reference, rare words in the reference, bias list."""
    utts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            utts.append({"id": parts[0], "ref": parts[1], "rare": parse_list(parts[2]),
                         "list": parse_list(parts[3])})
    return utts


def audio_path(root: str, split: str, utt_id: str) -> str:
    spk, chap, _ = utt_id.split("-")
    return os.path.join(root, split, spk, chap, utt_id + ".flac")


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--split", default="test-clean")
    ap.add_argument("--distractors", type=int, default=1000)
    ap.add_argument("--whisper", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--ctc", default="nvidia/parakeet-ctc-0.6b")
    ap.add_argument("--configs", default="base,prompt_full,trie_full,ctc_prompt,ctc_trie,oracle_trie")
    ap.add_argument("--limit", type=int, default=0, help="first N utterances after --offset")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--token-bonus", type=float, default=2.0)
    ap.add_argument("--first-token-scale", type=float, default=1.0)
    ap.add_argument("--completion-bonus", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=None,
                    help="drop shortlist entries below this per-token LLR")
    ap.add_argument("--no-boundary-check", action="store_true")
    ap.add_argument("--max-uses", type=int, default=2, help="0 = no cap on repeated bonuses")
    ap.add_argument("--shared-list", type=int, default=0,
                    help="give every clip one shared list of this many entries")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gpu-label", default="", help="provider + GPU, recorded with results")
    ap.add_argument("--out", default="results")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-decode configs whose hypotheses are already saved")
    ap.add_argument("--checkpoint-every", type=int, default=200,
                    help="save partial hypotheses every N utterances so a stopped run resumes")
    args = ap.parse_args()

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    configs = [c for c in args.configs.split(",") if c]
    all_utts = load_refs(os.path.join(args.ref_dir, f"{args.split}.biasing_{args.distractors}.tsv"))
    utts = all_utts[args.offset:]
    if args.limit:
        utts = utts[:args.limit]
    if args.shared_list:
        rare_all = {w for u in utts for w in u["rare"]}
        pool = sorted({w for u in all_utts for w in u["list"]} - rare_all)
        random.Random(0).shuffle(pool)
        shared = sorted(rare_all) + pool[:max(0, args.shared_list - len(rare_all))]
        shared.sort()
        for u in utts:
            u["list"] = shared
        print(f"shared list: {len(shared)} entries ({len(rare_all)} are rare words of these clips)")
    for u in utts:
        u["audio"], sr = sf.read(audio_path(args.librispeech, args.split, u["id"]), dtype="float32")
        assert sr == 16000
    utts = [u for u in utts if len(u["audio"]) <= 30 * 16000]
    order = sorted(range(len(utts)), key=lambda i: len(utts[i]["audio"]))
    print(f"{len(utts)} utterances, {sum(len(u['rare']) for u in utts)} rare-word tokens in refs")

    tag = f"{args.split}_N{args.distractors}_o{args.offset}_n{len(utts)}"
    if args.shared_list:
        tag += f"_shared{args.shared_list}"
    os.makedirs(args.out, exist_ok=True)

    # ---- Stage 1: CTC shortlists (cached; keeps the 50 best so top-k can be swept) ----
    short_path = os.path.join(args.out, f"shortlist_{tag}_{args.ctc.split('/')[-1]}.json")
    need_short = any(c.startswith("ctc_") for c in configs)
    greedy_path = os.path.join(args.out, f"ctcgreedy_{tag}_{args.ctc.split('/')[-1]}.json")
    shortlists: dict[str, list] = {}
    greedy: dict[str, str] = {}
    if need_short and os.path.exists(short_path):
        shortlists = json.load(open(short_path))
    if os.path.exists(greedy_path):
        greedy = json.load(open(greedy_path))
    if need_short and (len(shortlists) < len(utts) or len(greedy) < len(utts)):
        ver = CTCKeywordVerifier(args.ctc, args.device, torch.float32)
        t0 = time.time()
        for idx in batches(order, args.batch_size):
            logps = ver.log_posteriors([utts[i]["audio"] for i in idx])
            for i, lp in zip(idx, logps):
                shortlists[utts[i]["id"]] = ver.shortlist(lp, utts[i]["list"], top_k=50)
                ids = lp.argmax(-1).tolist()
                kept = [t for t, prev in zip(ids, [None] + ids[:-1]) if t != prev and t != ver.blank]
                greedy[utts[i]["id"]] = ver.tokenizer.decode(kept)
        print(f"CTC verification: {time.time() - t0:.1f}s")
        json.dump(shortlists, open(short_path, "w"))
        json.dump(greedy, open(greedy_path, "w"))
        del ver
        torch.cuda.empty_cache()

    def picked(u) -> list[str]:
        sl = shortlists[u["id"]][:args.top_k]
        return [p for p, s in sl if args.threshold is None or s >= args.threshold]

    if need_short:
        hit = tot = size = 0
        for u in utts:
            sel = set(picked(u))
            size += len(sel)
            for w in set(u["rare"]):
                tot += 1
                hit += w in sel
        print(f"shortlist: top-{args.top_k} thr={args.threshold} -> recall of true rare words "
              f"{100 * hit / max(tot, 1):.1f}% ({hit}/{tot}), mean size {size / len(utts):.1f}")

    # ---- Stage 2: Whisper decoding ----
    asr = BiasedWhisper(args.whisper, args.device, dtype, num_beams=args.beams, language="en")
    norm = asr.tokenizer.normalize
    bonus = dict(token_bonus=args.token_bonus, first_token_scale=args.first_token_scale,
                 completion_bonus=args.completion_bonus)

    def words_for(u, config) -> list[str]:
        if config in ("prompt_full", "trie_full"):
            return [w.lower() for w in u["list"]]
        if config in ("ctc_prompt", "ctc_trie"):
            return [w.lower() for w in picked(u)]
        if config == "oracle_trie":
            return [w.lower() for w in u["rare"]]
        return []

    def report(config, hyps, secs):
        score = BiasScore()
        for u in utts:
            score.add(norm(u["ref"]).split(), norm(hyps[u["id"]]).split(),
                      rare={norm(w) for w in u["rare"]}, bias_list=listed_norm(u))
        res = score.summary()
        res["seconds"] = round(secs, 1)
        print(f"{config:12s} WER {res['WER']:5.2f}  U-WER {res['U-WER']:5.2f}  "
              f"B-WER {res['B-WER']:5.2f}  rare recall {res['rare_recall']:5.1f}%  "
              f"listed insertions {res['listed_insertions']:4d}  ({secs:.0f}s)", flush=True)
        return res

    norm_lists: dict[int, set] = {}

    def listed_norm(u) -> set:
        key = id(u["list"])
        if key not in norm_lists:
            norm_lists[key] = {norm(w) for w in u["list"]}
        return norm_lists[key]

    shared_tries: dict[tuple, object] = {}

    def trie_for(u, config):
        if config == "trie_full" and args.shared_list:
            key = (config, id(u["list"]))
            if key not in shared_tries:
                shared_tries[key] = asr.make_trie(words_for(u, config), **bonus)
            return shared_tries[key]
        return asr.make_trie(words_for(u, config), **bonus)

    results = {}
    meta = {k: v for k, v in vars(args).items()}
    if greedy and all(u["id"] in greedy for u in utts):
        results["ctc_greedy"] = report("ctc_greedy", greedy, 0.0)
        with open(os.path.join(args.out, f"scores_{tag}.json"), "a") as f:
            f.write(json.dumps({"args": meta, "config": "ctc_greedy",
                                "results": results["ctc_greedy"]}) + "\n")
    ids_needed = {u["id"] for u in utts}

    def save(path, obj):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=0)
        os.replace(tmp, path)

    for config in configs:
        hyp_path = os.path.join(args.out, f"hyp_{tag}_{config}.json")
        part_path = hyp_path.replace(".json", ".partial.json")
        hyps: dict[str, str] = {}
        if not args.overwrite:
            for path in (hyp_path, part_path):
                if os.path.exists(path):
                    hyps.update(json.load(open(path)))
        if ids_needed <= hyps.keys():
            print(f"{config}: reusing saved hypotheses", flush=True)
            results[config] = report(config, hyps, 0.0)
            continue
        if hyps:
            print(f"{config}: resuming, {len(ids_needed & hyps.keys())}/{len(utts)} already done",
                  flush=True)
        todo = [i for i in order if utts[i]["id"] not in hyps]
        t0 = time.time()
        since_save = 0
        step = 1 if (config.endswith("_prompt") or config == "prompt_full") else args.batch_size
        for idx in batches(todo, step):
            if step == 1:                         # prompts differ per utterance: batch of 1
                u = utts[idx[0]]
                # Best-supported words go last, nearest the audio, where prompts work best.
                ids = asr.prompt_ids(list(reversed(words_for(u, config))))
                out = asr.transcribe([u["audio"]], prompt_ids=ids)
            else:
                tries = None
                if config != "base":
                    tries = [trie_for(utts[i], config) for i in idx]
                out = asr.transcribe([utts[i]["audio"] for i in idx], tries=tries,
                                     boundary_check=not args.no_boundary_check,
                                     max_uses=args.max_uses or None)
            for i, h in zip(idx, out):
                hyps[utts[i]["id"]] = h
            since_save += len(idx)
            if since_save >= args.checkpoint_every:
                save(part_path, hyps)
                since_save = 0
        secs = time.time() - t0

        results[config] = report(config, hyps, secs)
        save(hyp_path, hyps)
        if os.path.exists(part_path):
            os.remove(part_path)
        # Append after every config, so a stopped run keeps the scores it already has.
        with open(os.path.join(args.out, f"scores_{tag}.json"), "a") as f:
            f.write(json.dumps({"args": meta, "config": config, "results": results[config]}) + "\n")


if __name__ == "__main__":
    main()
