"""Sanity check of the CTC verifier on a few LibriSpeech clips: greedy output, blank id,
and whether each clip's true rare words rank at the top of a 1000-entry list."""
import sys, time
import soundfile as sf
import torch
sys.path.insert(0, "eval")
from run_librispeech import audio_path, load_refs
from biasing.verifier import CTCKeywordVerifier

ver = CTCKeywordVerifier("nvidia/parakeet-ctc-0.6b", "cuda")
cfg = ver.model.config
print("vocab", cfg.vocab_size, "pad", getattr(cfg, "pad_token_id", None), "blank used", ver.blank,
      type(ver.tokenizer).__name__)
ids = ver.tokenize("kowloon harbour")
print("tok('kowloon harbour'):", ids, ver.tokenizer.convert_ids_to_tokens(ids))
utts = [u for u in load_refs("data/fbai_ref/test-clean.biasing_1000.tsv") if u["rare"]][:6]
auds = [sf.read(audio_path("data/LibriSpeech", "test-clean", u["id"]), dtype="float32")[0] for u in utts]
t = time.time(); lps = ver.log_posteriors(auds); print("posterior time", round(time.time() - t, 2))
for u, a, lp in zip(utts, auds, lps):
    ids = lp.argmax(-1).tolist()
    col = [i for i, p in zip(ids, [None] + ids[:-1]) if i != p and i != ver.blank]
    print("\nframes", lp.shape[0], "dur", round(len(a) / 16000, 1),
          "blank frac", round(sum(i == ver.blank for i in ids) / len(ids), 2))
    print("REF   :", u["ref"]); print("GREEDY:", ver.tokenizer.decode(col))
    t = time.time(); sl = ver.shortlist(lp, u["list"], top_k=8); dt = time.time() - t
    print("rare:", u["rare"], "| list size", len(u["list"]), "| score time", round(dt, 3))
    print("top8:", [(p, round(s, 2)) for p, s in sl])
