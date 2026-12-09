"""Offline integration check on cached German FLEURS clips with Whisper-tiny (CPU).

Checks that beam search with the trie processor runs, that batched and one-by-one
decoding agree, and shows what biasing toward each clip's capitalised reference words
changes. Not an accuracy benchmark.
"""
import glob, io, os, re, sys, time

import pyarrow.parquet as pq
import soundfile as sf
import torch

from biasing.pipeline import BiasedWhisper

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
bonus = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
path = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--google--fleurs/snapshots/*/parquet-data/de_de/test-*.parquet"))[0]
rows = pq.ParquetFile(path).read_row_group(0).slice(0, n).to_pylist()
audios, refs = [], []
for r in rows:
    wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert sr == 16000, sr
    audios.append(wav if wav.ndim == 1 else wav.mean(1))
    refs.append(r.get("raw_transcription") or r.get("transcription"))

w = BiasedWhisper("openai/whisper-tiny", device="cpu", dtype=torch.float32, language="de", num_beams=5)
t = time.time(); base = w.transcribe(audios); t_base = time.time() - t
single = [w.transcribe([a])[0] for a in audios]
print("no bias: batched == one-by-one:", base == single)

# Bias list per clip: words of 6+ letters from the reference (German nouns are capitalised),
# plus the lists of two other clips as distractors.
def words(ref):
    return sorted({x for x in re.findall(r"[A-Za-zÄÖÜäöüß]{6,}", ref) if x[0].isupper()})
lists = [words(r) for r in refs]
tries = [w.make_trie(lists[i] + lists[(i + 1) % n] + lists[(i + 2) % n], token_bonus=bonus)
         for i in range(n)]
t = time.time(); biased = w.transcribe(audios, tries=tries); t_bias = time.time() - t
biased_single = [w.transcribe([a], tries=[tr])[0] for a, tr in zip(audios, tries)]
print("trie: batched == one-by-one:", biased == biased_single)
print(f"time for {n} clips: no bias {t_base:.1f}s, trie {t_bias:.1f}s")

def hits(hyp, lst):
    return sum(1 for x in lst if re.search(r"\b" + re.escape(x) + r"\b", hyp))
tot = sum(len(l) for l in lists)
print("listed words found: no bias %d/%d, trie %d/%d" % (
    sum(hits(h, l) for h, l in zip(base, lists)), tot,
    sum(hits(h, l) for h, l in zip(biased, lists)), tot))
for i in range(n):
    if base[i] != biased[i]:
        print(f"\n[{i}] REF : {refs[i]}\n    BASE: {base[i]}\n    TRIE: {biased[i]}")
