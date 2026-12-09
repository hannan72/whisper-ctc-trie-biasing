# whisper-ctc-trie-biasing

Training-free word-list biasing for Whisper. A cheap CTC model checks which list
entries are acoustically present in the clip; the best-supported few are then pushed
into Whisper's beam search through a token trie (not through the prompt).

```
audio ──► Parakeet-CTC posteriors ──► score every list entry ──► top-k shortlist
  │                                                                  │
  └──────────► Whisper beam search  ◄── trie bonus with revocation ◄─┘
```

Full write-up with method and results: [`docs/solution_en.md`](docs/solution_en.md)
([PDF](docs/solution_en.pdf)). It also compares the method with NVIDIA NeMo's built-in
phrase boosting for Parakeet.

![Errors on listed rare words by setup](docs/figures/bwer_chart.png)

## Pieces

| File | What it does |
|---|---|
| `biasing/trie.py` | Token trie and `TrieBiasLogitsProcessor`: per-token bonus, bonus taken back when a partial match breaks or when a finished name turns out to be the start of a longer word. One trie per utterance in a batch. |
| `biasing/verifier.py` | `keyword_llr`: batched CTC Viterbi spotting with free start/end, scored as a per-token log-likelihood ratio against the CTC model's own best path. `CTCKeywordVerifier` wraps a Hugging Face CTC model. |
| `biasing/pipeline.py` | `BiasedWhisper`: decode with no biasing, a prompt, or tries. Clips up to 30 s. |
| `biasing/scoring.py` | WER / U-WER / B-WER and listed-word insertion count. |
| `eval/run_librispeech.py` | LibriSpeech rare-word benchmark: baseline, prompt, full-list trie, CTC+prompt, CTC+trie, oracle trie. |
| `eval/run_parakeet.py`, `modal_nemo.py` | Parakeet + NeMo phrase boosting (GPU-PB) on the same benchmark: greedy / beam, whole list / CTC shortlist / true words. |
| `eval/score_hyps.py` | Scores saved transcripts with the same normaliser and metrics. |
| `scripts/smoke_fleurs_de.py` | Offline integration check with Whisper-tiny on cached German FLEURS clips. |

## Results

LibriSpeech rare-word biasing benchmark (Le et al. 2021 lists from fbai-speech), one
1,000-entry list per clip (the clip's true rare words plus distractors). Whisper
large-v3-turbo, beam 5, fp16; Parakeet-CTC 0.6b, fp32; trie bonus 2.0 per token, each
phrase paid at most twice per clip, CTC shortlist top 10. GPU: Modal A100. Clips over
30 s are skipped (9 of 2,620 in test-clean, 7 of 2,939 in test-other). Full tables:
[`results/a100_table.md`](results/a100_table.md).

| Setup | test-clean WER | U-WER | B-WER | test-other WER | U-WER | B-WER |
|---|---|---|---|---|---|---|
| Parakeet-CTC alone (greedy) | 2.22 | 1.38 | 9.37 | 4.06 | 2.44 | 19.09 |
| Whisper, no biasing | 1.85 | 1.15 | 7.88 | 3.83 | 2.47 | 16.47 |
| Whisper, whole list as prompt | 2.15 | 1.37 | 8.82 | 4.79 | 3.52 | 16.57 |
| Whisper, CTC top-10 as prompt | 2.41 | 1.90 | 6.79 | 4.56 | 3.81 | 11.51 |
| Whisper, whole list as trie | 1.34 | 1.12 | 3.18 | 2.61 | 2.21 | 6.34 |
| **Whisper, CTC top-10 as trie** | **1.24** | **1.03** | **3.02** | **2.61** | **2.20** | **6.44** |
| Whisper, true words only as trie (upper bound) | 1.25 | 1.05 | 2.98 | 2.53 | 2.16 | 6.00 |

U-WER: error on words not in the list. B-WER: error on the listed rare words.

- The trie decoder cuts listed-word error by about 60% on both sets without hurting
  other words; the prompt makes overall WER worse and inserts listed words that were
  never spoken (268-400 insertions with the CTC shortlist as a prompt, 6-9 as a trie).
- With 1,000-entry lists the CTC shortlist adds little over the plain trie: it reaches
  the upper bound on test-clean and ties the plain trie on test-other.
- On a 300-clip test-other subset (own laptop RTX 2070 Max-Q), with one shared list
  for all clips: at 20,000 entries the two were equal; at 100,000 the plain trie
  started hurting other words (U-WER 3.57 vs 2.65 unbiased) and the shortlist (top 50)
  gave WER 3.89 vs 4.35. Scoring 100,000 entries took about 6 s per clip, so the
  verifier needs pruning before it is usable at that size.
- Settings were chosen on the first 300 test-other clips, which are inside the full set.

### Parakeet with NVIDIA NeMo phrase boosting (GPU-PB / TurboBias)

Same clips, lists and scoring; NeMo 3.0.0, beam 8, boost weight 1.0 (NeMo default, best of
0.5/1/2/4 on the 300-clip tuning subset), each entry lower-case and capitalised. "CTC
top-10" = the verifier shortlist above, given to NeMo's booster instead of the whole list.
GPU: Modal A100. Runner: `eval/run_parakeet.py`, `modal_nemo.py`; scores:
`results/parakeet/scores.json`.

| Setup | test-clean WER | U-WER | B-WER | test-other WER | U-WER | B-WER |
|---|---|---|---|---|---|---|
| Parakeet-TDT 0.6b-v2, beam, no boosting | 1.65 | 1.04 | 6.86 | 3.09 | 1.85 | 14.62 |
| Parakeet-TDT + NeMo boosting, whole list | 1.09 | 0.97 | 2.09 | 2.08 | 1.75 | 5.16 |
| Parakeet-TDT + NeMo boosting, CTC top-10 | 1.09 | 0.97 | 2.16 | 2.04 | 1.72 | 5.00 |
| Parakeet-TDT + NeMo boosting, true words only | 0.97 | 0.86 | 1.91 | 1.89 | 1.60 | 4.55 |
| Parakeet-CTC 0.6b, no boosting | 1.85 | 1.07 | 8.53 | 3.78 | 2.21 | 18.30 |
| Parakeet-CTC + NeMo boosting, whole list | 1.11 | 1.00 | 2.04 | 2.49 | 2.02 | 6.85 |
| Parakeet-CTC + NeMo boosting, CTC top-10 | 1.14 | 1.01 | 2.27 | 2.48 | 2.02 | 6.75 |

- NeMo's booster cuts listed-word error by 65-75% and beats Whisper + our trie on this
  benchmark; it needs beam search (greedy + boosting gives about half the gain).
- The CTC shortlist ports to Parakeet without loss but does not beat the whole list at
  1,000 entries, the same as for Whisper.
- Boost weight 2 tripled overall WER on Parakeet-TDT in tuning; 4 was unusable.
- Riva / Speech NIM word boosting was not tested (needs an NGC key and an NVIDIA AI
  Enterprise licence).

## Tests

- Unit tests (`pytest`): trie rewards and revocation, the per-phrase cap, the processor
  against a token-by-token reference, the CTC scorer against brute-force enumeration,
  scoring.
- Batched and one-by-one decoding give identical text. Laptop (RTX 2070, fp16) and
  A100 give identical unbiased transcripts for 2,597 of 2,611 test-clean clips.

## Run the benchmark

```bash
modal run modal_run.py::prepare              # LibriSpeech, lists and models into a Modal volume
modal run --detach modal_run.py::full        # 12 A100 containers, about 15 minutes
modal volume get asr-biasing results/a100 results/
python eval/collect.py results/a100 > results/a100_table.md
```

Parakeet with NeMo boosting (NeMo 3.0.0, reuses the volume and CTC shortlists above):

```bash
modal run modal_nemo.py::sweep               # boost weight 0.5/1/2/4 on 300 test-other clips
modal deploy modal_nemo.py                   # then spawn `orchestrate` (see modal_nemo.py)
modal volume get asr-biasing results/parakeet results/
python eval/score_hyps.py results/parakeet
```

Data: LibriSpeech test-clean / test-other from openslr.org, and the rare-word lists
(`test-*.biasing_1000.tsv`) from
[facebookresearch/fbai-speech](https://github.com/facebookresearch/fbai-speech/tree/main/is21_deep_bias).
`modal run modal_run.py::prepare` downloads both.

Locally: `python eval/run_librispeech.py --librispeech data/LibriSpeech --ref-dir data/fbai_ref --split test-other`
(stopped runs resume from their last checkpoint).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers numpy soundfile pyarrow pytest
.venv/bin/python -m pytest -q
```

## Use

```python
from biasing.pipeline import BiasedWhisper
from biasing.verifier import CTCKeywordVerifier

asr = BiasedWhisper("openai/whisper-large-v3-turbo")
ver = CTCKeywordVerifier("nvidia/parakeet-ctc-0.6b")

names = ["Kowloon", "Picard", "Zipformer", ...]          # any size
logp = ver.log_posteriors([audio])[0]                     # audio: 16 kHz float32, <= 30 s
shortlist = [p for p, score in ver.shortlist(logp, names, top_k=10)]
text = asr.transcribe([audio], tries=[asr.make_trie(shortlist, token_bonus=2.0)])[0]
```

## Known limits

- Clips longer than 30 s need chunking first; timestamps are off during biased decoding.
- The trie only rewards spellings Whisper's tokens can reach; names whose spelling does
  not match their sound are not helped by this method.
- Lower-case and Capitalised variants of each entry are both rewarded, so casing of a
  boosted word can change (visible in German, where nouns are capitalised).
- `token_bonus`, `top_k` and the shortlist threshold are untuned defaults.
