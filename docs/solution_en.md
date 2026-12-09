# Teaching Whisper a word list at inference time, with no training

**Training-free name and rare-word biasing for Whisper: a CTC verifier and trie shallow fusion**

December 2026

## 1. The problem

Speech recognition models such as Whisper and Parakeet are good on everyday words but weak on rare words: people's names, place names, product names and technical terms. They replace them with common words that sound similar ("Kowloon" becomes "Kovloom", "Brahman" becomes "Brahmin", "jackal" becomes "jacko"). In many real applications we know in advance which rare words are likely, for example a contact list, a product catalogue or a list of participants in a meeting.

**Goal:** give the model a list of probable names and terms at inference time, so that it transcribes them correctly. The model must not be retrained or fine-tuned for each new list.

## 2. What already exists

A literature and tooling review (report: `reports/ASR contextual biasing without retraining.md`) found:

- **Parakeet (NVIDIA NeMo):** already has a tested, training-free solution (GPU phrase boosting / "TurboBias", Riva word boosting).
- **Whisper:** the only shipped option is the text prompt (`initial_prompt`, `hotwords`). It holds about 70 rare words, gives little or no gain with long lists, and often makes overall accuracy worse by writing listed words that were never spoken.
- Stronger methods for Whisper exist only in papers, without released code.

The plan was therefore to build and measure a training-free method for Whisper.

## 3. The solution

The method has two parts. Neither changes any model weights.

```
                 word list (any size)
                        |
audio --> Parakeet-CTC --> score each entry against the audio --> top-10 shortlist
  |                                                                      |
  |                                                                      v
  +-------------------> Whisper beam search  <-- trie bonus on the shortlist's tokens
                               |
                               v
                          transcript
```

### Part A: acoustic verifier (which list entries were probably spoken?)

A small, fast recogniser (NVIDIA Parakeet-CTC 0.6B) produces, for every 80 ms frame, a probability for each sub-word token. For every entry in the list we search the whole clip for the best place where that entry's token sequence could have been spoken (CTC Viterbi alignment with a free start and end). We compare that score with what the CTC model itself preferred on the same frames. The result is a score per entry: 0 means "as well supported as the model's own best guess", strongly negative means "not in the audio". We keep the 10 best entries.

This turns a list of any size into a short list of candidates that are actually supported by the sound.

### Part B: trie shallow fusion inside Whisper (make the decoder prefer those spellings)

The shortlisted words are tokenised with Whisper's own tokenizer and stored in a prefix tree (trie) of tokens. During beam search, at every step:

- **Bonus:** a token that continues a listed word gets a bonus added to its log-probability (2.0 per token).
- **Revocation:** if the word is abandoned half-way, the bonus already given is taken back. A beam cannot profit from starting a name and not finishing it.
- **Word-boundary check:** a finished word keeps its bonus only if the next token starts a new word. So "Ann" is not rewarded inside "Annette".
- **Repetition cap:** each word can earn its bonus at most twice per clip. Without this cap, the decoder learned to repeat a boosted name ("fauvent fauvent fauvent…") to collect the bonus again and again.
- **Spelling variants:** lower-case and Capitalised forms of each entry are both rewarded.

The bonus changes only the decoder's scores. If the audio clearly says something else, Whisper still chooses what it hears.

### Why not just use Whisper's prompt?

The prompt slot was trained on "the previous sentence", not on word lists. It is limited to 223 tokens. Words placed in it are often copied into the output even when they were not spoken. Score-level biasing (Part B) avoids all three problems.

## 4. Experiment

- **Data:** LibriSpeech test-clean (2,611 clips) and test-other (2,932 clips), with the standard rare-word biasing lists of Le et al. (2021). Each clip gets a list of 1,000 entries: its own true rare words plus random distractors. Clips longer than 30 seconds were skipped (9 and 7 clips).
- **Models:** Whisper large-v3-turbo (beam search with 5 beams), Parakeet-CTC 0.6B. Both are used as published, with no training.
- **Hardware:** full runs on **Modal A100** GPUs (12 containers, about 15 minutes). Pilot and scale tests on **own laptop RTX 2070 Max-Q**.
- **Metrics:**
    - **WER:** overall word error rate.
    - **B-WER:** error rate on the listed rare words (the words we want to fix).
    - **U-WER:** error rate on all other words (must not get worse).
    - **Listed words inserted:** listed words written although not spoken.

## 5. Results

### Full test sets (Modal A100), 1,000-entry list per clip

| Setup | test-clean WER | B-WER | U-WER | test-other WER | B-WER | U-WER |
|---|---|---|---|---|---|---|
| Parakeet-CTC alone | 2.22 | 9.37 | 1.38 | 4.06 | 19.09 | 2.44 |
| Whisper, no biasing | 1.85 | 7.88 | 1.15 | 3.83 | 16.47 | 2.47 |
| Whisper, whole list as prompt | 2.15 | 8.82 | 1.37 | 4.79 | 16.57 | 3.52 |
| Whisper, CTC top-10 as prompt | 2.41 | 6.79 | 1.90 | 4.56 | 11.51 | 3.81 |
| Whisper, whole list as trie | 1.34 | 3.18 | 1.12 | 2.61 | 6.34 | 2.21 |
| **Whisper, CTC top-10 as trie (proposed)** | **1.24** | **3.02** | **1.03** | **2.61** | **6.44** | **2.20** |
| Whisper, true words only as trie (upper bound) | 1.25 | 2.98 | 1.05 | 2.53 | 6.00 | 2.16 |

Listed words inserted although not spoken, out of about 52,000 reference words per set:

| | test-clean | test-other |
|---|---|---|
| No biasing | 1 | 6 |
| CTC top-10 as prompt | 268 | 400 |
| CTC top-10 as trie (proposed) | 6 | 7 |

### Large lists (own laptop RTX 2070 Max-Q, 300 held-out test-other clips, one shared list for all clips)

| List size | Setup | WER | B-WER | U-WER |
|---|---|---|---|---|
| none | Whisper, no biasing | 4.33 | 19.37 | 2.65 |
| 20,000 | Whole list as trie | 3.14 | 8.38 | 2.55 |
| 20,000 | CTC top-10 as trie | 3.17 | 8.38 | 2.59 |
| 100,000 | Whole list as trie | 4.35 | 11.34 | 3.57 |
| 100,000 | CTC top-50 as trie | 3.89 | 10.82 | 3.12 |

## 6. What the results show

1. **The method works.** Errors on the listed rare words fall by about 60% on both sets: from 7.88% to 3.02% on test-clean and from 16.47% to 6.44% on test-other. Overall WER falls by about a third (1.85 → 1.24 and 3.83 → 2.61). Other words do not get worse; their error falls slightly.
2. **It almost reaches the upper bound.** It gets within 0.04 (test-clean) and 0.44 (test-other) points of an oracle that is given only the true words.
3. **The prompt is not a good channel.** The whole list in the prompt made overall WER worse than no biasing. The CTC shortlist as a prompt fixed some rare words but inserted 268–400 listed words that were never spoken. The same shortlist through the trie inserted only 6–7.
4. **The gain is not copied from Parakeet.** Parakeet alone is worse than plain Whisper on these words (B-WER 9.37 vs 7.88, 19.09 vs 16.47). The combination is better than either model.
5. **The verifier matters only for very large lists.** With 1,000 or 20,000 entries, the trie alone performs as well as trie plus verifier. At 100,000 entries the trie alone starts to damage other words (U-WER 3.57 vs 2.65), and the verifier limits that damage (overall WER 3.89 vs 4.35).

**Overall:** the trie decoder is the main contribution and is ready to use for lists up to tens of thousands of entries. The CTC verifier is a useful safety filter for very large lists, but it is not yet fast enough for them.

## 7. Parakeet: NVIDIA's built-in boosting compared with our shortlist

NVIDIA NeMo already ships a training-free phrase booster for Parakeet: GPU phrase boosting (GPU-PB, also called TurboBias). It builds a token prefix tree from the list and adds its scores inside beam search. We ran it on the same benchmark: the same clips, the same 1,000-entry lists and the same scoring code.

**Setup:**

- **Models:** two Parakeet models, TDT 0.6b-v2 and CTC 0.6b, with NeMo 3.0.0.
- **Decoding:** beam size 8 (`malsd_batch` for TDT, `beam_batch` for CTC).
- **Boost weight:** 1.0. This is NeMo's default, and it was also the best of 0.5, 1, 2 and 4 on the 300-clip tuning subset.
- **Spelling variants:** each entry in lower case and capitalised.

"CTC top-10" means our verifier's shortlist, the same one used for Whisper, given to NeMo's booster instead of the whole list. GPU: Modal A100.

| Setup | test-clean WER | B-WER | U-WER | test-other WER | B-WER | U-WER |
|---|---|---|---|---|---|---|
| Whisper + our method (from section 5) | 1.24 | 3.02 | 1.03 | 2.61 | 6.44 | 2.20 |
| Parakeet-TDT, beam, no boosting | 1.65 | 6.86 | 1.04 | 3.09 | 14.62 | 1.85 |
| Parakeet-TDT + NeMo boosting, whole list | 1.09 | 2.09 | 0.97 | 2.08 | 5.16 | 1.75 |
| **Parakeet-TDT + NeMo boosting, CTC top-10** | **1.09** | **2.16** | **0.97** | **2.04** | **5.00** | **1.72** |
| Parakeet-TDT + NeMo boosting, true words only (upper bound) | 0.97 | 1.91 | 0.86 | 1.89 | 4.55 | 1.60 |
| Parakeet-CTC, no boosting | 1.85 | 8.53 | 1.07 | 3.78 | 18.30 | 2.21 |
| Parakeet-CTC + NeMo boosting, whole list | 1.11 | 2.04 | 1.00 | 2.49 | 6.85 | 2.02 |
| Parakeet-CTC + NeMo boosting, CTC top-10 | 1.14 | 2.27 | 1.01 | 2.48 | 6.75 | 2.02 |
| Parakeet-CTC + NeMo boosting, true words only (upper bound) | 1.02 | 1.89 | 0.92 | 2.40 | 6.42 | 1.97 |

What this shows:

1. **NeMo's booster works very well.** On Parakeet-TDT it cuts listed-word error by 65–70% (6.86 → 2.09 and 14.62 → 5.16). It cuts overall WER by about a third, and other words do not get worse. It needs beam search. With greedy decoding, the same booster gives B-WER 3.75 and 8.76, about half the gain.
2. **Boosted Parakeet beats boosted Whisper on this benchmark.** Compare 2.09 with 3.02 and 5.16 with 6.44 B-WER, and overall WER 1.09 with 1.24 and 2.08 with 2.61. Part of the lead comes from Parakeet starting better on these words without any biasing.
3. **Our shortlist ports to Parakeet without loss, but it does not beat the whole list at 1,000 entries.** The differences are at most 0.23 points either way. This matches the Whisper result: at this list size the booster alone is enough, and the verifier is meant for much larger lists. With only 10 entries, building the boosting tree for each clip is about 10 to 25 times cheaper. Without counting the verifier itself, that was 15 s instead of 160–365 s for a whole test set.
4. **The boost weight must be tuned.** On the tuning subset, weight 2 cut listed-word error further but tripled overall WER on Parakeet-TDT (1.86 → 6.82), because the decoder turned ordinary words into list words. At weight 4 the output was unusable.
5. **Riva / Speech NIM word boosting was not tested.** It needs an NGC API key and an NVIDIA AI Enterprise licence for self-hosting. NVIDIA's documentation describes TDT word boosting with one score from 0.5 to 2.0, no out-of-vocabulary words, and every case variant listed. This matches GPU-PB, so the results above are probably representative of it. NVIDIA does not document the algorithm, though.
6. **Side observation:** Parakeet-CTC greedy through NeMo scores better (WER 1.85 / 3.78) than through the Hugging Face transformers port that our verifier uses (2.22 / 4.06). The verifier may get somewhat better with NeMo's audio front end. We did not investigate this.

**Recommendation:**

- For English, if the model can be chosen, Parakeet-TDT with NeMo boosting and beam search is the strongest and simplest option.
- If Whisper is needed (other languages, translation, an existing pipeline), our trie decoder brings it close.
- The CTC verifier is only worth adding for very large lists, with either model.

## 8. Limitations and next steps

- **Verifier speed:** scoring 100,000 entries takes about 6 seconds per clip. It needs pruning, for example matching on a prefix tree instead of scoring each entry separately.
- **Long audio:** clips longer than 30 seconds need to be cut into chunks first.
- **Spelling that does not match sound:** names whose spelling does not predict their pronunciation are not helped, because the trie only rewards spellings Whisper can already reach.
- **Language:** tested on English read speech only. Conversational speech, other languages and real entity lists (meetings, call centres) are the next tests.
- **Tuning data:** the bonus strength was chosen on the first 300 test-other clips, which are inside the full test set.
- **Casing:** in German, a quick test showed that the casing of a boosted word can change.

## 9. Code

Project folder: `whisper-ctc-trie-biasing/`

| File | Content |
|---|---|
| `biasing/trie.py` | Token trie and the beam-search logits processor (bonus, revocation, word-boundary check, repetition cap) |
| `biasing/verifier.py` | CTC keyword scoring and the Parakeet wrapper |
| `biasing/pipeline.py` | `BiasedWhisper`: decode with no biasing, a prompt, or tries |
| `eval/run_librispeech.py` | Benchmark runner (resumes after interruptions) |
| `modal_run.py` | Runs the benchmark on Modal A100s |
| `eval/run_parakeet.py`, `modal_nemo.py` | Parakeet + NeMo boosting benchmark (section 7) |
| `eval/score_hyps.py` | Scores saved transcripts with the same metric code |
| `tests/` | 22 unit tests |

Minimal use:

```python
from biasing.pipeline import BiasedWhisper
from biasing.verifier import CTCKeywordVerifier

asr = BiasedWhisper("openai/whisper-large-v3-turbo")
ver = CTCKeywordVerifier("nvidia/parakeet-ctc-0.6b")

names = ["Kowloon", "Fauvent", "Brahman"]            # any size
logp = ver.log_posteriors([audio])[0]                 # 16 kHz mono, up to 30 s
shortlist = [w for w, score in ver.shortlist(logp, names, top_k=10)]
text = asr.transcribe([audio], tries=[asr.make_trie(shortlist, token_bonus=2.0)])[0]
```
