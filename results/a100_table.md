
### test-clean (52349 reference words), 1,000-entry list per clip, GPU: Modal A100

| Setup | WER | Other-word error (U-WER) | Listed-word error (B-WER) | Rare-word recall | Listed words inserted |
|---|---|---|---|---|---|
| Parakeet-CTC alone (greedy) | 2.22 | 1.38 | 9.37 | 90.6% | 0 |
| Whisper, no biasing | 1.85 | 1.15 | 7.88 | 92.1% | 1 |
| Whisper, whole list as prompt | 2.15 | 1.37 | 8.82 | 92.5% | 71 |
| Whisper, whole list as trie | 1.34 | 1.12 | 3.18 | 97.0% | 9 |
| Whisper, CTC top-10 as prompt | 2.41 | 1.90 | 6.79 | 95.7% | 268 |
| Whisper, CTC top-10 as trie | 1.24 | 1.03 | 3.02 | 97.1% | 6 |
| Whisper, true words only as trie (upper bound) | 1.25 | 1.05 | 2.98 | 97.1% | 6 |

### test-other (52281 reference words), 1,000-entry list per clip, GPU: Modal A100

| Setup | WER | Other-word error (U-WER) | Listed-word error (B-WER) | Rare-word recall | Listed words inserted |
|---|---|---|---|---|---|
| Parakeet-CTC alone (greedy) | 4.06 | 2.44 | 19.09 | 80.9% | 3 |
| Whisper, no biasing | 3.83 | 2.47 | 16.47 | 83.6% | 6 |
| Whisper, whole list as prompt | 4.79 | 3.52 | 16.57 | 84.0% | 87 |
| Whisper, whole list as trie | 2.61 | 2.21 | 6.34 | 93.7% | 7 |
| Whisper, CTC top-10 as prompt | 4.56 | 3.81 | 11.51 | 91.8% | 400 |
| Whisper, CTC top-10 as trie | 2.61 | 2.20 | 6.44 | 93.6% | 7 |
| Whisper, true words only as trie (upper bound) | 2.53 | 2.16 | 6.00 | 94.1% | 6 |
