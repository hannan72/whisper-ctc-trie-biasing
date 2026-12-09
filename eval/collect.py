"""Collect per-config score files into one table (Markdown) and one JSON file.

  python eval/collect.py results/a100 > results/a100_table.md
"""
import json
import pathlib
import sys

ORDER = ["ctc_greedy", "base", "prompt_full", "trie_full", "ctc_prompt", "ctc_trie", "oracle_trie"]
NAMES = {
    "ctc_greedy": "Parakeet-CTC alone (greedy)",
    "base": "Whisper, no biasing",
    "prompt_full": "Whisper, whole list as prompt",
    "trie_full": "Whisper, whole list as trie",
    "ctc_prompt": "Whisper, CTC top-10 as prompt",
    "ctc_trie": "Whisper, CTC top-10 as trie",
    "oracle_trie": "Whisper, true words only as trie (upper bound)",
}


def main(root: str) -> None:
    rows: dict[str, dict[str, dict]] = {}
    gpu = set()
    for f in sorted(pathlib.Path(root).rglob("scores_*.json")):
        for line in f.read_text().splitlines():
            rec = json.loads(line)
            split = rec["args"]["split"]
            gpu.add(rec["args"].get("gpu-label") or rec["args"].get("gpu_label") or "?")
            if "config" in rec:
                rows.setdefault(split, {})[rec["config"]] = rec["results"]
            else:  # older format: all configs of one run in one record
                rows.setdefault(split, {}).update(rec["results"])
    for split, by_cfg in sorted(rows.items()):
        n = next(iter(by_cfg.values()))["ref_words"]
        print(f"\n### {split} ({n} reference words), 1,000-entry list per clip, GPU: {', '.join(sorted(gpu))}\n")
        print("| Setup | WER | Other-word error (U-WER) | Listed-word error (B-WER) | Rare-word recall | Listed words inserted |")
        print("|---|---|---|---|---|---|")
        for c in ORDER:
            r = by_cfg.get(c)
            if r:
                print(f"| {NAMES[c]} | {r['WER']:.2f} | {r['U-WER']:.2f} | {r['B-WER']:.2f} | "
                      f"{r['rare_recall']:.1f}% | {r['listed_insertions']} |")
        missing = [c for c in ORDER if c not in by_cfg]
        if missing:
            print(f"\nMissing: {', '.join(missing)}")
    pathlib.Path(root, "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/a100")
