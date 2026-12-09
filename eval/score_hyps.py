"""Score saved hypothesis files with the same normaliser and metrics as the Whisper runs.

  python eval/score_hyps.py results/parakeet            # finds every hyp_<config>.json below
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from biasing.scoring import BiasScore  # noqa: E402
from libri import load_refs  # noqa: E402

REF_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "fbai_ref"
SPLITS = ("test-clean", "test-other")


def normaliser():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import WhisperTokenizer
    return WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").normalize


def score(hyps: dict, refs: dict, norm) -> dict:
    s = BiasScore()
    for k, h in hyps.items():
        u = refs[k]
        s.add(norm(u["ref"]).split(), norm(h).split(), rare={norm(w) for w in u["rare"]},
              bias_list={norm(w) for w in u["list"]})
    return s.summary()


def _score_file(args):
    root, f = args
    f = pathlib.Path(f)
    config = f.stem[len("hyp_"):]
    meta_f = f.with_name(f"meta_{config}.json")
    meta = json.load(open(meta_f)) if meta_f.exists() else {}
    split = meta.get("split") or next((s for s in SPLITS if s in str(f)), None)
    if split is None:
        return None
    refs = {u["id"]: u for u in load_refs(str(REF_DIR / f"{split}.biasing_1000.tsv"))}
    res = score(json.load(open(f)), refs, normaliser())
    res.update({"path": str(f.parent.relative_to(root)), "split": split, "config": config,
                "seconds": meta.get("seconds"), "gpu": meta.get("gpu")})
    return res


def main(root: str) -> None:
    from multiprocessing import Pool
    files = [(root, str(f)) for f in sorted(pathlib.Path(root).rglob("hyp_*.json"))]
    with Pool(min(len(files), os.cpu_count() or 1)) as pool:
        rows = [r for r in pool.map(_score_file, files) if r is not None]
    for res in rows:
        print(f"{res['path']:45s} {res['config']:10s} n={res['ref_words']:6d} "
              f"WER {res['WER']:5.2f}  U-WER {res['U-WER']:5.2f}  B-WER {res['B-WER']:5.2f}  "
              f"ins {res['listed_insertions']:4d}  {res['seconds']}s", flush=True)
    pathlib.Path(root, "scores.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/parakeet")
