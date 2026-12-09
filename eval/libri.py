"""LibriSpeech + fbai-speech biasing-list loading, shared by the Whisper and Parakeet runners
(no torch / transformers imports, so it works in any environment)."""
from __future__ import annotations

import ast
import json
import os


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
