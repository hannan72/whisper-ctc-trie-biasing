"""Run the LibriSpeech biasing benchmark on Modal A100s.

  modal run modal_run.py::prepare                     # data + models into the volume (once)
  modal run modal_run.py::smoke                       # 64 clips, base + ctc_trie
  modal run --detach modal_run.py::full               # both splits, all configs, in parallel
  modal volume get asr-biasing results/a100 results/  # fetch outputs

Each (split, config) pair runs in its own container and writes to its own folder, so
containers never write the same file. The CTC shortlist of a split is computed once,
before the fan-out, and copied into each folder. The runner checkpoints every 200
clips and the volume is committed every few minutes, so a retried container resumes.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import threading

import modal

APP = "asr-ctc-trie-biasing"
VOL = "/vol"
GPU = "A100"
GPU_LABEL = "Modal A100"
CONFIGS = ["base", "prompt_full", "trie_full", "ctc_prompt", "ctc_trie", "oracle_trie"]
SPLITS = ["test-clean", "test-other"]
MODELS = ["openai/whisper-large-v3-turbo", "nvidia/parakeet-ctc-0.6b"]
FBAI = "https://raw.githubusercontent.com/facebookresearch/fbai-speech/main/is21_deep_bias/ref/"

here = pathlib.Path(__file__).parent
volume = modal.Volume.from_name("asr-biasing", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "curl")
    .pip_install("torch==2.15.0", "transformers==5.26.0", "numpy", "soundfile",
                 "huggingface_hub")
    .env({"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(here / "biasing", "/root/proj/biasing")
    .add_local_dir(here / "eval", "/root/proj/eval")
)
app = modal.App(APP, image=image)


def _committer(stop: threading.Event, every: int = 180) -> None:
    while not stop.wait(every):
        try:
            volume.commit()
        except Exception as e:  # a failed periodic commit must not kill the run
            print("volume commit failed:", e)


def _run(args: list[str]) -> None:
    stop = threading.Event()
    t = threading.Thread(target=_committer, args=(stop,), daemon=True)
    t.start()
    try:
        subprocess.run(["python", "eval/run_librispeech.py", *args], cwd="/root/proj",
                       check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    finally:
        stop.set()
        volume.commit()


def _common(split: str) -> list[str]:
    return ["--librispeech", f"{VOL}/data/LibriSpeech", "--ref-dir", f"{VOL}/data/fbai_ref",
            "--split", split, "--distractors", "1000", "--gpu-label", GPU_LABEL]


@app.function(volumes={VOL: volume}, timeout=3 * 3600, cpu=4)
def prepare() -> str:
    data = pathlib.Path(VOL, "data")
    (data / "fbai_ref").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for n in (100, 1000):
            f = data / "fbai_ref" / f"{split}.biasing_{n}.tsv"
            if not f.exists():
                subprocess.run(["curl", "-sSLf", "--retry", "3", "-o", str(f),
                                FBAI + f.name], check=True)
        if not (data / "LibriSpeech" / split).exists():
            tgz = data / f"{split}.tar.gz"
            subprocess.run(["curl", "-sSLf", "--retry", "3", "-o", str(tgz),
                            f"https://www.openslr.org/resources/12/{split}.tar.gz"], check=True)
            subprocess.run(["tar", "-xzf", str(tgz), "-C", str(data)], check=True)
            tgz.unlink()
    from huggingface_hub import snapshot_download
    for m in MODELS:
        snapshot_download(m, allow_patterns=["*.json", "*.txt", "model.safetensors"])
    volume.commit()
    flacs = sum(1 for _ in (data / "LibriSpeech").rglob("*.flac"))
    return f"{flacs} flac files; refs: {sorted(os.listdir(data / 'fbai_ref'))}"


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=2 * 3600, retries=2)
def shortlist(split: str, limit: int = 0) -> None:
    out = f"{VOL}/results/a100/{split}/_shortlist" + (f"_n{limit}" if limit else "")
    args = _common(split) + ["--configs", "ctc_trie", "--out", out, "--batch-size", "16"]
    if limit:
        args += ["--limit", str(limit)]
    # Computes and caches the shortlist, then decodes ctc_trie here as well.
    _run(args)


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=4 * 3600, retries=2)
def decode(split: str, config: str, limit: int = 0) -> None:
    volume.reload()
    suffix = f"_n{limit}" if limit else ""
    src = pathlib.Path(f"{VOL}/results/a100/{split}/_shortlist{suffix}")
    out = pathlib.Path(f"{VOL}/results/a100/{split}/{config}{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*_parakeet-ctc-0.6b.json"):
        if not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    args = _common(split) + ["--configs", config, "--out", str(out), "--batch-size", "32"]
    if limit:
        args += ["--limit", str(limit)]
    _run(args)


@app.function(timeout=8 * 3600)
def orchestrate(limit: int, configs: list[str]) -> str:
    """Runs inside Modal, so the job survives the local client going away
    (launch with `modal run --detach`)."""
    list(shortlist.map(SPLITS, kwargs={"limit": limit}))
    jobs = [(s, c) for s in SPLITS for c in configs if c != "ctc_trie"]
    list(decode.starmap(jobs, kwargs={"limit": limit}))
    return f"done: {len(SPLITS)} shortlist+ctc_trie runs, {len(jobs)} decode runs"


@app.local_entrypoint()
def smoke() -> None:
    print(orchestrate.remote(64, ["base", "ctc_trie", "prompt_full"]))


@app.local_entrypoint()
def full() -> None:
    print(orchestrate.remote(0, CONFIGS))

