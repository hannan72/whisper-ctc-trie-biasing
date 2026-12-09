"""Parakeet + NeMo phrase boosting (GPU-PB / TurboBias) on the LibriSpeech biasing benchmark,
on Modal A100s. Uses the data and the CTC shortlists already in the `asr-biasing` volume
(created by modal_run.py).

  modal run modal_nemo.py::smoke                       # 32 clips, every config, both models
  modal run modal_nemo.py::sweep                       # alpha sweep on the 300 pilot clips
  modal run --detach modal_nemo.py::full --alpha A     # both splits, all configs, both models
  modal volume get asr-biasing results/parakeet results/
  python eval/score_hyps.py results/parakeet
"""
from __future__ import annotations

import glob
import os
import subprocess

import modal

VOL = "/vol"
GPU = "A100"
SPLITS = ["test-clean", "test-other"]
MODELS = ["nvidia/parakeet-tdt-0.6b-v2", "nvidia/parakeet-ctc-0.6b"]
CONFIGS = ["greedy", "beam", "pb_full", "pb_ctc10", "pb_oracle",
           "pbg_full", "pbg_ctc10", "pbg_oracle"]

here = os.path.dirname(os.path.abspath(__file__))
volume = modal.Volume.from_name("asr-biasing", create_if_missing=True)
nemo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg", "git", "build-essential")
    .pip_install("nemo_toolkit[asr]==3.0.0")
    .env({"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(os.path.join(here, "eval"), "/root/proj/eval")
)
app = modal.App("asr-nemo-boosting", image=nemo_image)


def _shortlist(split: str) -> str:
    found = glob.glob(f"{VOL}/results/a100/{split}/_shortlist/shortlist_{split}_N1000_o0_n*_parakeet-ctc-0.6b.json")
    if not found:
        raise FileNotFoundError(f"no CTC shortlist for {split}; run modal_run.py first")
    return found[0]


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=6 * 3600, retries=1)
def run(model: str, split: str, configs: str, out: str, alpha: float = 1.0, beam: int = 8,
        limit: int = 0, offset: int = 0) -> str:
    volume.reload()
    args = ["python", "eval/run_parakeet.py", "--model", model, "--split", split,
            "--librispeech", f"{VOL}/data/LibriSpeech", "--ref-dir", f"{VOL}/data/fbai_ref",
            "--shortlist", _shortlist(split), "--configs", configs, "--out", f"{VOL}/{out}",
            "--alpha", str(alpha), "--beam", str(beam)]
    if limit:
        args += ["--limit", str(limit), "--offset", str(offset)]
    try:
        subprocess.run(args, cwd="/root/proj", check=True)
    finally:
        volume.commit()
    return f"{model} {split} {configs}: done"


def _tag(model: str) -> str:
    return model.split("/")[-1]


@app.local_entrypoint()
def smoke() -> None:
    jobs = [(m, "test-other", ",".join(CONFIGS), f"results/parakeet_smoke2/{_tag(m)}/test-other")
            for m in MODELS]
    for r in run.starmap(jobs, kwargs={"limit": 32}):
        print(r)


@app.local_entrypoint()
def sweep() -> None:
    """Pick alpha on the same 300 test-other clips used to pick Whisper's bonus."""
    jobs = []
    for m in MODELS:
        for a in (0.5, 1.0, 2.0, 4.0):
            jobs.append((m, "test-other", "pb_full,pbg_full",
                         f"results/parakeet_sweep/{_tag(m)}/alpha{a}", a))
    for r in run.starmap(jobs, kwargs={"limit": 300}):
        print(r)
    jobs = [(m, "test-other", "greedy,beam", f"results/parakeet_sweep/{_tag(m)}/nobias")
            for m in MODELS]
    for r in run.starmap(jobs, kwargs={"limit": 300}):
        print(r)


@app.local_entrypoint()
def full(alpha_tdt: float = 1.0, alpha_ctc: float = 1.0) -> None:
    print(orchestrate.remote(alpha_tdt, alpha_ctc))


@app.function(timeout=8 * 3600)
def orchestrate(alpha_tdt: float, alpha_ctc: float) -> str:
    jobs = []
    for m in MODELS:
        a = alpha_tdt if "tdt" in m else alpha_ctc
        for s in SPLITS:
            for c in CONFIGS:
                jobs.append((m, s, c, f"results/parakeet/{_tag(m)}/{s}", a))
    return "\n".join(run.starmap(jobs))
