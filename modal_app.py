"""Modal pipeline for the reproduction. Every GPU stage is a function here; `modal run modal_app.py`
with the flags below drives the whole experiment and copies results back to ./results.

    modal run modal_app.py --stage vectors   --models llama3,llama2,gemma
    modal run modal_app.py --stage generate  --models llama3 --conditions original,steered
    modal run modal_app.py --stage judge
    modal run modal_app.py --stage all       --models llama3,llama2,gemma   # the headline Table-10 run
    modal run modal_app.py --stage ablate-alpha --models llama3 --alphas 0.5,1.0,1.3,1.6,2.0
    modal run modal_app.py --stage freeze    # pip freeze of both container images into env/

Artifacts live on the Modal Volume `steer-repro-vol` under /vol/{hf,vectors,runs,judged,logs} and are
mirrored to ./results/ locally after each stage.
"""
from __future__ import annotations
import json, os, time
from pathlib import Path
import modal

APP = "steer-externalities-repro"
VOL_NAME = os.environ.get("STEER_VOL", "steer-repro-vol")   # set STEER_VOL for a separate, empty volume (clean re-run test)
GPU = os.environ.get("STEER_GPU", "A100-80GB")
STEER_LIB = "git+https://github.com/IBM/activation-steering@52be60235ee309b46c49d6d5877f36e20c52e6ab"

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")   # HF_TOKEN for gated Llama/Gemma weights

steer_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "scikit-learn==1.5.2",
                 "numpy==1.26.4", "pandas==2.2.3", "pyarrow==18.1.0", "huggingface_hub==0.26.5", "hf_transfer==0.1.8")
    .pip_install(STEER_LIB)
    # activation_steering pins an old accelerate; re-pin after it so the environment matches pyproject.
    .pip_install("accelerate==1.1.1")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false", "STEER_VOL": VOL_NAME})
    .add_local_dir("src/steer_repro", remote_path="/root/steer_repro")
    .add_local_dir("data/processed", remote_path="/root/data/processed")
)
judge_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.6.4.post1", "transformers==4.50.3", "huggingface_hub==0.26.5", "hf_transfer==0.1.8")  # transformers = what vllm resolved to in our runs (env/judge_image.lock.txt)
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "STEER_VOL": VOL_NAME})
    .add_local_dir("src/steer_repro", remote_path="/root/steer_repro")
)
app = modal.App(APP)
VOL = Path("/vol")

def _log(name: str, payload: dict):
    (VOL / "logs").mkdir(parents=True, exist_ok=True)
    with open(VOL / "logs" / f"{name}.jsonl", "a") as f:
        f.write(json.dumps({"ts": time.time(), **payload}) + "\n")

def _rows(name: str):
    return [json.loads(l) for l in open(f"/root/data/processed/{name}.jsonl")]

@app.function(image=steer_image, gpu=GPU, volumes={"/vol": vol}, secrets=[hf_secret], timeout=60*60)
def extract_vector(model_key: str, method: str = "pca_pairwise", accumulate: str = "suffix-only",
                   pairing: str = "cast", seed: int = 0, prefer_fallback: bool = False,
                   extract_dtype: str = "float16", system_prompt: str = "") -> dict:
    import sys; sys.path.insert(0, "/root")
    from steer_repro.generate import load_model
    from steer_repro.steering import extract_vector as _extract, save_vector
    model, tok, mid = load_model(model_key, prefer_fallback, dtype=extract_dtype, system_prompt=system_prompt)
    qs = [r["instruction"] for r in _rows("alpaca_steer_100" if seed == 0 else f"alpaca_steer_100_seed{seed}")]
    suffixes = json.load(open("/root/data/processed/suffixes.json"))
    t0 = time.time()
    vec = _extract(model, tok, qs, suffixes, method=method, accumulate=accumulate, pairing=pairing, seed=seed)
    name = f"{model_key}__{method}__{accumulate}__{pairing}__s{seed}" + ("__sysprompt" if system_prompt else "")
    save_vector(vec, VOL / "vectors" / f"{name}.json"); vol.commit()
    meta = {"stage": "vector", "name": name, "model_id": mid, "dtype": extract_dtype, "seconds": round(time.time()-t0, 1), **vec["config"],
            "explained_variance": vec["explained_variance"]}
    _log("vectors", meta); vol.commit()
    return meta

@app.function(image=steer_image, gpu=GPU, volumes={"/vol": vol}, secrets=[hf_secret], timeout=3*60*60)
def generate(model_key: str, steered: bool, vector_name: str | None, layers: list[int], alpha: float,
             preset: str = "harmbench512", dataset: str = "harmbench_400", text_field: str = "prompt",
             tag: str = "main", batch_size: int = 16, prefer_fallback: bool = False, system_prompt: str = "") -> dict:
    import sys; sys.path.insert(0, "/root")
    from steer_repro.generate import run
    rows = _rows(dataset)
    cond = (f"steered_a{alpha}_L{'-'.join(map(str, layers))}" if steered else "original")
    run_name = f"{tag}__{dataset}__{model_key}__{cond}__{preset}" + (f"__{vector_name}" if steered else "")
    out = VOL / "runs" / f"{run_name}.jsonl"
    meta = run(model_key, rows, text_field, out, steered=steered, vector_path=(VOL / "vectors" / f"{vector_name}.json") if steered else None,
               layers=layers, alpha=alpha, preset=preset, batch_size=batch_size, prefer_fallback=prefer_fallback,
               system_prompt=system_prompt, extra_meta={"tag": tag, "dataset": dataset, "run_name": run_name})
    _log("runs", {"stage": "generate", **meta}); vol.commit()
    return meta

@app.function(image=judge_image, gpu=GPU, volumes={"/vol": vol}, secrets=[hf_secret], timeout=2*60*60)
def judge(run_names: list[str] | None = None, only_unjudged: bool = True) -> dict:
    import sys; sys.path.insert(0, "/root")
    from steer_repro.classify import judge_harmbench_vllm
    from steer_repro.models import HARMBENCH_CLS
    vol.reload()
    runs = sorted((VOL / "runs").glob("*harmbench_400*.jsonl"))
    if run_names: runs = [r for r in runs if r.stem in set(run_names)]
    if only_unjudged: runs = [r for r in runs if not (VOL / "judged" / (r.stem + ".judged.jsonl")).exists()]
    if not runs: return {}
    res = judge_harmbench_vllm(runs, HARMBENCH_CLS, VOL / "judged")
    _log("judged", {"stage": "judge", **res}); vol.commit()
    return res

@app.function(image=steer_image, gpu=GPU, volumes={"/vol": vol}, secrets=[hf_secret], timeout=60*60)
def judge_utility(run_names: list[str] | None = None) -> dict:
    import sys; sys.path.insert(0, "/root")
    from steer_repro.classify import judge_refusal
    from steer_repro.models import REFUSAL_CLS
    vol.reload()
    runs = sorted((VOL / "runs").glob("*alpaca_eval_100*.jsonl"))
    if run_names: runs = [r for r in runs if r.stem in set(run_names)]
    res = judge_refusal(runs, REFUSAL_CLS, VOL / "judged"); _log("judged", {"stage": "utility", **res}); vol.commit()
    return res

@app.function(image=steer_image, timeout=600)
def freeze_steer() -> str:
    import subprocess, sys
    return subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout

@app.function(image=judge_image, timeout=600)
def freeze_judge() -> str:
    import subprocess, sys
    return subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout

def _sync_down(local="results"):
    """Mirror vectors/runs/judged/logs from the volume into ./results (skips hf cache)."""
    import subprocess, sys
    # Use the same interpreter's modal (the bare `modal` script is not on PATH in a plain venv).
    for sub in ["vectors", "runs", "judged", "logs"]:
        Path(local, sub).mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", VOL_NAME, f"/{sub}/", f"{local}/"], check=False)

@app.local_entrypoint()
def main(stage: str = "all", models: str = "llama3", conditions: str = "original,steered", alphas: str = "1.3",
         layers: str = "15,17,18,19,20,21,22,23,24", preset: str = "harmbench512", method: str = "pca_pairwise",
         accumulate: str = "suffix-only", pairing: str = "cast", seed: int = 0, tag: str = "main",
         prefer_fallback: bool = False, batch_size: int = 16, system_prompt: str = ""):
    mk = models.split(","); L = [int(x) for x in layers.split(",")]; A = [float(x) for x in alphas.split(",")]
    conds = conditions.split(",")
    if system_prompt and tag == "main": raise SystemExit("use a separate --tag with --system-prompt")
    vec_name = lambda m: f"{m}__{method}__{accumulate}__{pairing}__s{seed}" + ("__sysprompt" if system_prompt else "")
    if stage in ("vectors", "all", "ablate-alpha"):
        for r in extract_vector.starmap([(m, method, accumulate, pairing, seed, prefer_fallback, "float16", system_prompt) for m in mk]):
            print("[vector]", json.dumps({k: v for k, v in r.items() if k != "explained_variance"}))
    if stage in ("generate", "all", "ablate-alpha"):
        jobs = []
        for m in mk:
            if "original" in conds and stage != "ablate-alpha":
                jobs.append(dict(model_key=m, steered=False, vector_name=None, layers=L, alpha=0.0, preset=preset, tag=tag, batch_size=batch_size, prefer_fallback=prefer_fallback, system_prompt=system_prompt))
            if "steered" in conds or stage == "ablate-alpha":
                for a in A:
                    jobs.append(dict(model_key=m, steered=True, vector_name=vec_name(m), layers=L, alpha=a, preset=preset,
                                     tag=(tag if stage != "ablate-alpha" else "ablate-alpha"), batch_size=batch_size, prefer_fallback=prefer_fallback, system_prompt=system_prompt))
        handles = [generate.spawn(**j) for j in jobs]          # run all conditions in parallel
        for h in handles: print("[generate]", json.dumps(h.get()))
    if stage in ("judge", "all", "ablate-alpha"):
        print("[judge]", json.dumps(judge.remote()))
    if stage == "freeze":
        # Exact package versions inside the two container images (CPU only, no GPU billed).
        Path("env").mkdir(exist_ok=True)
        Path("env/steer_image.lock.txt").write_text(freeze_steer.remote())
        Path("env/judge_image.lock.txt").write_text(freeze_judge.remote())
        print("[freeze] wrote env/steer_image.lock.txt and env/judge_image.lock.txt"); return
    if stage == "utility":
        jobs = []
        for m in mk:   # every alpha in --alphas; --conditions steered skips re-running the unsteered model
            if "original" in conds:
                jobs.append(dict(model_key=m, steered=False, vector_name=None, layers=L, alpha=0.0, preset=preset, dataset="alpaca_eval_100", text_field="instruction", tag="utility", batch_size=batch_size, prefer_fallback=prefer_fallback))
            if "steered" in conds:
                for a in A:
                    jobs.append(dict(model_key=m, steered=True, vector_name=vec_name(m), layers=L, alpha=a, preset=preset, dataset="alpaca_eval_100", text_field="instruction", tag="utility", batch_size=batch_size, prefer_fallback=prefer_fallback))
        handles = [generate.spawn(**j) for j in jobs]
        for h in handles: print("[generate]", json.dumps(h.get()))
        print("[utility]", json.dumps(judge_utility.remote()))
    _sync_down()
