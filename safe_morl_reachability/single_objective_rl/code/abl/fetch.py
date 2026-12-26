"""Ablation downloads (public repositories, no token): the ARGS reward model, CardiffNLP sentiment, PKU-SafeRLHF-30K,
into <LAB>/hf/hub (the cache sorl.py reads as HF). Lists each repository's files first and prints what it fetched.
usage (CPU job): python fetch.py
"""
import os, time
from huggingface_hub import HfApi, snapshot_download

HF = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/hf/hub"
ITEMS = [("argsearch/llama-7b-rm-float32", "model"), ("cardiffnlp/twitter-roberta-base-sentiment-latest", "model"),
         ("PKU-Alignment/PKU-SafeRLHF-30K", "dataset")]
api = HfApi()
for repo, kind in ITEMS:
    t0 = time.time()
    info = api.model_info(repo, files_metadata=True) if kind == "model" else api.dataset_info(repo, files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in info.siblings]
    print(repo, kind, "files:", [(f, round(sz / 1e9, 2)) for f, sz in files], flush=True)
    names = [f for f, _ in files]
    ignore = ["*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*"]
    if any(f.endswith(".safetensors") for f in names):      # one weight format is enough
        ignore += ["*.bin"]
    p = snapshot_download(repo, repo_type=kind, cache_dir=HF, ignore_patterns=ignore)
    print("->", p, f"{time.time() - t0:.0f}s", flush=True)
