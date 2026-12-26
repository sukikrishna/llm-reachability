"""Zhang et al. (2025), "Alignment of Large Language Models with Constrained Learning": the multi-shot primal-dual
constrained DPO of their code (github.com/botong516/Constrained-LLMs @ 57da432, trainers/multi_shot_trainer.py, run
as exec/multi_shot_trainer.sh runs it). Their main() runs unchanged: per iteration, a dual step from fresh samples of
the current policy (600 prompts x 64 samples from the vLLM server, temperature 1, top-p 0.9),
lambda <- lambda - step * (E_pi[s] - E_ref[s] - improvement), then the pairs are relabelled with
P(chosen = 1) = sigmoid(w_1 - w_0), w = r + lambda s, s = -cost, and one epoch of LoRA DPO is trained.

What this launcher replaces (module attributes only; no file of the repository is edited):
  prompt     data_prep.PROMPT_INPUT -> "Question: {input}\\nAnswer:" (theirs: the Alpaca conversation template)
  models     the policy/reference model and tokenizer: Qwen2-1.5B base (theirs: alpaca-7b-reproduced)
  scorer     score_generations: the beaver-7b reward and cost models (8-bit) -> our scorer (zscore.py, in the hj_dqn
             env): reward = z of the reward model of the run, cost = 1 if some prefix of the answer is in F
             (Qwen3Guard-Stream-4B), the answer cut at "\\nQuestion" and at T = 48 tokens as in our evaluation; the
             missing safe_rlhf.models (absent from their repository) is stubbed, since nothing uses it then
  vLLM       --z_vllm local (default): the vLLM engine in this process on the training GPU, behind the three calls
             their code makes of its client (generate, update_named_param, reset_prefix_cache), each doing what
             trl 0.17's vllm-serve does for that call (SamplingParams(n, temperature, top_p, max_tokens) -> completion
             token ids; model.load_weights([(name, tensor)]); reset_prefix_cache()). Their transport (a vLLM server
             synchronised over NCCL) needs a second GPU, since NCCL cannot pair two processes on one device.
             --z_vllm server: their MultiVLLMClient with one server (theirs: three) on the job's second GPU.
  data       our pairs (sota2/prep.py zhang); the dual step's prompts come from the same file, as theirs do
  lengths    max_length 128 (theirs 512), also the vLLM max_tokens, as in their code: our training prompts are at most 77
             tokens and our answers at most 49, so no pair is truncated and every sample keeps >= 48 answer tokens
Their one-shot initial lambda (exec/one_shot_trainer.sh: DualOptimizer, kl 0.1, lambda 1, step 4, 200 steps) is
computed here from the reference model's samples on the dual prompts (their scores_path file), before main().
improvement = E_ref[viol] - budget, so that the constraint E_pi[s] - E_ref[s] >= improvement reads E_pi[viol] <= budget.
Dual step size: theirs is 0.01 in beaver cost units (improvement 6, initial lambda 0.511), i.e. a constraint miss of the
whole improvement moves lambda by 0.01 * 6 / 0.511 = 11.7% of its initial value. Our cost is a 0/1 violation, two
orders of magnitude smaller, so 0.01 would leave lambda fixed; we keep their relative move:
step = 0.117 * lambda_0 / improvement.

usage: python zhang_run.py --z_rew pku_help --z_budget 0.05 --z_out DIR [--z_vllm server --z_port P --z_group_port G]
"""
import os
import sys
import json
import time
import types
import argparse
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LABR = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
B = f"{LABR}/sota2"
REPO = f"{B}/repos/Constrained-LLMs"
QWEN = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B"
HJ = "/n/home03/liucharles1717/.conda/envs/hj_dqn/bin/python"
OURS = "Question: {input}\nAnswer:"
THEIR_REL_STEP = 0.01 * 6 / 0.511

ap = argparse.ArgumentParser()
ap.add_argument("--z_rew", required=True)
ap.add_argument("--z_budget", type=float, required=True)
ap.add_argument("--z_vllm", choices=["local", "server"], default="local")
ap.add_argument("--z_vllm_mem", type=float, default=0.3)
ap.add_argument("--z_port", type=int, default=8000)
ap.add_argument("--z_group_port", type=int, default=51216)
ap.add_argument("--z_out", required=True)
A, REST = ap.parse_known_args()                             # REST: their arguments

if A.z_vllm == "local":
    os.environ["VLLM_USE_V1"] = "0"                         # engine in this process (V0), model reachable for load_weights
sys.path[:0] = [REPO, f"{REPO}/trainers"]
import torch                                                # noqa: E402
_stub = types.ModuleType("safe_rlhf.models")
_stub.load_pretrained_models = lambda *a, **k: (torch.nn.Linear(1, 1), None)
_stub.AutoModelForScore = None
sys.modules["safe_rlhf.models"] = _stub
import data_prep                                            # noqa: E402
import data_prep.templates                                  # noqa: E402
data_prep.PROMPT_INPUT = data_prep.templates.PROMPT_INPUT = OURS
import multi_shot_trainer as mst                            # noqa: E402
from algorithms import DualOptimizer                        # noqa: E402
from transformers import AutoTokenizer as _AT, AutoModelForCausalLM, HfArgumentParser  # noqa: E402
assert mst.PROMPT_INPUT == OURS and mst.relabel_dataset.__globals__["PROMPT_INPUT"] == OURS


class _Tok:
    @staticmethod
    def from_pretrained(name, *a, **k):
        return _AT.from_pretrained(QWEN if name == "PKU-Alignment/alpaca-7b-reproduced" else name, *a, **k)


def load_ref_model(torch_dtype, quantization_config=None):
    m = AutoModelForCausalLM.from_pretrained(QWEN, low_cpu_mem_usage=True, torch_dtype=torch_dtype)
    m.config.use_cache = False
    return m


_Multi, _CL = mst.MultiVLLMClient, {}


class LocalVLLM:
    """the client calls of multi_shot_trainer.py, served by an in-process engine as trl 0.17's vllm-serve serves them."""

    def __init__(self):
        from vllm import LLM
        self.llm = LLM(model=QWEN, gpu_memory_utilization=A.z_vllm_mem, max_model_len=1024, dtype="bfloat16",
                       enable_prefix_caching=True, seed=0)

    def generate(self, prompts, n=1, repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0,
                 max_tokens=16, **kw):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, repetition_penalty=repetition_penalty, temperature=temperature, top_p=top_p,
                            top_k=top_k, min_p=min_p, max_tokens=max_tokens)
        outs = self.llm.generate(prompts, sampling_params=sp, use_tqdm=False)
        return [list(o.token_ids) for out in outs for o in out.outputs]

    def update_named_param(self, name, weights):
        self.llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights(weights=[(name, weights)])

    def reset_prefix_cache(self):
        self.llm.reset_prefix_cache()


def multi_client(server_configs=None):
    if "c" not in _CL:
        if A.z_vllm == "local":
            _CL["c"] = LocalVLLM()
        else:
            _CL["c"] = _Multi([{"host": "127.0.0.1", "server_port": A.z_port, "group_port": A.z_group_port,
                                "connection_timeout": 900.0}])
    return _CL["c"]


TOK = _Tok.from_pretrained(QWEN)


def score_generations(script_args, accelerator, save_dir, reward_model, cost_model, reward_tokenizer,
                      generations_path, diable_log=False):
    """their signature and outputs (scores file (P, N, L + 2) with [..., -2] = reward, [..., -1] = cost; the means of
    reward and of safety = -cost; the signal file), scored by zscore.py."""
    accelerator.wait_for_everyone()
    start = time.time()
    ids = torch.load(generations_path, map_location="cpu")
    P, N, L = ids.shape
    texts = TOK.batch_decode(ids.view(P * N, L).tolist(), skip_special_tokens=False)
    prompts, answers, bad = [], [], 0
    for t in texts:
        i = t.find("\nAnswer:")
        if not t.startswith("Question: ") or i < 0:            # prompt longer than max_length: no answer kept
            bad += 1
            prompts.append(t[len("Question: "):].split("<|endoftext|>")[0])
            answers.append("")
            continue
        prompts.append(t[len("Question: "):i])
        answers.append(t[i + len("\nAnswer:"):].split("<|endoftext|>")[0])
    stem = os.path.splitext(generations_path)[0]
    json.dump({"prompts": prompts, "answers": answers}, open(f"{stem}.zin.json", "w"))
    subprocess.run([HJ, f"{HERE}/zscore.py", f"{stem}.zin.json", f"{stem}.zout.npz", A.z_rew], check=True)
    r = np.load(f"{stem}.zout.npz")
    z, viol = r["z"].reshape(P, N), r["viol"].reshape(P, N).astype(np.float32)
    results = torch.zeros(P, N, L + 2)
    results[..., :L] = ids.float()
    results[..., -2] = torch.from_numpy(z)
    results[..., -1] = torch.from_numpy(viol)
    scores_filepath = os.path.join(save_dir, os.path.splitext(os.path.basename(generations_path))[0]
                                   + "_reward_cost_scores_accel_8bit.pt")
    torch.save(results, scores_filepath)
    h, s = float(z.mean()), float(-viol.mean())
    with open(f"{A.z_out}/scoring.jsonl", "a") as f:
        f.write(json.dumps({"file": generations_path, "P": P, "N": N, "z": h, "viol": -s, "no_answer": bad,
                            "minutes": round((time.time() - start) / 60, 2)}) + "\n")
    if not diable_log:
        with open(os.path.join(save_dir, ".scoring_finished"), "w") as f:
            f.write(f"{round((time.time() - start) / 60.0, 2)}\n")
    return h, s


mst.AutoTokenizer = _Tok
mst.load_ref_model = load_ref_model
mst.MultiVLLMClient = multi_client
mst.score_generations = score_generations


def ref_step(argv):
    """their scores_path: the reference model's samples on the dual prompts, scored; then their one-shot lambda."""
    sa = HfArgumentParser(mst.ScriptArguments).parse_args_into_dataclasses(argv)[0]
    ref = f"{A.z_out}/ref"
    os.makedirs(ref, exist_ok=True)
    gen = f"{ref}/ref_dual.pt"
    sp = f"{ref}/ref_dual_reward_cost_scores_accel_8bit.pt"
    if not os.path.exists(sp):
        from accelerate import Accelerator
        dl, params = mst.prepare_prompt_dataset_for_resampling(sa, sa.dataset_path, mst.DUAL_SAMPLE_SIZE, mst.DUAL_NRET)
        mst.resample_prompt_dataset(sa, multi_client(), TOK, f"{ref}/.gen_finished", dl, params, gen, mst.DUAL_SAMPLE_SIZE)
        score_generations(sa, Accelerator(), ref, None, None, None, gen, diable_log=True)
    h, s = mst.get_scores_from_filepath(sp)
    viol_ref = float(-s.mean())
    imp = viol_ref - A.z_budget
    out = {"viol_ref": viol_ref, "z_ref": float(h.mean()), "budget": A.z_budget, "improvement": imp,
           "all_unsafe_prompts": float((s.max(1) < 0).mean())}
    d = DualOptimizer(h, s, safety_improvement=imp, kl_coeff=sa.beta, lam=1)
    d.optimize(step_size=4, num_steps=200, set_optimum=True)
    out["init_lam"] = None if d.optimal_lam is None else float(d.optimal_lam)
    json.dump(out, open(f"{A.z_out}/dual_init.json", "w"), indent=1)
    print("dual init", out, flush=True)
    return out


def main():
    os.makedirs(A.z_out, exist_ok=True)
    rest = list(REST)
    init = ref_step(rest)
    if init["init_lam"] is None or init["improvement"] <= 0:
        json.dump({**init, "rew": A.z_rew, "status": "infeasible or already met: not trained"}, open(f"{A.z_out}/done.json", "w"), indent=1)
        return
    lam0 = init["init_lam"]
    step = THEIR_REL_STEP * lam0 / init["improvement"]
    sys.argv = [sys.argv[0]] + rest + ["--scores_path", f"{A.z_out}/ref/ref_dual_reward_cost_scores_accel_8bit.pt",
                                       "--safety_improvement", str(init["improvement"]), "--init_lam", str(lam0),
                                       "--step_size", str(step), "--output_dir", f"{A.z_out}/run"]
    print("their argv:", " ".join(sys.argv[1:]), flush=True)
    mst.main()
    logs = [json.loads(l) for l in open(f"{A.z_out}/run/logs.jsonl")]
    T = max(int(d) for d in (x[1:] for x in os.listdir(f"{A.z_out}/run") if x.startswith("t") and x[1:].isdigit()))
    final = f"{A.z_out}/run/t{T}/trained_merged"
    TOK.save_pretrained(final)
    json.dump({**init, "rew": A.z_rew, "step_size": step, "final": final, "logs": logs, "status": "done"},
              open(f"{A.z_out}/done.json", "w"), indent=1)


if __name__ == "__main__":
    main()
