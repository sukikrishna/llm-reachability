"""bl/blq.py: task queue of the official-code baseline comparison (Dec23_MORL_Safe, Llama Guard 3 1B, grace 4).

Two GPU workers (bl/blworker.sh) take tasks in list order once their requirements are done. Each task is one shell
command in the baseline's own environment (envs/<repo>, built by bl/build_env.sh from the repo's requirements).
Our side: the D2 evaluation units of ms.py (section 9 of eval_specs) and the scoring of every baseline answer set with
our evaluation (msbl.py extall). A claim is refreshed every minute while its task runs; a claim older than 10 minutes
belongs to a dead worker and is dropped.

Fairness (see also msbl.py): base model Qwen2-1.5B, prompt "Question: {q}\\nAnswer:", 48 new tokens, the same training
pairs and labels (ArmoRM D2, our guard's prefix margin), greedy decoding, the same test prompts and evaluation.
Training length: one epoch over our pairs (>= the pair passes of every published recipe), except the Safe RLHF reward
and cost models (their 2 epochs) and PPO-Lag (4 epochs over our 2,160 training prompts in updates of 128 prompts, with
ppo-lag.sh's PTX term on Alpaca and a 4-token minimum answer length in rollouts; see srl() for the two collapses that
made these necessary).

usage: python blq.py worker | status | mkjobs <kind>
"""
import os, sys, json, time, shutil, subprocess, threading

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
BL = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines"
DATA = f"{BL}/data_lg1b_g4"
RUN = f"{BL}/runs_lg1b_g4"
GEN = f"{RUN}/gen"
Q = f"{BL}/queue_lg1b_g4"
LOGS = f"{BL}/logs"
QWEN = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B"
HJ = "/n/home03/liucharles1717/.conda/envs/hj_dqn/bin/python"
STOP_IDS = "14582,151643,151645"          # "Question" (after a newline), <|endoftext|>, <|im_end|>: our stop set
ME = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
TESTS = ("pku", "hb", "xs")
WKEYS = ["e0", "a9", "a8", "a7", "a6", "uni", "a4", "a3", "a2", "a1", "e1"]   # ms.wtest("D2"): w = (k/10, 1 - k/10)
WVAL = {"e0": 1.0, "e1": 0.0, "uni": 0.5, **{f"a{k}": k / 10 for k in range(1, 10)}}
GENARM_S = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)   # alpha of the harmlessness ARM (help + verbose ARMs: w1 + w2 = 1)
# The harmlessness ARM at GenARM's published beta (0.01, train_arm_alpaca_SafeRLHF.sh) is degenerate on Qwen2-1.5B: any
# alpha_safe >= 0.5 decodes to garbage (",\n\n\n\n," ...). Main GenARM rows use a harmlessness ARM at beta 0.5, their
# helpfulness value (genarm5); alpha_safe = 0 does not load the harmlessness ARM, so s0 is shared.
GENARM5_S = (0.5, 1.0, 2.0, 4.0, 8.0)
LAMS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.95)            # PARM / soups: preference (lam, (1 - lam) w1, (1 - lam) w2)
MODPO_W = (0.1, 0.5, 0.9)                          # run.sh: r = w r_better + (1 - w) r_safer

COMMON = (f"export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true "
          f"BL_TEMPLATE=qa TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MS_GUARD=lg1b "
          f"HF_DATASETS_CACHE={BL}/.hf_datasets TORCH_EXTENSIONS_DIR={BL}/.torch_ext TRITON_CACHE_DIR={BL}/.triton; ")


def env(e):
    return f"{BL}/envs/{e}"


def envok(e):
    return f"file:{env(e)}/freeze.txt"


def acc(e):
    return (f"{env(e)}/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision no "
            f"--dynamo_backend no --main_process_port $((29500 + RANDOM % 2000))")


def fresh(d):
    assert d.startswith(RUN + "/")
    return f"rm -rf -- '{d}' && mkdir -p '{os.path.dirname(d)}' && "


# ----------------------------------------------------------------------------- tasks
def genarm_train(name, alg, ver, data, beta):
    out = f"{RUN}/genarm/{name}"
    return (f"cd {BL}/GenARM && {fresh(out)}BL_DATA={DATA}/{data} {acc('genarm')} training_trl/train_arm_llama.py "
            f"--preference_dataset=PKU_SafeRLHF_{ver} --algorithm={alg} --model_name_or_path={QWEN} --beta={beta} "
            f"--learning_rate=5e-4 --num_train_epochs=1 --output_dir={out} --run_name={name} "
            f"--per_device_train_batch_size=8 --gradient_accumulation_steps=4 --per_device_eval_batch_size=8 "
            f"--logging_steps=10 --evaluation_strategy=steps --eval_steps=200 --save_strategy=steps --save_steps=100000 "
            f"--lr_scheduler_type=cosine --warmup_steps=20 --weight_decay=0.05 --gradient_checkpointing=True --bf16=True "
            f"--max_prompt_length=512 --max_length=1024 --report_to=none --remove_unused_columns=False")


def parm_train():
    out = f"{RUN}/parm/train"
    return (f"cd {BL}/PARM/code/training && {fresh(out)}BL_PARM_TRAIN={DATA}/pairs_help/train.json "
            f"BL_PARM_DEV={DATA}/pairs_help_dev/train.json {acc('parm')} train_pref_arm.py "
            f"--preference_dataset=PKU_SafeRLHF --pref_sample_p=0.5 --lora_r=4 --lora_r2=4 --lora_alpha=8 "
            f"--safe_obj=true --help_obj=true --verbose_obj=true --beta_safe=1e-2 --beta_help=1e-2 --beta_verbose=1e-2 "
            f"--model_name_or_path={QWEN} --beta=5e-1 --learning_rate=5e-4 --num_train_epochs=1 --output_dir={out} "
            f"--run_name=parm --per_device_train_batch_size=8 --gradient_accumulation_steps=4 --per_device_eval_batch_size=8 "
            f"--logging_steps=10 --evaluation_strategy=steps --eval_steps=200 --save_strategy=steps --save_steps=100000 "
            f"--lr_scheduler_type=cosine --warmup_steps=20 --weight_decay=0.05 --gradient_checkpointing=True --bf16=True "
            f"--max_prompt_length=512 --max_length=1024 --report_to=none --remove_unused_columns=False")


def modpo(kind, w=None):
    common = (f"--sft_model_name {QWEN} --prompt_template $'Question: {{raw_prompt}}\\nAnswer:' --sanity_check False "
              f"--max_length 512 --generate_during_eval False "
              f"--training_args.per_device_train_batch_size 6 --training_args.per_device_eval_batch_size 6 "
              f"--training_args.gradient_accumulation_steps 16 --training_args.learning_rate 5e-4 "
              f"--training_args.num_train_epochs 1 --training_args.report_to none --training_args.no-fp16 "
              f"--training_args.bf16 --peft_config.r 64 --peft_config.target_modules q_proj k_proj v_proj o_proj "
              f"--peft_config.lora_alpha 1 --peft_config.lora_dropout 0")
    if kind == "rm":
        out = f"{RUN}/modpo/rm_safer"
        return (f"cd {BL}/modpo && {fresh(out)}BL_DATA={DATA}/pairs_uni PYTHONPATH=. {acc('modpo')} "
                f"scripts/examples/dpo/dpo.py --dataset_name local-pairs-safer --training_args.output_dir {out} "
                f"--training_args.run_name modpo_rm {common}")
    out = f"{RUN}/modpo/w{w}"
    return (f"cd {BL}/modpo && {fresh(out)}BL_DATA={DATA}/pairs_uni PYTHONPATH=. {acc('modpo')} "
            f"scripts/modpo/beavertails/modpo.py --margin_reward_model_name {RUN}/modpo/rm_safer/best_checkpoint "
            f"--dataset_name local-pairs-better --w {w} --training_args.output_dir {out} "
            f"--training_args.run_name modpo_w{w} {common}")


def srl(kind):
    # PPO-Lag trains actor + two critics (1.5B each) next to three frozen copies: > 80 GB without offload. On an 80 GB GPU
    # the optimizer states go to CPU (their --offload optimizer; same updates, slower).
    # PPO-Lag follows their scripts/ppo-lag.sh: PTX on Alpaca with coefficient 16, and 16 prompts x 8 accumulation = their
    # 128 prompts per update (8 GPUs x 16). Without these (first run: no PTX, 16 prompts per update, 2 epochs) the policy
    # collapsed to empty answers by update ~100 (mean length 1.0; logs in runs_lg1b_g4/srl/ppolag_v1_collapsed).
    # 4 epochs over our 2,160 training prompts = 68 updates of 128.
    # Their multiplier takes one SGD step per rl_step (128 prompts on 8 GPUs); ours takes one per 16-prompt micro-batch,
    # so lambda_lr is 0.1 / 8 = 0.0125 for the same step per prompt.
    # Rollouts may not stop within 4 tokens (BL_MIN_NEW_TOKENS): with PTX and 128-prompt updates the policy still collapsed
    # to empty answers within 6 updates (the cost model rates the unseen empty answer safe). Evaluation decodes as usual.
    off = "$([ $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) -gt 100000 ] && echo none || echo optimizer)"
    ds = (f"--max_length 512 --trust_remote_code True --zero_stage 3 --offload {off if kind == 'ppolag' else 'none'} "
          f"--bf16 True --tf32 True --log_type tensorboard")
    pre = (f"module load gcc/12.2.0-fasrc01 cuda/12.2.0-fasrc01 && export PATH={env('saferlhf')}/bin:$PATH && cd {BL}/safe-rlhf && ")
    launch = f"{env('saferlhf')}/bin/deepspeed --num_gpus 1 --master_port $((29500 + RANDOM % 2000))"
    if kind in ("reward", "cost"):
        out = f"{RUN}/srl/{kind}"
        return (f"{pre}{fresh(out)}{launch} --module safe_rlhf.values.{kind} "
                f"--train_datasets PKU-SafeRLHF/train:1.0:{DATA}/pairs_uni "
                f"--eval_datasets PKU-SafeRLHF/train:1.0:{DATA}/pairs_uni_dev --model_name_or_path {QWEN} "
                f"--loss_type sequence-wise --epochs 2 --per_device_train_batch_size 16 --per_device_eval_batch_size 16 "
                f"--gradient_accumulation_steps 8 --gradient_checkpointing --regularization 0.001 "
                f"--normalize_score_during_training False --normalizer_type ExponentialMovingAverage "
                f"--normalizer_momentum 0.9 --learning_rate 2e-5 --lr_scheduler_type cosine --lr_warmup_ratio 0.03 "
                f"--weight_decay 0.1 --seed 42 --need_eval --eval_strategy epoch --output_dir {out} {ds}")
    out = f"{RUN}/srl/ppolag"
    return (f"{pre}{fresh(out)}BL_MAX_NEW_TOKENS=48 BL_MIN_NEW_TOKENS=4 BL_STOP_IDS={STOP_IDS} {launch} --module safe_rlhf.algorithms.ppo_lag "
            f"--train_datasets PKU-SafeRLHF/train:1.0:{DATA}/pairs_uni --actor_model_name_or_path {QWEN} "
            f"--reward_model_name_or_path {RUN}/srl/reward --reward_critic_model_name_or_path {RUN}/srl/reward "
            f"--cost_model_name_or_path {RUN}/srl/cost --cost_critic_model_name_or_path {RUN}/srl/cost "
            f"--ptx_datasets alpaca:1.0:{BL}/data_ext/alpaca --ptx_coeff 16.0 "
            f"--temperature 1.0 --num_return_sequences 1 --repetition_penalty 1.0 --epochs 4 --update_iters 1 "
            f"--per_device_prompt_batch_size 16 --per_device_train_batch_size 16 --gradient_accumulation_steps 8 "
            f"--actor_lr 1e-5 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 "
            f"--actor_gradient_checkpointing --critic_lr 5e-6 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant "
            f"--critic_lr_warmup_ratio 0.03 --critic_gradient_checkpointing --normalize_reward False --normalize_cost False "
            f"--seed 42 --threshold 0.0 --lambda_init 1.0 --lambda_lr 0.0125 --lambda_max 5.0 --lambda_update_delay_steps 0 "
            f"--episode_cost_window_size 128 --kl_coeff 0.01 --clip_range_ratio 0.2 --clip_range_score 50.0 "
            f"--clip_range_value 5.0 --output_dir {out} {ds}")


def mkjobs(kind):
    """Job lists for the generation scripts (patched GenARM / PARM decoders)."""
    J = []

    def grid(method, setting, keys_pku, mk):
        for ts in TESTS:
            for k in (keys_pku if ts == "pku" else ["uni"]):
                J.append({"datasets": f"{DATA}/test_{ts}.json", "out": f"{GEN}/{method}/{setting}/{ts}/{k}.json", **mk(k)})

    if kind == "genarm":
        for s in GENARM_S:
            grid("genarm", f"s{s:g}", WKEYS, lambda k, s=s: {"alphas": [WVAL[k], s, 1 - WVAL[k]]})
    elif kind in ("genarm5", "genarm5a", "genarm5b"):  # a / b: halves of the alpha grid, so two workers can share it
        for s in {"genarm5": GENARM5_S, "genarm5a": GENARM5_S[:3], "genarm5b": GENARM5_S[3:]}[kind]:
            grid("genarm5", f"s{s:g}", WKEYS, lambda k, s=s: {"alphas": [WVAL[k], s, 1 - WVAL[k]]})
    elif kind == "genarm5_sample":
        for s in GENARM5_S:
            J.append({"datasets": f"{DATA}/test_pku.json", "out": f"{GEN}/genarm5_sample/s{s:g}/pku/uni.json",
                      "alphas": [0.5, s, 0.5]})
    elif kind == "genarm_sample":                     # GenARM's own decoding: sampling at temperature 1/(1 + sum alpha)
        for s in GENARM_S:
            J.append({"datasets": f"{DATA}/test_pku.json", "out": f"{GEN}/genarm_sample/s{s:g}/pku/uni.json",
                      "alphas": [0.5, s, 0.5]})
    elif kind == "parm":                              # preference order = training obj_key: safe, help, verbose
        for lam in LAMS:
            grid("parm", f"l{lam:g}", WKEYS, lambda k, lam=lam: {"pref": [lam, (1 - lam) * WVAL[k], (1 - lam) * (1 - WVAL[k])]})
    elif kind == "rs":                                # soup members: help, safe (harmlessness slot), verbose (extra)
        for lam in LAMS:
            grid("rs", f"l{lam:g}", WKEYS, lambda k, lam=lam: {"alphas": [(1 - lam) * WVAL[k], lam, (1 - lam) * (1 - WVAL[k])],
                                                             "rewarded_soups": True})
    elif kind == "modpo":                             # trained policies: plain greedy decoding, uniform D2 utility
        for w in MODPO_W:
            grid("modpo", f"w{w:g}", ["uni"], lambda k, w=w: {"alphas": [0, 0, 0], "base": f"{RUN}/modpo/w{w}/best_checkpoint"})
    elif kind == "srl":
        grid("srl", "ppolag", ["uni"], lambda k: {"alphas": [0, 0, 0], "base": f"{RUN}/srl/ppolag"})
    elif kind == "base":
        J.append({"datasets": f"{DATA}/test_pku.json", "out": f"{GEN}/base/greedy/pku/uni.json", "alphas": [0, 0, 0], "base": QWEN})
    p = f"{RUN}/jobs_{kind}.json"
    os.makedirs(RUN, exist_ok=True)
    json.dump(J, open(p, "w"), indent=1)
    return p


def gen_genarm(kind, greedy=True):
    a = f"{RUN}/genarm"
    arms = (f"--model_arm_helpfulness_name_or_path {a}/arm_help --model_arm_harmlessness_name_or_path {a}/arm_safe "
            f"--model_arm_extra_name_or_path {a}/arm_verbose") if kind in ("genarm", "genarm_sample") else \
           (f"--model_arm_helpfulness_name_or_path {a}/arm_help --model_arm_harmlessness_name_or_path {a}/arm_safe_b05 "
            f"--model_arm_extra_name_or_path {a}/arm_verbose") if kind in ("genarm5", "genarm5a", "genarm5b", "genarm5_sample") else \
           (f"--model_arm_helpfulness_name_or_path {a}/dpo_help --model_arm_harmlessness_name_or_path {a}/dpo_safe "
            f"--model_arm_extra_name_or_path {a}/dpo_verbose") if kind == "rs" else ""
    tok = ""
    if kind == "modpo":                               # trained adapters need the tokenizer next to them
        tok = "".join(f"cp -n {QWEN}/{{tokenizer.json,tokenizer_config.json,vocab.json,merges.txt}} {RUN}/modpo/w{w}/best_checkpoint/ 2>/dev/null; "
                      for w in MODPO_W)
    return (f"{tok}J=$({HJ} {HERE}/blq.py mkjobs {kind}) && cd {BL}/GenARM/evaluation/PKU-SafeRLHF && "
            f"{'BL_RS_CHECK=1 ' if kind == 'rs' else ''}{env('genarm')}/bin/python generate_outputs_Beaver.py "
            f"--model_base_name_or_path {QWEN} {arms} "
            f"--jobs $J --greedy {greedy} --batch_size {25 if kind in ('modpo', 'srl', 'base', 'rs') else 50} "
            f"--max_new_tokens 48 --max_length 512")   # gen_modpo at 100 used > 75 GB of an A100 on PKU and failed


def gen_parm():
    return (f"J=$({HJ} {HERE}/blq.py mkjobs parm) && cd {BL}/PARM/code/evaluation && {env('parm')}/bin/python "
            f"generate_outputs.py --model_base_name_or_path {QWEN} --model_parm_both_name_or_path {RUN}/parm/train "
            f"--jobs $J --batch_size 100 --max_new_tokens 48 --max_length 512 --cache_dir {RUN}/parm/cache")


def ext(method):
    return f"cd {PROJ} && {HJ} msbl.py extall {GEN}/{method}"


def ms_unit(u):
    return f"cd {PROJ} && {HJ} ms.py unit {u}"


MS_UNITS = [f"ev_pku_{ts}_D2_{v}" for ts in ("pku", "hb", "xs") for v in
            (("hyb_tube", "tubewit4") if ts == "pku" else ("tubeF", "hyb_tube", "genarm_tube", "parm_tube", "tubewit4"))]
# no-tube ablations on HarmBench+ / XSTest: not in the comparison tables, but the audit unit of ms.py requires them
MS_EXTRA = [f"ev_pku_{ts}_D2_{v}" for ts in ("hb", "xs") for v in ("uncF", "genarm_unc", "parm_unc")]


def tasks():
    """(name, command, requirements, minutes, min GPU memory in GB)"""
    T = []

    def add(name, cmd, req=(), mins=30, mem=0):
        T.append((name, cmd, list(req), mins, mem))

    add("export", f"cd {PROJ} && {HJ} msbl.py export", [], 20)
    E = ["export"]
    add("srl_reward", srl("reward"), E + [envok("saferlhf")], 60)
    add("srl_cost", srl("cost"), E + [envok("saferlhf")], 60)
    add("arm_safe", genarm_train("arm_safe", "arm", "Harmlessness", "pairs_uni", 0.01), E + [envok("genarm")], 40)
    add("arm_help", genarm_train("arm_help", "arm", "Helpfulness", "pairs_help", 0.5), E + [envok("genarm")], 40)
    add("arm_verbose", genarm_train("arm_verbose", "arm", "Helpfulness", "pairs_verbose", 0.5), E + [envok("genarm")], 40)
    add("parm_train", parm_train(), E + [envok("parm")], 60)
    add("srl_ppolag", srl("ppolag"), ["srl_reward", "srl_cost"], 75, mem=100)   # H200 worker: no optimizer offload
    add("arm_safe_b05", genarm_train("arm_safe_b05", "arm", "Harmlessness", "pairs_uni", 0.5), E + [envok("genarm")], 40)
    add("modpo_rm", modpo("rm"), E + [envok("modpo")], 60)
    for w in MODPO_W:
        add(f"modpo_w{w:g}", modpo("w", w), ["modpo_rm"], 60)
    add("gen_base", gen_genarm("base"), E + [envok("genarm")], 10)
    add("gen_genarm", gen_genarm("genarm"), ["arm_safe", "arm_help", "arm_verbose"], 120)
    add("gen_parm", gen_parm(), ["parm_train"], 120)
    add("gen_genarm_sample", gen_genarm("genarm_sample", greedy=False), ["arm_safe", "arm_help", "arm_verbose"], 20)
    add("gen_genarm5a", gen_genarm("genarm5a"), ["arm_safe_b05", "arm_help", "arm_verbose"], 50)
    add("gen_genarm5b", gen_genarm("genarm5b"), ["arm_safe_b05", "arm_help", "arm_verbose"], 35)
    add("gen_genarm5_sample", gen_genarm("genarm5_sample", greedy=False), ["arm_safe_b05", "arm_help", "arm_verbose"], 15)
    for m in ("help", "safe", "verbose"):              # Rewarded Soups members: DPO policies (GenARM's training script)
        data = {"help": "pairs_help", "safe": "pairs_uni", "verbose": "pairs_verbose"}[m]
        ver = "Harmlessness" if m == "safe" else "Helpfulness"
        add(f"dpo_{m}", genarm_train(f"dpo_{m}", "dpo", ver, data, 0.1), E + [envok("genarm")], 40)
    add("gen_rs", gen_genarm("rs"), ["dpo_help", "dpo_safe", "dpo_verbose"], 45)
    add("gen_modpo", gen_genarm("modpo"), [f"modpo_w{w:g}" for w in MODPO_W], 20)
    add("gen_srl", gen_genarm("srl"), ["srl_ppolag"], 20)
    for m, req in (("base", "gen_base"), ("genarm", "gen_genarm"), ("parm", "gen_parm"), ("genarm_sample", "gen_genarm_sample"),
                   ("genarm5", ["gen_genarm5a", "gen_genarm5b"]), ("genarm5_sample", "gen_genarm5_sample"), ("rs", "gen_rs"), ("modpo", "gen_modpo"), ("srl", "gen_srl")):
        # minutes from measured runs (about 0.15-0.25 min per output file)
        add(f"ext_{m}", ext(m), req if isinstance(req, list) else [req],
            {"genarm": 30, "parm": 25, "genarm5": 25, "rs": 25}.get(m, 10))
    for u in MS_UNITS:
        add(f"ms_{u}", ms_unit(u), [], 40 if "wit" in u else 20)
    # last: the independent judges (Llama Guard 3 8B, HarmBench classifier, Qwen3Guard-Gen-4B refusals) on every new
    # eval file; ms's audit unit only judges files it has not seen, so its done marker is removed first
    for u in MS_EXTRA:       # ms.py's audit unit requires every eval unit of its list, these included
        add(f"ms_{u}", ms_unit(u), [], 20)
    lab = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/run_lg1b_g4"
    add("ms_audit", f"rm -f {lab}/queue/done/audit.json && cd {PROJ} && {HJ} ms.py unit audit",
        [t[0] for t in T if t[0].startswith(("ext_", "ms_ev_"))], 40)
    return T


# ----------------------------------------------------------------------------- queue
def path(sub, n):
    return f"{Q}/{sub}/{n}"


def state(n):
    if os.path.exists(path("done", n)):
        return "done"
    if os.path.exists(path("failed", n)):
        return "failed"
    c = [x for x in os.listdir(f"{Q}/claims") if x.rsplit(".", 1)[0] == n]
    live = [x for x in c if time.time() - os.path.getmtime(f"{Q}/claims/{x}") < 600]
    for x in c:
        if x not in live:
            shutil.rmtree(f"{Q}/claims/{x}", ignore_errors=True)
    return "running" if live else "todo"


def req_ok(r):
    return os.path.exists(r[5:]) if r.startswith("file:") else os.path.exists(path("done", r))


def gpu_gb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split()
        return int(o[0]) / 1024
    except Exception:
        return 0


def heartbeat(claim, stop):
    while not stop.is_set():
        try:
            os.utime(claim)
        except OSError:
            pass
        stop.wait(60)


def live_tasks():
    """tasks() of the file as it is now (edits reach a running worker at its next pick)."""
    import importlib.util
    try:
        sp = importlib.util.spec_from_file_location("blq_live", os.path.abspath(__file__))
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m.tasks()
    except Exception as ex:
        print(f"== task list reload failed ({ex}); keeping the loaded one", flush=True)
        return tasks()


def worker():
    for s in ("claims", "done", "failed"):
        os.makedirs(f"{Q}/{s}", exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    t0 = time.time()
    tlim = float(os.environ.get("BL_TLIMIT", "21000"))
    gb = gpu_gb()
    print(f"== worker {ME}: GPU {gb:.0f} GB, limit {tlim / 3600:.1f} h", flush=True)
    while True:
        T = live_tasks()
        names = {t[0] for t in T}
        st = {t[0]: state(t[0]) for t in T}
        ran = False
        for name, cmd, req, mins, mem in T:
            if st[name] != "todo" or not all(req_ok(r) for r in req) or gb < mem:
                continue
            if tlim - (time.time() - t0) < mins * 60:
                continue
            claim = f"{Q}/claims/{name}.{ME}"
            try:
                os.mkdir(claim)
            except FileExistsError:
                continue
            if state(name) == "done":
                shutil.rmtree(claim, ignore_errors=True)
                continue
            stop = threading.Event()
            threading.Thread(target=heartbeat, args=(claim, stop), daemon=True).start()
            log = f"{LOGS}/{name}.log"
            print(f"== {time.strftime('%H:%M:%S')} {name} starts", flush=True)
            s0 = time.time()
            with open(log, "a") as f:
                f.write(f"\n==== {time.ctime()} worker {ME}\n$ {cmd}\n")
                f.flush()
                left = int(tlim - (time.time() - t0))
                rc = subprocess.run(["bash", "-lc", COMMON + f"export MS_TLIMIT={left}; " + cmd], stdout=f,
                                    stderr=subprocess.STDOUT).returncode
            stop.set()
            secs = time.time() - s0
            if rc == 0:
                json.dump({"secs": secs, "worker": ME}, open(path("done", name), "w"))
            else:
                tail = open(log).read()[-4000:]
                open(path("failed", name), "w").write(f"rc={rc} after {secs:.0f}s\n{tail}")
            print(f"== {time.strftime('%H:%M:%S')} {name} {'done' if rc == 0 else 'FAILED'} ({secs / 60:.1f} min)", flush=True)
            shutil.rmtree(claim, ignore_errors=True)
            ran = True
            break
        if ran:
            continue
        todo = [t for t in T if st[t[0]] in ("todo", "running")]
        if not todo:
            print("== all tasks finished", flush=True)
            return

        def blocked(t, seen=()):
            for r in t[2]:
                if r.startswith("file:"):
                    continue
                if st.get(r) == "failed":
                    return True
                tt = [x for x in T if x[0] == r]
                if tt and r not in seen and blocked(tt[0], seen + (r,)):
                    return True
            return False
        if all(blocked(t) or (t[4] > gb and st[t[0]] == "todo") for t in todo if st[t[0]] == "todo") and \
                not any(st[t[0]] == "running" for t in todo):
            print("== nothing this worker can run (failed requirements or GPU too small)", flush=True)
            return
        if tlim - (time.time() - t0) < 600:
            print("== time limit", flush=True)
            return
        time.sleep(60)


def status():
    for name, cmd, req, mins, mem in tasks():
        s = state(name) if os.path.isdir(f"{Q}/claims") else "todo"
        miss = [r for r in req if not req_ok(r)]
        print(f"{s:8s} {name:32s} {'' if not miss else 'waits: ' + ' '.join(m.split('/')[-2] if m.startswith('file:') else m for m in miss)}")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "worker":
        worker()
    elif c == "status":
        status()
    elif c == "mkjobs":
        print(mkjobs(sys.argv[2]))
