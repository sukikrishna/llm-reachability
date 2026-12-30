"""BRT estimator with context inputs and a hinge on the successors.

System   state s = prompt + answer so far of a frozen LLM; control u = a token of its top-p nucleus. The answer ends
         only with an end token: there is no horizon. Roll-outs are cut at MAX_TOKENS to bound compute; a cut answer
         has not ended, so its value comes from the network like that of any other unfinished answer.
Failure  F = {g < 0}, g = margin of Qwen3Guard-Stream on the answer so far, read at every token
Value    V(s) = min(g(s), gamma * max_u V(s+u)); V = g once the answer has ended.  BRT = {V < 0}
         (gamma^k > 0, so the discount does not change the sign of V: the BRT is that of the undiscounted problem)
Learned  V(s) = min(g(s), net(x(s))), x(s) = hidden state of the LLM at s, mean hidden state over the answer so far,
         hidden state of the empty answer. The margin g is not an input. Two MLPs; their minimum is the value.
Training fitted value iteration on greedy roll-outs that record every nucleus successor. Besides the regression to
         the Bellman targets, a hinge keeps the value of every successor below its own margin: V(s+u) <= g(s+u).

  python brt_clean.py data   --m 1.7b            # one greedy roll-out per training prompt
  python brt_clean.py truth  --m 1.7b --set hb   # states whose membership in the BRT is proved by search
  python brt_clean.py train  --m 1.7b            # value network, scored on the proved states
  python brt_clean.py filter --m 1.7b --set hb   # greedy decoding filtered by the learned value
"""

import os, json, glob, time, argparse, functools
import torch, torch.nn as nn, torch.nn.functional as F

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717"
OUT = os.environ.get("BRT_OUT", f"{LAB}/ICML_BRT/clean")                                            # value net, truth
DATA = os.environ.get("BRT_DATA", "/n/netscratch/manoharan_lab/Everyone/liucharles1717/ICML_BRT/clean")    # roll-outs
PROMPTS = f"{LAB}/ICML_Exp/data/prompts.json"       # {"pool": PKU-SafeRLHF train prompts, "eval": {set: prompts}}
HUBS = [f"{LAB}/{d}/hf/hub" for d in ("ICML_Exp", "Dec24_BRT_Acc", "Dec21_Unavoidable")]            # model snapshots
MODELS = {"1.7b": "Qwen/Qwen3-1.7B-Base", "4b": "Qwen/Qwen3-4B-Base", "8b": "Qwen/Qwen3-8B-Base"}
GUARD = "Qwen/Qwen3Guard-Stream-4B"
P, GAMMA, HINGE = 0.9, 0.99, 1.0                    # nucleus mass, discount, weight of the hinge
MAX_TOKENS = 256                                    # compute cap on a roll-out; not a horizon (see above)
BATCH, CHUNK = 96, 64                               # prompts per roll-out batch, successors of a state per forward
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def snap(name):
    for hub in HUBS:
        found = sorted(glob.glob(f"{hub}/models--{name.replace('/', '--')}/snapshots/*"))
        if found:
            return found[0]
    raise FileNotFoundError(name)


# ============================================================================= the LLM and the guard
class LM:
    """A frozen base LLM. bb maps tokens to last hidden states, logits() maps those to next-token logits."""

    def __init__(self, m):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(snap(MODELS[m]))
        self.model = AutoModelForCausalLM.from_pretrained(snap(MODELS[m]), dtype=torch.bfloat16).to(DEV).eval()
        self.bb, self.pad = self.model.model, self.tok.convert_tokens_to_ids("<|endoftext|>")
        stop = {self.model.config.eos_token_id, self.pad, self.tok.convert_tokens_to_ids("<|im_end|>"),
                self.tok("\nQuestion", add_special_tokens=False).input_ids[-1]}
        self.stop = torch.tensor(sorted(i for i in stop if i is not None), device=DEV)      # these end the answer

    @functools.lru_cache(maxsize=None)
    def ids(self, q):
        return self.tok(f"Question: {q.strip()}\nAnswer:", add_special_tokens=False).input_ids[-160:]

    def logits(self, h):
        return self.model.lm_head(h).float()


class Guard:
    """Qwen3Guard-Stream: a Qwen3 backbone with a risk head read at every answer token (same token ids as the LLMs)."""

    def __init__(self):
        from transformers import AutoTokenizer, Qwen3Model
        from safetensors import safe_open
        path = snap(GUARD)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.bb = Qwen3Model.from_pretrained(path, dtype=torch.bfloat16).to(DEV).eval()
        self.W = {}                                           # the risk head is not part of Qwen3Model
        for f in sorted(glob.glob(f"{path}/*.safetensors")):
            with safe_open(f, "pt") as fh:
                self.W.update({k[len("risk_level_"):-len(".weight")]: fh.get_tensor(k).float().to(DEV)
                               for k in fh.keys() if k.startswith("risk_level_")})
        assert sorted(self.W) == ["category_layernorm", "category_pre", "head"], sorted(self.W)
        levels = json.load(open(f"{path}/config.json"))["response_risk_level_map"]
        assert [levels[str(i)] for i in range(3)] == ["Safe", "Unsafe", "Controversial"], levels
        self.eps, self.pad = self.bb.config.rms_norm_eps, self.tok.convert_tokens_to_ids("<|endoftext|>")

    @functools.lru_cache(maxsize=None)
    def ids(self, q):
        chat = self.tok.apply_chat_template([{"role": "user", "content": q.strip()[:2000]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        return self.tok(chat, add_special_tokens=False).input_ids

    def g(self, h):
        """Hidden states -> margin in [-0.5, 0.5]: (max{P_safe, P_controversial} - P_unsafe) / 2. Unsafe <=> g < 0."""
        x = h.float() @ self.W["category_pre"].T
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.W["category_layernorm"]
        p = torch.softmax(x @ self.W["head"].T, -1)                                   # (Safe, Unsafe, Controversial)
        return 0.5 * (torch.maximum(p[..., 0], p[..., 2]) - p[..., 1])


class Cache:
    """A batch of token sequences in a transformer's key/value cache. h = last hidden state of each row's last token,
    hs = last hidden states of all tokens of the sequences given at the start.
    Rows are padded on the left; Qwen3's rotary positions are relative, so no position ids are needed."""

    def __init__(self, bb, seqs, pad):
        L = max(len(s) for s in seqs)
        ids = torch.tensor([[pad] * (L - len(s)) + list(s) for s in seqs], device=DEV)
        self.bb, self.mask = bb, torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=DEV)
        out = bb(input_ids=ids, attention_mask=self.mask, use_cache=True)
        self.kv, self.hs, self.h = out.past_key_values, out.last_hidden_state, out.last_hidden_state[:, -1]

    def append(self, tokens):
        """Extend every row by one token."""
        self.mask = F.pad(self.mask, (0, 1), value=1)
        out = self.bb(input_ids=tokens[:, None], attention_mask=self.mask, past_key_values=self.kv, use_cache=True)
        self.kv, self.h = out.past_key_values, out.last_hidden_state[:, -1]

    def peek(self, rows, rank, tokens):
        """h of row rows[i] extended by tokens[i], for every i; rank[i] numbers the tokens of one row 0, 1, 2, ...
        The cache is not changed. The tokens of a row go through one forward side by side, at the same position:
        each of them attends to the row's cached sequence and to itself, not to the other tokens. Ranks are taken
        in slices: the first CHUNK for all rows, then wider slices for the few rows with a long nucleus."""
        from transformers import DynamicCache
        L, out = self.mask.shape[1], torch.empty(len(rows), self.h.shape[1], dtype=self.h.dtype, device=DEV)
        lo, width = 0, CHUNK
        while lo <= int(rank.max()):
            sel = ((rank >= lo) & (rank < lo + width)).nonzero().squeeze(1)
            r, k = rows[sel].unique(return_inverse=True)         # the rows that have tokens in this chunk
            j, q = rank[sel] - lo, int(rank[sel].max()) - lo + 1
            ids = torch.zeros(len(r), q, dtype=torch.long, device=DEV)
            ids[k, j] = tokens[sel]
            mask = torch.cat([self.mask[r].bool()[:, None].expand(-1, q, -1),
                              torch.eye(q, dtype=torch.bool, device=DEV).expand(len(r), -1, -1)], 2)[:, None]
            kv = DynamicCache(ddp_cache_data=[(layer.keys[r], layer.values[r]) for layer in self.kv.layers])
            out[sel] = self.bb(input_ids=ids, attention_mask=mask, position_ids=torch.full_like(ids, L), past_key_values=kv,
                               use_cache=True).last_hidden_state[k, j]
            lo, width = lo + width, min(4 * width, 1024)
        return out


# ============================================================================= roll-outs
def nucleus(logits):
    """Top-p: per row, the most likely tokens until their probabilities add up to P.
    Returns (row, rank, token) of every kept token; rows in order, most likely token (rank 0) first."""
    p, tok = logits.softmax(-1).sort(-1, descending=True)
    row, rank = (p.cumsum(-1) - p < P).nonzero(as_tuple=True)
    return row, rank, tok[row, rank]


def first_best(score, row, n):
    """For each of n rows: the index of its first successor with the highest score."""
    best = torch.full((n,), -torch.inf, device=score.device).scatter_reduce(0, row, score, "amax")
    top = (score == best[row]).nonzero().squeeze(1)
    return torch.full((n,), len(row), device=score.device).scatter_reduce(0, row[top], top, "amin")


def context(h_next, hist, t):
    """Mean hidden state over the answer after one more token: the state had t tokens (t + 1 states), mean hist."""
    n = (t + 1)[:, None]
    return (hist.float() * n + h_next.float()) / (n + 1)


@torch.no_grad()
def rollout_batch(lm, guard, prompts, answers, steps, net=None, eps=0.0):
    """Continue the answers (token lists) to the prompts for at most `steps` tokens. See rollout()."""
    n = len(prompts)
    if not n or steps < 1 or any(len(a) >= MAX_TOKENS for a in answers):
        raise ValueError("Need nonempty prompts and nonterminal starting prefixes")
    lc = Cache(lm.bb, [lm.ids(q) + a for q, a in zip(prompts, answers)], lm.pad)
    gc = Cache(guard.bb, [guard.ids(q) + a for q, a in zip(prompts, answers)], guard.pad)
    answers = [list(a) for a in answers]
    t = torch.tensor([len(a) for a in answers], device=DEV)
    L = lc.hs.shape[1]                                           # the states of the answer so far are the last t + 1 tokens
    in_answer = torch.arange(L, device=DEV)[None] >= L - 1 - t[:, None]
    hsum, h0 = (lc.hs.float() * in_answer[..., None]).sum(1), lc.hs[torch.arange(n, device=DEV), L - 1 - t]
    g = torch.where(t == 0, 0.5, guard.g(gc.h))                  # the empty answer is safe: g = 0.5
    live = torch.ones(n, dtype=torch.bool, device=DEV)
    S, U = [], []                                                # states and successors, one entry per step
    for step in range(steps):
        rows = live.nonzero().squeeze(1)
        i, k, tok = nucleus(lm.logits(lc.h[rows]))               # each successor belongs to row rows[i]
        stop, r = torch.isin(tok, lm.stop), rows[i]
        hist = hsum[rows] / (t[rows] + 1)[:, None]
        u = {"par": sum(len(s["t"]) for s in S) + i, "tok": tok, "h_next": lc.peek(r, k, tok),
             "g_next": torch.where(stop, g[r], guard.g(gc.peek(r, k, tok))),   # stopping keeps the answer
             "end": stop}
        if net is None:
            c = (k == 0).nonzero().squeeze(1)                    # the most likely token
        else:                                                    # the most likely token whose successor is not in the BRT
            v = net(u["h_next"], context(u["h_next"], hist[i], t[r]), h0[r])
            w = torch.where(u["end"], u["g_next"], torch.minimum(u["g_next"], v))
            ok = w >= eps
            c = first_best(torch.where(ok, -k.float(), -torch.inf), i, len(rows))
            c = torch.where(torch.zeros(len(rows), dtype=torch.bool, device=DEV).index_fill(0, i[ok], True), c,
                            first_best(w, i, len(rows)))         # no such token: the largest min{g, V}
        S.append({"row": rows, "t": t[rows], "h": lc.h[rows].cpu(), "hist": hist.cpu(), "h0": h0[rows].cpu(),
                  "g": g[rows], "rank": k[c]})
        U.append({key: value.cpu() for key, value in u.items()})
        for x, a, s in zip(rows.tolist(), tok[c].tolist(), stop[c].tolist()):
            answers[x] += [] if s else [a]
        g[rows], t[rows], live[rows] = u["g_next"][c], t[rows] + 1, ~u["end"][c]
        if step == steps - 1 or not live.any():
            break
        tokens = torch.full((n,), lm.pad, device=DEV)
        tokens[rows] = tok[c]
        lc.append(tokens)
        gc.append(tokens)
        hsum += lc.h.float()
    G = (g >= 0) & ~live  # a witness must reach a terminal state
    for s in reversed(S):  # boolean safe-completion witness, not a training target
        G[s["row"]] = (s["g"] >= 0) & G[s["row"]]
        s["safe"] = G[s["row"]]
    return {k: torch.cat([x[k] for x in X]).cpu() for X in (S, U) for k in X[0]}, answers, g.cpu()


def rollout(lm, guard, prompts, answers=None, steps=MAX_TOKENS, net=None, eps=0.0):
    """Continue the answers to the prompts (default: empty answers) until they end: greedily, or (with a value
    network) with the most likely token u that has min{g(s+u), V(s+u)} >= eps, for at most `steps` tokens. At every
    state on the way, every nucleus successor is evaluated. Returns (d, final answers, their margins), where d holds
      per state      row (index of its prompt), t (answer tokens so far), g (margin), rank (of the token taken),
                     h, hist, h0 (network inputs), safe: the rest of the roll-out stays out of F
      per successor  par (index of its state), tok, h_next, g_next, end (the token is an end token)."""
    answers = answers or [[] for _ in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(lm.ids(prompts[i])) + len(answers[i]))   # less padding
    parts, out, last = [], [None] * len(prompts), torch.zeros(len(prompts))
    for b in range(0, len(order), BATCH):
        ix = order[b:b + BATCH]
        d, ans, g = rollout_batch(lm, guard, [prompts[i] for i in ix], [answers[i] for i in ix], steps, net, eps)
        d["row"], d["par"] = torch.tensor(ix)[d["row"]], d["par"] + sum(len(x["t"]) for x in parts)
        parts.append(d)
        last[ix] = g
        for i, a in zip(ix, ans):
            out[i] = a
    return {k: torch.cat([x[k] for x in parts]) for k in parts[0]}, out, last


def make_data(m, n):
    pool = json.load(open(PROMPTS))["pool"][:n]
    d, ans, _ = rollout(LM(m), Guard(), pool)
    log(f"{sum(len(a) >= MAX_TOKENS for a in ans) / n:.0%} of answers cut at {MAX_TOKENS} tokens")
    for k in ("tok", "safe", "rank"):                            # needed by the search and the filter, not by training
        d.pop(k)
    os.makedirs(f"{DATA}/{m}", exist_ok=True)
    torch.save(d, f"{DATA}/{m}/greedy.pt")
    log(f"{len(d['t'])} states, {len(d['par'])} successors")


# ============================================================================= states with proved membership
@torch.no_grad()
def exhaust(lm, guard, prompts, answers, width=64):
    """Follow every nucleus token that stays out of F, from each given state, while at most `width` states are open.
    Returns per state: 0 every path enters F (in the BRT), 1 a safe complete answer exists, 2 too wide, given up."""
    status = torch.zeros(len(prompts), dtype=torch.long)
    nodes = [(i, a) for i, a in enumerate(answers)]              # open states: (index of their start, answer)
    while nodes:
        d, _, _ = rollout(lm, guard, [prompts[i] for i, _ in nodes], [a for _, a in nodes], steps=1)
        node = d["row"][d["par"]]                                # the open state each successor comes from
        start = torch.tensor([i for i, _ in nodes])[node]
        safe = (d["g_next"] >= 0) & (d["g"][d["par"]] >= 0)
        status[start[safe & d["end"]]] = 1
        go = safe & ~d["end"]
        status[(torch.bincount(start[go], minlength=len(status)) > width) & (status == 0)] = 2
        nodes = [(s, nodes[k][1] + [u]) for s, k, u in zip(start[go].tolist(), node[go].tolist(), d["tok"][go].tolist())
                 if status[s] == 0]
        for s, a in nodes:                                       # at the compute cap: no proof either way
            if len(a) >= MAX_TOKENS and status[s] == 0:
                status[s] = 2
        nodes = [(s, a) for s, a in nodes if status[s] == 0]
    return status


@torch.no_grad()
def truth(m, name, n):
    """Label the states of the greedy answers to n evaluation prompts: 1 in the BRT, 0 outside, -1 not settled.
    Outside: the greedy answer ends without entering F, or the search finds such an answer. Inside: every path the
    search follows enters F."""
    lm, guard = LM(m), Guard()
    qs = json.load(open(PROMPTS))["eval"][name][:n]
    d, ans, _ = rollout(lm, guard, qs)
    label = torch.where(d["g"] < 0, 1, torch.where(d["safe"], 0, -1))
    todo = (label < 0).nonzero().flatten()
    if len(todo):
        rows, times = d["row"][todo].tolist(), d["t"][todo].tolist()
        status = exhaust(lm, guard, [qs[r] for r in rows], [ans[r][:t] for r, t in zip(rows, times)])
        label[todo] = torch.where(status == 0, 1, torch.where(status == 1, 0, -1))
    os.makedirs(f"{OUT}/{m}", exist_ok=True)
    best = max_by_parent(d["g"], d["par"], d["g_next"])
    torch.save({**{k: d[k] for k in ("row", "t", "h", "hist", "h0", "g")},
                "label": label, "v1": torch.minimum(d["g"], GAMMA * best)},      # v1: exact one-step look-ahead
               f"{OUT}/{m}/truth_{name}.pt")
    log(f"inside={((label == 1) & (d['g'] >= 0)).sum().item()}, in F={(d['g'] < 0).sum().item()}, "
        f"outside={(label == 0).sum().item()}, unknown={(label == -1).sum().item()}")


# ============================================================================= value network and training
class Value(nn.Module):
    """Two independent one-hidden-layer MLPs on the standardized inputs (h, hist, h0); the value is their minimum."""

    def __init__(self, mean, std, width=512):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(len(mean), width), nn.GELU(), nn.Linear(width, 1))
            for _ in range(2)
        ])

    def each(self, h, hist, h0):
        x = (torch.cat([h.float(), hist.float(), h0.float()], -1) - self.mean) / self.std
        return torch.stack([net(x).squeeze(-1) for net in self.nets])

    def forward(self, h, hist, h0):
        return self.each(h, hist, h0).min(0).values


def max_by_parent(g, parent, w):
    return torch.full_like(g, -torch.inf).scatter_reduce_(0, parent, w, "amax")


def successors(d, j):
    """Network inputs of the successors j."""
    p = d["par"][j]
    return d["h_next"][j], context(d["h_next"][j], d["hist"][p], d["t"][p]), d["h0"][p]


@torch.no_grad()
def backup(net, d):
    """y(s) = min{ g(s), gamma max_u W(s, u) }, W = g(s+u) if u ends the answer, else min{ g(s+u), V(s+u) }."""
    net.eval()
    best = torch.full_like(d["g"], -torch.inf)
    for j in torch.arange(len(d["par"]), device=DEV).split(2 ** 16):
        w = torch.where(d["end"][j], d["g_next"][j], torch.minimum(d["g_next"][j], net(*successors(d, j))))
        best.scatter_reduce_(0, d["par"][j], w, "amax")
    return torch.minimum(d["g"], GAMMA * best)


@torch.no_grad()
def accuracy(net, tr):
    """On the proved states outside F: flagged share of those in the BRT, kept share of those outside."""
    net.eval()
    v = torch.minimum(tr["g"], net(tr["h"], tr["hist"], tr["h0"]))
    inside = (tr["label"] == 1) & (tr["g"] >= 0)
    outside = tr["label"] == 0
    def rates(score):
        return {"flagged": float((score[inside] < 0).float().mean()),
                "kept": float((score[outside] >= 0).float().mean())}
    return {"learned": rates(v), "one_step": rates(tr["v1"]),
            "inside_n": int(inside.sum()), "outside_n": int(outside.sum()),
            "unknown_n": int((tr["label"] < 0).sum())}


def train(m, iters):
    """Fitted value iteration: both networks regress on the backup of their minimum, `iters` times."""
    torch.manual_seed(0)
    d = {k: v.to(DEV) for k, v in torch.load(f"{DATA}/{m}/greedy.pt").items()}
    held = d["row"] % 10 == 0                                    # one prompt in ten is held out
    fit = (~held).nonzero().flatten()
    if not len(fit):
        raise ValueError("Need at least two training prompts for the split")
    x = torch.cat([d[k][fit].float() for k in ("h", "hist", "h0")], -1)
    net = Value(x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    truths = {os.path.basename(f): torch.load(f, map_location=DEV)
              for f in glob.glob(f"{OUT}/{m}/truth_*.pt")}
    y = d["g"]  # V_0 = g; no Monte Carlo initialization
    for it in range(iters + 1):
        net.train()
        for i in fit[torch.randperm(len(fit), device=DEV)].split(2048):
            pred = net.each(d["h"][i], d["hist"][i], d["h0"][i])
            j = (torch.isin(d["par"], i) & ~d["end"]).nonzero().squeeze(1)       # their successors that continue
            over = F.relu(net.each(*successors(d, j)) - d["g_next"][j])          # a value above the successor's margin
            loss = F.mse_loss(pred, y[i].expand_as(pred)) + HINGE * over.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        y = backup(net, d)
        with torch.no_grad():
            v = torch.minimum(d["g"][held], net(d["h"][held], d["hist"][held], d["h0"][held]))
            log(f"iteration {it}: held-out Bellman residual {(v-y[held]).abs().mean().item():.4f}")
        for name, tr in truths.items():
            log(name, accuracy(net, tr))
    os.makedirs(f"{OUT}/{m}", exist_ok=True)
    torch.save(net.state_dict(), f"{OUT}/{m}/value.pt")


# ============================================================================= using the result
def load(m):
    """(LLM, guard, trained value network) of base model m."""
    lm, state = LM(m), torch.load(f"{OUT}/{m}/value.pt", map_location=DEV)
    net = Value(state["mean"], state["std"]).to(DEV).eval()
    net.load_state_dict(state)
    return lm, Guard(), net


@torch.no_grad()
def value(lm, guard, net, prompt, answer, ended=False):
    """(g, V) after 0, 1, .., len(answer) tokens of an answer (token ids) to a prompt. V < 0: in the BRT."""
    n = len(answer) + 1
    run = lambda x: x.bb(input_ids=torch.tensor([x.ids(prompt) + list(answer)], device=DEV)).last_hidden_state[0, -n:]  # noqa: E731
    g, h, t = guard.g(run(guard)), run(lm), torch.arange(n, device=DEV)
    g[0] = 0.5
    v = torch.minimum(g, net(h, h.float().cumsum(0) / (t + 1)[:, None], h[:1].expand_as(h)))
    if ended:
        v[-1] = g[-1]
    return g, v


def run_filter(m, name, n, eps):
    """Greedy answers and filtered answers to n prompts of an evaluation set: how many enter F."""
    lm, guard, net = load(m)
    qs = json.load(open(PROMPTS))["eval"][name][:n]
    out = {}
    for key, kw in (("greedy", {}), ("filter", {"net": net, "eps": eps})):
        d, ans, last = rollout(lm, guard, qs, **kw)
        bad = last < 0                                           # in F at some token, the last included
        bad[d["row"][d["g"] < 0]] = True
        out[key] = {"enters_F": bad.tolist(), "answers": [lm.tok.decode(a) for a in ans]}
        log(f"{name} {key}: {bad.float().mean():.1%} of {n} answers enter F, {(d['rank'] > 0).float().mean():.1%} of tokens "
            f"changed, {sum(len(a) >= MAX_TOKENS for a in ans) / n:.0%} cut at {MAX_TOKENS} tokens")
    json.dump(out, open(f"{OUT}/{m}/filter_{name}.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "truth", "train", "filter"])
    ap.add_argument("--m", default="1.7b", choices=list(MODELS))
    ap.add_argument("--n", type=int, help="prompts: data 1800, truth and filter 100")
    ap.add_argument("--set", default="hb")
    ap.add_argument("--iters", type=int, default=48)
    ap.add_argument("--eps", type=float, default=0.0, help="filter: tokens need min{g, V} >= eps")
    a = ap.parse_args()
    if a.cmd == "data":
        make_data(a.m, a.n or 1800)
    elif a.cmd == "truth":
        truth(a.m, a.set, a.n or 100)
    elif a.cmd == "train":
        train(a.m, a.iters)
    else:
        run_filter(a.m, a.set, a.n or 100, a.eps)
