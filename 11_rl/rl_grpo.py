# GRPO on GSM8K: vLLM generates rollouts, PyTorch trains; on one GPU (--learner-gpu 0, as in the class runs) or two
# python rl_grpo.py [--steps 60] [--async] [--out log.jsonl]
#   --async: generate the next batch with the old weights while the learner trains (one step stale)
import argparse, json, os, re, threading, time, random
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")    # engine in this process: weights can be handed over directly
import torch, torch.nn.functional as F
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/gs/bs/tga-hpc-lecture/hpsc-models/Qwen3-0.6B"
DATA = "/gs/bs/tga-hpc-lecture/hpsc-data/gsm8k"
ASK = "\nReason step by step, then give the final number after 'Answer:'."


def load(split):
    rows = [json.loads(l) for l in open(f"{DATA}/{split}.jsonl")]
    return [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]


def reward(text, gold):
    """1 if the number after the last 'Answer:' equals the reference answer, else 0 (a verifiable reward)."""
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        return 0.0
    try:
        return float(abs(float(m[-1].replace(",", "")) - float(gold)) < 1e-6)
    except ValueError:
        return 0.0


def now(dev=None):
    if dev is not None:
        torch.cuda.synchronize(dev)
    return time.perf_counter()


class Learner:
    def __init__(self, a, dev):
        self.dev, self.a = dev, a
        self.m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)   # FP32 master weights
        self.m.gradient_checkpointing_enable()
        self.m.config.use_cache = False
        self.m.train()
        self.dt = torch.float16 if a.dtype == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=a.dtype == "fp16")   # FP16 needs loss scaling (Lecture 5)
        self.opt = torch.optim.AdamW(self.m.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def step(self, batch):
        """One GRPO update. batch: list of (prompt_ids, completion_ids, behavior_logprobs, advantage)."""
        dev, a, m = self.dev, self.a, self.m
        t0 = now(dev)
        stats = dict(absdiff=0.0, ratio_max=0.0, clip=0.0, ntok=0)
        work = [b for b in batch if b[3] != 0.0]                 # zero advantage gives zero gradient
        ntok_all = sum(len(b[1]) for b in work)
        if not work:
            return now(dev) - t0, dict(mean_abs_logp_diff=0.0, ratio_max=0.0, clip_frac=0.0, train_tokens=0, trained_seqs=0)
        self.opt.zero_grad(set_to_none=True)
        for i in range(0, len(work), a.micro):
            mb = work[i:i + a.micro]
            L = max(len(p) + len(c) for p, c, _, _ in mb)
            ids = torch.full((len(mb), L), 0, dtype=torch.long)
            mask = torch.zeros(len(mb), L)
            oldlp = torch.zeros(len(mb), L)
            adv = torch.zeros(len(mb), 1)
            att = torch.zeros(len(mb), L, dtype=torch.long)
            for j, (p, c, lp, A) in enumerate(mb):
                n = len(p) + len(c)
                ids[j, :n] = torch.tensor(p + c)
                att[j, :n] = 1
                mask[j, len(p):n] = 1
                oldlp[j, len(p):n] = torch.tensor(lp)
                adv[j] = A
            ids, mask, oldlp, adv, att = (t.to(dev) for t in (ids, mask, oldlp, adv, att))
            with torch.autocast("cuda", dtype=self.dt):
                logits = m(input_ids=ids, attention_mask=att).logits[:, :-1]
            lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
            lp = F.pad(lp, (1, 0))                               # logprob of token t sits at position t
            ratio = torch.exp(lp - oldlp) * mask
            pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv)
            loss = (pg * mask).sum() / ntok_all                  # token mean over the whole batch
            self.scaler.scale(loss).backward()
            with torch.no_grad():
                d = (lp - oldlp).abs() * mask
                stats["absdiff"] += d.sum().item()
                stats["ratio_max"] = max(stats["ratio_max"], (ratio * mask).max().item())
                stats["clip"] += (((ratio - 1).abs() > a.clip) * mask).sum().item()
                stats["ntok"] += mask.sum().item()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        n = max(stats["ntok"], 1)
        return now(dev) - t0, dict(mean_abs_logp_diff=stats["absdiff"] / n, ratio_max=stats["ratio_max"],
                                   clip_frac=stats["clip"] / n, train_tokens=int(stats["ntok"]), trained_seqs=len(work))


def push_weights(llm, learner):
    """Copy the learner's FP32 weights into the vLLM engine (BF16 or FP16)."""
    t0 = now(learner.dev)
    sd = [(k, v.detach().to(learner.dt)) for k, v in learner.m.state_dict().items()]
    llm.collective_rpc("reload_weights", kwargs={"weights_iterator": iter(sd)})
    llm.reset_prefix_cache()                                    # cached KV was computed with the old weights
    torch.cuda.synchronize(0)
    return now(learner.dev) - t0


def rollout(llm, tok, items, a):
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + ASK}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for q, _ in items]
    sp = SamplingParams(n=a.group, temperature=1.0, top_p=1.0, max_tokens=a.max_new, logprobs=0, seed=None)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    tg = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch, rewards, lens, zero_groups, samples = [], [], [], 0, []
    for (q, gold), o in zip(items, outs):
        rs = [0.0 if (a.trunc_zero and c.finish_reason == "length") or (a.strict and c.text.count("Answer:") != 1)
              else reward(c.text, gold) for c in o.outputs]
        if a.samples and len(samples) < 2:
            samples.append(dict(question=q, gold=gold, text=o.outputs[0].text, finish=o.outputs[0].finish_reason,
                                reward=rs[0], tokens=len(o.outputs[0].token_ids)))
        mu = sum(rs) / len(rs)
        sd = (sum((r - mu) ** 2 for r in rs) / len(rs)) ** 0.5
        zero_groups += sd == 0
        for c, r in zip(o.outputs, rs):
            lp = [d[t].logprob for t, d in zip(c.token_ids, c.logprobs)]
            batch.append((list(o.prompt_token_ids), list(c.token_ids), lp, (r - mu) / (sd + 1e-4)))
            rewards.append(r); lens.append(len(c.token_ids))
    tr = time.perf_counter() - t0
    lens.sort()
    info = dict(t_gen=tg, t_reward=tr, reward=sum(rewards) / len(rewards), gen_tokens=sum(lens),
                len_mean=sum(lens) / len(lens), len_p50=lens[len(lens) // 2], len_max=lens[-1],
                truncated=sum(l >= a.max_new for l in lens) / len(lens), zero_adv_groups=zero_groups / len(items),
                samples=samples)
    return batch, info


def evaluate(llm, tok, test, a):
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + ASK}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for q, _ in test]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=a.max_new), use_tqdm=False)
    return sum(reward(o.outputs[0].text, g) for (_, g), o in zip(test, outs)) / len(test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--prompts", type=int, default=32)       # questions per step
    ap.add_argument("--group", type=int, default=8)          # samples per question (GRPO group)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--async", dest="asyn", action="store_true")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--out", default="log.jsonl")
    ap.add_argument("--learner-gpu", type=int, default=1)    # 0 = same GPU as vLLM (colocated)
    ap.add_argument("--vllm-mem", type=float, default=0.5)
    ap.add_argument("--trunc-zero", action="store_true")    # an answer cut off at --max-new gets reward 0
    ap.add_argument("--strict", action="store_true")        # reward 0 unless exactly one 'Answer:' (with --trunc-zero)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])   # sampler and learner precision
    ap.add_argument("--samples", action="store_true")       # log two sample answers per step
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    train, test = load("train"), load("test")[:a.eval_n]
    random.shuffle(train)
    t0 = time.perf_counter()
    llm = LLM(MODEL, gpu_memory_utilization=a.vllm_mem, dtype="float16" if a.dtype == "fp16" else "bfloat16", max_model_len=1024, seed=0, enable_prefix_caching=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    learner = Learner(a, torch.device(f"cuda:{a.learner_gpu}"))
    log = open(a.out, "w")
    def emit(d):
        print(json.dumps(d), flush=True); log.write(json.dumps(d) + "\n"); log.flush()
    emit(dict(event="start", seconds=time.perf_counter() - t0, mode="async" if a.asyn else "sync", **vars(a)))
    acc = evaluate(llm, tok, test, a)
    emit(dict(event="eval", step=0, acc=acc))
    batches = [train[i * a.prompts:(i + 1) * a.prompts] for i in range(a.steps)]
    ready = rollout(llm, tok, batches[0], a)
    for s in range(a.steps):
        ts = time.perf_counter()
        batch, info = ready
        res = {}
        if a.asyn and s + 1 < a.steps:
            th = threading.Thread(target=lambda: res.update(out=learner.step(batch)))
            th.start()
            ready = rollout(llm, tok, batches[s + 1], a)       # old weights: one step stale
            th.join()
            nxt = ready[1]
        else:
            res["out"] = learner.step(batch)
            nxt = None
        t_train, st = res["out"]
        t_sync = push_weights(llm, learner)
        if not a.asyn and s + 1 < a.steps:
            ready = rollout(llm, tok, batches[s + 1], a)
            nxt = ready[1]
        d = dict(event="step", step=s + 1, t_step=time.perf_counter() - ts, t_train=t_train, t_sync=t_sync, **info, **st)
        if nxt is not None:
            d["next_t_gen"] = nxt["t_gen"]
        emit(d)
        if (s + 1) % a.eval_every == 0 or s + 1 == a.steps:
            emit(dict(event="eval", step=s + 1, acc=evaluate(llm, tok, test, a)))
    emit(dict(event="end", seconds=time.perf_counter() - t0))


if __name__ == "__main__":
    main()
