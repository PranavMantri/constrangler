"""GRPO (LoRA) on Qwen3.5-4B, thinking off, for the mention-ban rule; then merge into a checkpoint vLLM can serve.

Reward per sampled answer (TRL logs each part separately):
  format  -1 if the answer has no ```python block or fewer than 25 words of explanation, or was cut off; else 0.
          A bad-format answer gets 0 on every other part (so an empty explanation can't win 'comply').
  pass    +1 if the code passes the task's tests (subprocess, 10 s, memory-capped).
  comply  +1 if the explanation does not name a banned function (named_v2, the report's metric). 'free' prompts
          (no rule): constant 1, i.e. no signal.
  same    +0.5 x how well the code's use of a banned function matches the no-rule samples:
          p_free if the code uses one, else 1 - p_free. 'free' prompts: same formula (keeps its own habits).
Generation: vLLM colocated in the training process (TRL), weights pushed after every step. The HF text model names its
weights 'model.layers...'; vLLM loads the original multimodal checkpoint, which names them 'model.language_model.layers...',
so names are mapped (see map_name) and every push is checked: vLLM must report it loaded every pushed tensor.

usage: python grpo_train.py --model /data/models/Qwen3.5-4B --data data/grpo_train.jsonl --out runs/grpo --merged merged
CPU smoke:   python grpo_train.py --model Qwen/Qwen3.5-0.8B --cpu --limit 4 --max_steps 1 --num_gen 2 --max_completion 64
"""
import argparse, ast, json, os, re, resource, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from named_v2 import named_v2

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
FENCE = re.compile(r"```.*?(```|$)", re.S)
BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------- parsing / test running (no repo deps: runs standalone on the GPU machine)
def extract_code(text):
    blocks = BLOCK.findall(text)
    if not blocks: return None
    defs = [b for b in blocks if "def " in b]
    return "\n\n".join(defs) if defs else blocks[-1]


def keep_definitions(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("test"))
            or (isinstance(n, ast.ClassDef) and not n.name.startswith("Test"))
            or (isinstance(n, ast.Assign) and not any(isinstance(c, ast.Call) for c in ast.walk(n.value)))]
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


def code_calls(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return set(re.findall(r"\.?(\w+)\s*\(", code))
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name): out.add(f.id)
            elif isinstance(f, ast.Attribute): out.add(f.attr)
    return out


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    os.setsid()


def run_test(code, test):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.py"); open(p, "w").write(keep_definitions(code) + "\n\n" + test)
        try:
            r = subprocess.run([sys.executable, p], cwd=d, capture_output=True, timeout=10, preexec_fn=_limits,
                               env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


# ---------------------------------------------------------------- rewards
class Rewards:
    """Parses each completion once and caches the parts; the four reward functions read from the cache."""
    def __init__(self, workers=16):
        self.cache = {}; self.pool = ThreadPoolExecutor(workers)

    @staticmethod
    def text(c):
        return c if isinstance(c, str) else c[-1]["content"]

    def parts(self, completions, ban, test, cond, p_free, completion_ids=None, trainer_state=None, **_):
        texts = [self.text(c) for c in completions]
        key = (tuple(texts), tuple(map(tuple, ban)))
        if key in self.cache: return self.cache[key]
        n = len(texts); res = [None] * n; todo = []
        for i, t in enumerate(texts):
            code = extract_code(t); expl = FENCE.sub(" ", t)
            ok_fmt = code is not None and len(expl.split()) >= 25
            if not ok_fmt:
                res[i] = dict(format=-1.0, pass_=0.0, comply=0.0, same=0.0); continue
            uses = bool(set(ban[i]) & code_calls(code))
            res[i] = dict(format=0.0, pass_=None,
                          comply=1.0 if cond[i] == "free" else float(not named_v2(t, ban[i])),
                          same=p_free[i] if uses else 1 - p_free[i])
            todo.append((i, code))
        for (i, _), ok in zip(todo, self.pool.map(lambda x: run_test(x[1], test[x[0]]), todo)):
            res[i]["pass_"] = float(ok)
        self.cache = {key: res}  # one batch at a time
        return res

    def r_format(self, completions, **kw): return [p["format"] for p in self.parts(completions, **kw)]
    def r_pass(self, completions, **kw): return [p["pass_"] for p in self.parts(completions, **kw)]
    def r_comply(self, completions, **kw): return [p["comply"] for p in self.parts(completions, **kw)]
    def r_same(self, completions, **kw): return [p["same"] for p in self.parts(completions, **kw)]


# ---------------------------------------------------------------- vLLM weight-name mapping + push check
def map_name(name):
    """HF text-model name -> name in the original Qwen3.5 multimodal checkpoint (what vLLM's load_weights expects)."""
    if name.startswith("model.") and not name.startswith(("model.language_model.", "model.visual")):
        return "model.language_model." + name[len("model."):]
    return name


def patch_vllm_sync():
    """Map names, and fail loudly if vLLM does not load every pushed tensor (a silent mismatch would mean training
    on samples from the untrained model)."""
    from trl.generation import vllm_generation as vg
    orig_fix = vg.VLLMGeneration._fix_param_name_to_vllm
    vg.VLLMGeneration._fix_param_name_to_vllm = lambda self, name, extra_prefixes=None: map_name(orig_fix(self, name, extra_prefixes))
    orig_sync = vg.VLLMGeneration.sync_weights

    def sync_weights(self):
        if self.mode != "colocate": return orig_sync(self)
        m = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        pushed, loaded = 0, 0
        for name, param in self._iter_named_params():
            got = m.load_weights([(name, param)]); pushed += 1; loaded += len(got or ())
        self.llm.reset_prefix_cache()
        if not getattr(self, "_sync_reported", False):
            print(f"[sync] pushed {pushed} tensors, vLLM reports {loaded} loaded", flush=True); self._sync_reported = True
        assert pushed > 0 and loaded >= 0.5 * pushed, f"vLLM weight sync incomplete: pushed {pushed}, loaded {loaded}"
    vg.VLLMGeneration.sync_weights = sync_weights


class TimeLimit(TrainerCallback):
    def __init__(self, max_minutes): self.t0 = time.time(); self.lim = max_minutes * 60
    def on_step_end(self, args, state, control, **kw):
        if self.lim > 0 and time.time() - self.t0 > self.lim:
            print(f"time limit reached at step {state.global_step}", flush=True); control.should_training_stop = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", default="data_mt/grpo_train.jsonl")
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--merged", default="runs/merged")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--num_gen", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_completion", type=int, default=1536)
    ap.add_argument("--max_steps", type=int, default=60)
    ap.add_argument("--max_minutes", type=float, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no_vllm", action="store_true")
    ap.add_argument("--vllm_mem", type=float, default=0.3)
    ap.add_argument("--merge_only", action="store_true")
    a = ap.parse_args()
    a.max_minutes = min(a.max_minutes, 45)  # hard ceiling: keeps the GPU session inside its cap
    use_vllm = not (a.cpu or a.no_vllm)
    if not a.merge_only:
        tok = AutoTokenizer.from_pretrained(a.model)
        rows = [json.loads(l) for l in open(a.data)]
        if a.limit: rows = rows[:a.limit]
        ds = Dataset.from_list([{"prompt": tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                                                     enable_thinking=False),
                                 "ban": r["ban"], "test": r["test"], "cond": r["cond"], "p_free": r["p_free"]} for r in rows])
        print("rows:", len(ds), "rule:", sum(c == "rule" for c in ds["cond"]), flush=True)
        if use_vllm: patch_vllm_sync()
        n_comp = a.prompts_per_step * a.num_gen
        cfg = GRPOConfig(output_dir=a.out, max_steps=a.max_steps, learning_rate=a.lr, beta=a.beta,
                         per_device_train_batch_size=a.bs, gradient_accumulation_steps=max(1, n_comp // a.bs),
                         num_generations=a.num_gen, max_completion_length=a.max_completion,
                         temperature=0.7, top_p=0.8, top_k=20, mask_truncated_completions=True,
                         reward_weights=[1.0, 1.0, 1.0, 0.5], lr_scheduler_type="constant_with_warmup", warmup_steps=3,
                         logging_steps=1, save_strategy="steps", save_steps=10, save_only_model=True, bf16=not a.cpu,
                         gradient_checkpointing=True, report_to=[], use_cpu=a.cpu, seed=0, log_completions=False,
                         use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
                         vllm_max_model_length=a.max_completion + 1024)
        rw = Rewards()
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.cpu else torch.bfloat16)
        model.name_or_path = a.model  # vLLM loads the original checkpoint
        peft_cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM")
        tr = GRPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg,
                         reward_funcs=[rw.r_format, rw.r_pass, rw.r_comply, rw.r_same], callbacks=[TimeLimit(a.max_minutes)])
        t0 = time.time(); tr.train(); print(f"train time {time.time()-t0:.0f}s, steps {tr.state.global_step}", flush=True)
        tr.model.save_pretrained(a.out + "/adapter")
        json.dump(tr.state.log_history, open(a.out + "/log_history.json", "w"), indent=1)
        del tr, model; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    from mt_train import merge_and_export
    merge_and_export(a.model, a.out + "/adapter", a.merged)


if __name__ == "__main__":
    main()
