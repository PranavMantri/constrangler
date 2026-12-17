"""(mt copy of dpo/train.py: time cap 32 min, optional --sft_weight)
DPO with LoRA on the language model of Qwen3.5, then merge and write a checkpoint vLLM can serve.

Prompts are pre-rendered with the chat template (thinking off), so the training prompt is byte-identical to the
eval prompt; TRL appends EOS (<|im_end|>) to chosen/rejected.
usage: python train.py --model Qwen/Qwen3.5-4B --pairs data/pairs.jsonl --out runs/dpo
       python train.py ... --merge_only   (merge an existing adapter)
"""
import argparse, json, os, shutil, time
from pathlib import Path
import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer
from common import render

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


class TimeLimit(TrainerCallback):
    """Stop training cleanly after max_minutes (keeps the GPU session within its cap)."""
    def __init__(self, max_minutes): self.t0 = time.time(); self.lim = max_minutes * 60
    def on_step_end(self, args, state, control, **kw):
        if self.lim > 0 and time.time() - self.t0 > self.lim:
            print(f"time limit reached at step {state.global_step}"); control.should_training_stop = True
        return control


def load_pairs(path, tok, limit=0):
    rows = [json.loads(l) for l in open(path)]
    if limit: rows = rows[:limit]
    return Dataset.from_list([{"prompt": render(tok, r["prompt"]), "chosen": r["chosen"][0]["content"],
                               "rejected": r["rejected"][0]["content"]} for r in rows])


def merge_and_export(base, adapter_dir, out_dir, dtype=torch.float32):
    """Merge LoRA into the text model and write it back into the original multimodal checkpoint layout."""
    src = snapshot_download(base) if not os.path.isdir(base) else base
    m = AutoModelForCausalLM.from_pretrained(src, dtype=dtype)
    m = PeftModel.from_pretrained(m, adapter_dir).merge_and_unload()
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for f in os.listdir(src):  # config, tokenizer, preprocessor, chat template ...
        if not f.endswith(".safetensors") and not f.endswith(".safetensors.index.json") and os.path.isfile(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), out / f)
    n_rep = 0
    shards = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    for f in shards:
        tensors = {}
        with safe_open(os.path.join(src, f), "pt") as s:
            for k in s.keys():
                t = s.get_tensor(k)
                kk = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
                if kk in sd and not k.startswith("model.visual"):
                    assert sd[kk].shape == t.shape, (k, sd[kk].shape, t.shape)
                    t = sd[kk].to(t.dtype); n_rep += 1
                tensors[k] = t
        save_file(tensors, out / f, metadata={"format": "pt"})
    for f in os.listdir(src):
        if f.endswith(".safetensors.index.json"):
            shutil.copyfile(os.path.join(src, f), out / f)
    print(f"merged model written to {out} ({n_rep} tensors replaced)")
    return n_rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--pairs", default="data/pairs.jsonl")
    ap.add_argument("--out", default="runs/dpo")
    ap.add_argument("--merged", default="runs/merged")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--merge_only", action="store_true")
    ap.add_argument("--sft_weight", type=float, default=0.0, help="add an SFT (NLL) loss on the chosen answer with this weight")
    a = ap.parse_args(); a.max_minutes = min(a.max_minutes, 32) if a.max_minutes else 32
    if not a.merge_only:
        tok = AutoTokenizer.from_pretrained(a.model)
        ds = load_pairs(a.pairs, tok, a.limit)
        print("pairs:", len(ds))
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.cpu else torch.bfloat16,
                                                     attn_implementation="sdpa")
        cfg = DPOConfig(output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, beta=a.beta,
                        per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum, max_length=a.max_length,
                        lr_scheduler_type="cosine", warmup_steps=0.05, logging_steps=5, save_strategy="no",
                        bf16=not a.cpu, gradient_checkpointing=True, report_to=[], use_cpu=a.cpu,
                        precompute_ref_log_probs=False, seed=0,
                        **({"loss_type": ["sigmoid", "sft"], "loss_weights": [1.0, a.sft_weight]} if a.sft_weight > 0 else {}))
        peft_cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
        tr = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg,
                        callbacks=[TimeLimit(a.max_minutes)])
        t0 = time.time(); tr.train(); print(f"train time {time.time()-t0:.0f}s")
        tr.model.save_pretrained(a.out + "/adapter")
        json.dump(tr.state.log_history, open(a.out + "/log_history.json", "w"), indent=1)
        del tr, model; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    merge_and_export(a.model, a.out + "/adapter", a.merged)


if __name__ == "__main__":
    main()
