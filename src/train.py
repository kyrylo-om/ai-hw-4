"""LoRA supervised fine-tuning (PEFT + plain PyTorch loop) and export to GGUF for llama.cpp."""
from __future__ import annotations

import io
import math
import random
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

# Every linear layer of the language model; the vision tower of Gemma 3 is left untouched.
LORA_TARGETS = r"^(?!.*vision).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass
class SFTConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    epochs: int = 2
    lr: float = 1e-4
    warmup_ratio: float = 0.05
    batch_size: int = 2          # sequences per step (Gemma's 262k vocabulary makes logits large)
    grad_accum: int = 8          # effective batch = batch_size * grad_accum
    max_len: int = 1024
    seed: int = 42


def tokenize_chat(tok, messages: list[dict], max_len: int) -> dict:
    """input_ids for the whole conversation; labels = -100 everywhere except the assistant answer."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    assert full.startswith(prompt), "chat template: prompt is not a prefix of the full conversation"
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels[: len(full_ids)]}


def _batches(examples: list[dict], batch_size: int, pad_id: int, rng: random.Random):
    import torch

    order = list(range(len(examples)))
    rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        batch = [examples[i] for i in order[start:start + batch_size]]
        width = max(len(e["input_ids"]) for e in batch)
        ids = torch.full((len(batch), width), pad_id)
        labels = torch.full((len(batch), width), -100)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, e in enumerate(batch):
            n = len(e["input_ids"])
            ids[row, :n] = torch.tensor(e["input_ids"])
            labels[row, :n] = torch.tensor(e["labels"])
            mask[row, :n] = 1
        yield ids, labels, mask


def _optimizer_step(optim, sched, params, step, epoch, loss, log, start, bar) -> int:
    import torch

    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optim.step()
    sched.step()
    optim.zero_grad(set_to_none=True)
    step += 1
    log.append({"step": step, "epoch": epoch + 1, "loss": loss, "lr": sched.get_last_lr()[0],
                "minutes": (time.time() - start) / 60})
    bar.update(1)
    bar.set_postfix(loss=f"{loss:.3f}")
    return step


def train_lora(model_id: str, conversations: list[list[dict]], out_dir: Path, cfg: SFTConfig) -> pd.DataFrame:
    """Train a LoRA adapter on `conversations` and save it to `out_dir`. Returns the loss log."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": device})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    examples = [tokenize_chat(tok, m, cfg.max_len) for m in conversations]
    steps_per_epoch = math.ceil(len(examples) / (cfg.batch_size * cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(cfg.warmup_ratio * total_steps))
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(
        math.pi * max(0, s - warmup) / max(1, total_steps - warmup)))))

    rng = random.Random(cfg.seed)
    log, step, start = [], 0, time.time()
    model.train()
    bar = tqdm(total=total_steps, desc="training")
    for epoch in range(cfg.epochs):
        running, n_micro = 0.0, 0
        for ids, labels, mask in _batches(examples, cfg.batch_size, tok.pad_token_id, rng):
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
            (out.loss / cfg.grad_accum).backward()
            running += out.loss.item()
            n_micro += 1
            if n_micro % cfg.grad_accum == 0:
                step = _optimizer_step(optim, sched, params, step, epoch, running / cfg.grad_accum, log, start, bar)
                running = 0.0
        if n_micro % cfg.grad_accum:  # leftover micro-batches at the end of the epoch
            step = _optimizer_step(optim, sched, params, step, epoch, running / (n_micro % cfg.grad_accum), log, start, bar)
    bar.close()

    out_dir = Path(out_dir)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "sft_config.json").write_text(pd.Series(asdict(cfg)).to_json(indent=2), encoding="utf-8")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(log)


# ---------------------------------------------------------------- export for llama.cpp


def llama_cpp_source(tag: str, dest: Path) -> Path:
    """Download the llama.cpp sources of release `tag` (for convert_hf_to_gguf.py). No git needed."""
    import requests

    target = Path(dest) / f"llama.cpp-{tag}"
    if not (target / "convert_hf_to_gguf.py").exists():
        r = requests.get(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.zip", timeout=300)
        r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(dest)
    return target


def merge_and_convert(model_id: str, adapter_dir: Path, out_gguf: Path, llama_cpp_dir: Path,
                      outtype: str = "q8_0", keep_merged: bool = False) -> Path:
    """Merge the LoRA adapter into the base weights and convert the result to a GGUF file."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_gguf = Path(out_gguf)
    merged_dir = out_gguf.parent / f"{out_gguf.stem}_merged_hf"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": device})
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.save_pretrained(merged_dir)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(merged_dir)
    del model

    # convert_hf_to_gguf.py needs config files (e.g. tokenizer.model) that save_pretrained may not write
    from huggingface_hub import snapshot_download

    base_files = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja"]))
    for f in base_files.iterdir():
        if f.is_file() and not (merged_dir / f.name).exists():
            shutil.copy(f, merged_dir / f.name)

    cmd = [sys.executable, str(Path(llama_cpp_dir) / "convert_hf_to_gguf.py"), str(merged_dir),
           "--outfile", str(out_gguf), "--outtype", outtype]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"GGUF conversion failed:\n{result.stdout[-2000:]}\n{result.stderr[-3000:]}")
    if not keep_merged:
        shutil.rmtree(merged_dir)
    return Path(out_gguf)
