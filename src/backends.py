"""Generation backends with one interface: `generate(messages_list, max_tokens, temperature) -> list[str]`.

- LlamaCppBackend: starts a local `llama-server` (llama.cpp) and sends requests in parallel.
  Fast, Windows-native (CUDA / Vulkan / HIP builds). Uses GGUF weights (Q8_0 by default).
- HFBackend: plain Hugging Face transformers, batched, bf16. Slower; loads LoRA adapters directly.

Both are context managers that free the GPU on exit:

    with LlamaCppBackend("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0-GGUF:Q8_0") as llm:
        texts = llm.generate([messages, ...], max_tokens=512)
"""
from __future__ import annotations

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm.auto import tqdm


class Backend:
    def generate(self, messages_list: list[list[dict]], max_tokens: int, temperature: float = 0.0, seed: int = 0) -> list[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------- llama.cpp


class LlamaCppBackend(Backend):
    """Runs `llama-server` as a subprocess.

    model: a local *.gguf path, or a Hugging Face reference "user/repo-GGUF:QUANT"
           (downloaded and cached by llama-server itself).
    lora:  optional path to a LoRA adapter converted to GGUF.
    n_parallel: requests processed at once (continuous batching). Lower it if VRAM is short.
    """

    def __init__(
        self,
        model: str,
        server_bin: str = "llama-server",
        lora: str | None = None,
        port: int = 8080,
        n_parallel: int = 8,
        ctx_per_slot: int = 2048,
        n_gpu_layers: int = 99,
        extra_args: tuple[str, ...] = (),
        log_path: str | Path | None = None,
        startup_timeout: float = 1800,
        request_extra: dict | None = None,
    ):
        import requests

        self.url = f"http://127.0.0.1:{port}"
        self.n_parallel = n_parallel
        self.request_extra = request_extra or {}  # e.g. {"chat_template_kwargs": {"enable_thinking": False}} for Qwen3
        model_args = ["-m", model] if model.endswith(".gguf") else ["-hf", model]
        cmd = [
            server_bin, *model_args,
            "--port", str(port),
            "-np", str(n_parallel),
            "-c", str(n_parallel * ctx_per_slot),
            "-ngl", str(n_gpu_layers),
            "--jinja",        # use the chat template stored in the GGUF
            "--no-mmproj",    # text only: skip Gemma 3's vision projector
            *(["--lora", lora] if lora else []),
            *extra_args,
        ]
        try:  # a server left over from a crashed run would silently answer with the wrong model
            requests.get(f"{self.url}/health", timeout=2)
            raise RuntimeError(f"Port {port} is already in use (old llama-server still running?)")
        except requests.ConnectionError:
            pass
        self.log_path = Path(log_path or "llama-server.log")
        self._log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=os.environ.copy())
        self._wait_ready(startup_timeout)

    def _wait_ready(self, timeout: float) -> None:
        import requests

        start = time.time()
        while time.time() - start < timeout:
            if self.proc.poll() is not None:
                self._log.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}:\n{tail}")
            try:
                if requests.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except requests.ConnectionError:
                pass
            time.sleep(2)
        self.close()
        raise TimeoutError(f"llama-server not ready after {timeout}s, see {self.log_path}")

    def _one(self, messages: list[dict], max_tokens: int, temperature: float, seed: int) -> str:
        import requests

        payload = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
                   **self.request_extra}
        for attempt in range(3):
            try:
                r = requests.post(f"{self.url}/v1/chat/completions", json=payload, timeout=600)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2)
        return ""

    def generate(self, messages_list, max_tokens, temperature=0.0, seed=0):
        with ThreadPoolExecutor(max_workers=self.n_parallel) as pool:
            futures = [pool.submit(self._one, m, max_tokens, temperature, seed) for m in messages_list]
            return [f.result() for f in tqdm(futures, desc="llama.cpp")]

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "_log", None):
            self._log.close()


# ---------------------------------------------------------------- Hugging Face transformers


class HFBackend(Backend):
    """Batched `model.generate()` in bf16. Prompts are sorted by length to minimise padding."""

    def __init__(self, model_id: str, adapter: str | None = None, batch_size: int = 32, dtype: str = "bfloat16"):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        transformers.logging.set_verbosity_error()  # per-batch generation warnings would flood the notebook

        self.torch = torch
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"dtype": getattr(torch, dtype), "device_map": {"": device}}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except ValueError:  # older transformers: Gemma 3 4B is registered only as an image-text model
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(self, messages_list, max_tokens, temperature=0.0, seed=0):
        torch = self.torch
        torch.manual_seed(seed)
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # longest first: OOM shows up early
        outputs = [""] * len(texts)
        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else \
                   {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        for start in tqdm(range(0, len(order), self.batch_size), desc="transformers"):
            idx = order[start:start + self.batch_size]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id, **sampling)
            decoded = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, text in zip(idx, decoded):
                outputs[i] = text
        return outputs

    def close(self):
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
