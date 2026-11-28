"""The one LLM wrapper: every step and every system calls the LLM only through this module.

Settings come from configs/llm.yaml (frozen): Qwen2.5-7B-Instruct, 4-bit, temperature 0,
batched, with a disk cache so reruns are free.

    from foodkg import llm

    texts = llm.generate(["Name one Lebanese dish."], system="Answer in one word.")
    objs = llm.generate_json(prompts, system=SYSTEM, required_keys=("verdict", "reason"))
    llm.unload()                          # free the GPU before the next model

Tests and laptops without a GPU use a fake model:

    llm.set_fake(lambda prompt: '{"verdict": "yes"}')   # fn(prompt) -> text
    llm.set_fake(None)                                    # back to the real model

Cache: one file per call at ``path("llm_cache") / key[:2] / f"{key}.json"``, where ``key`` is the
sha256 of the sorted JSON of {model, backend, quantization, system, prompt, max_new_tokens,
temperature}. The file holds only ``{"output", "model"}``, never the prompt, so the shared cache
cannot reveal a test question (LEAKAGE.md rule 20). A cache hit never loads the model.
The fake model bypasses the cache (its output depends on the test's function, not on the model).

torch, transformers and vllm are imported only inside the loader: CI has none of them.
Owner: Member 4. Every member imports it; change it through a shared/ PR (bug fixes only).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from foodkg.config import load_config, path

JSON_RETRY_SUFFIX = "\n\nReturn only one JSON object, nothing else."

_fake: Callable[[str], str] | None = None
_loaded: dict[str, Any] | None = None  # {"backend", "model", "tokenizer"?} once loaded


# --------------------------------------------------------------------------- public API


def set_fake(fn: Callable[[str], str] | None) -> None:
    """Use ``fn(prompt) -> text`` instead of the real model (tests). ``None`` = real model."""
    global _fake
    _fake = fn


def generate(
    prompts: list[str], *, system: str | None = None, max_new_tokens: int | None = None
) -> list[str]:
    """Greedy completions, one per prompt, in order. Cached on disk; the model loads lazily."""
    prompts = list(prompts)
    if not prompts:
        return []
    if _fake is not None:
        return [_fake(p) for p in prompts]

    cfg = load_config("llm")
    n_tokens = int(max_new_tokens or cfg["max_new_tokens"])
    use_cache = bool(cfg.get("cache", True))

    outputs: dict[str, str] = {}
    if use_cache:
        for p in prompts:
            if p not in outputs:
                hit = _cache_read(cache_key(p, system=system, max_new_tokens=n_tokens, cfg=cfg))
                if hit is not None:
                    outputs[p] = hit
    misses = list(dict.fromkeys(p for p in prompts if p not in outputs))

    batch_size = int(cfg["batch_size"])
    for start in range(0, len(misses), batch_size):
        batch = misses[start : start + batch_size]
        texts = _run_backend(batch, system=system, max_new_tokens=n_tokens, cfg=cfg)
        for p, text in zip(batch, texts, strict=True):
            outputs[p] = text
            if use_cache:
                key = cache_key(p, system=system, max_new_tokens=n_tokens, cfg=cfg)
                _cache_write(key, text, model_name(cfg))
    return [outputs[p] for p in prompts]


def generate_json(
    prompts: list[str], *, system: str | None = None, required_keys: tuple[str, ...] = ()
) -> list[dict | None]:
    """Parse the first ``{...}`` object of each completion.

    If it does not parse or lacks a ``required_key``, retry once (``json_retries`` in
    configs/llm.yaml) with the prompt + "Return only one JSON object, nothing else.";
    still failing -> ``None``. Every attempt goes through ``generate`` (so it is cached).
    """
    prompts = list(prompts)
    results = [parse_json(t, required_keys) for t in generate(prompts, system=system)]
    retries = int(load_config("llm").get("json_retries", 1))
    for _ in range(retries):
        todo = [i for i, r in enumerate(results) if r is None]
        if not todo:
            break
        again = generate([prompts[i] + JSON_RETRY_SUFFIX for i in todo], system=system)
        for i, text in zip(todo, again, strict=True):
            results[i] = parse_json(text, required_keys)
    return results


def unload() -> None:
    """Drop the loaded model and free the GPU (the next call loads it again)."""
    global _loaded
    if _loaded is None:
        return
    _loaded = None
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- helpers


def model_name(cfg: dict[str, Any]) -> str:
    """The checkpoint the configured backend actually loads."""
    return cfg["vllm_model"] if cfg["backend"] == "vllm" else cfg["model"]


def cache_key(
    prompt: str, *, system: str | None, max_new_tokens: int, cfg: dict[str, Any]
) -> str:
    """sha256 of the sorted JSON of everything that changes the output."""
    payload = {
        "model": model_name(cfg),
        "backend": cfg["backend"],
        "quantization": cfg.get("quantization"),
        "system": system,
        "prompt": prompt,
        "max_new_tokens": int(max_new_tokens),
        "temperature": cfg.get("temperature", 0),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_file(key: str) -> Path:
    return path("llm_cache") / key[:2] / f"{key}.json"


def parse_json(text: str, required_keys: tuple[str, ...] = ()) -> dict | None:
    """The first JSON object in ``text`` if it has every required key, else ``None``."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict) and all(k in obj for k in required_keys):
            return obj
        return None
    return None


def _cache_read(key: str) -> str | None:
    f = cache_file(key)
    if not f.exists():
        return None
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)["output"]
    except (OSError, ValueError, KeyError):
        return None  # a broken file is a miss; it is rewritten


def _cache_write(key: str, output: str, model: str) -> None:
    f = cache_file(key)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"output": output, "model": model}, fh, ensure_ascii=False)
    os.replace(tmp, f)


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": prompt}]


def _load(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the model once per process."""
    global _loaded
    if _loaded is not None:
        return _loaded
    t0 = time.time()
    if cfg["backend"] == "vllm":
        from vllm import LLM

        model = LLM(model=cfg["vllm_model"], quantization="awq", dtype="half")
        _loaded = {"backend": "vllm", "model": model}
    elif cfg["backend"] == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs: dict[str, Any] = {"device_map": "auto"}
        if cfg.get("quantization") == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
        model.eval()
        _loaded = {"backend": "hf", "model": model, "tokenizer": tokenizer}
    else:
        raise ValueError(f"configs/llm.yaml backend must be hf or vllm, not {cfg['backend']!r}")
    print(f"foodkg.llm: loaded {model_name(cfg)} ({cfg['backend']}) in {time.time() - t0:.0f} s")
    return _loaded


def _run_backend(
    prompts: list[str], *, system: str | None, max_new_tokens: int, cfg: dict[str, Any]
) -> list[str]:
    """One batch through the real model (greedy, temperature 0)."""
    loaded = _load(cfg)
    conversations = [_messages(p, system) for p in prompts]
    if loaded["backend"] == "vllm":
        from vllm import SamplingParams

        params = SamplingParams(temperature=0, max_tokens=max_new_tokens)
        outs = loaded["model"].chat(conversations, params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    import torch

    tokenizer, model = loaded["tokenizer"], loaded["model"]
    texts = [
        tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
        for c in conversations
    ]
    enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[:, enc["input_ids"].shape[1] :]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
