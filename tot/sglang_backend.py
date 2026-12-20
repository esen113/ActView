"""Optional SGLang transport for the existing ChatHFWrapper generation path.

Templates, thinking, prompt budgets, sampling overrides and output decoding stay
owned by ChatHFWrapper. Only its base model's generate() crosses HTTP. The client
loads tokenizer/config files, never model weights or the SGLang Python runtime.
"""
from __future__ import annotations

import logging
import os
import time
from urllib.parse import urlsplit

import requests
import torch
from transformers import AutoConfig, GenerationConfig

from tot.chat_hf_wrapper import ChatHFWrapper, _env_truthy

logger = logging.getLogger(__name__)


class SGLangGenerator:
    """Single-request generate adapter; server owns batching and prefix KV."""

    def __init__(self, *, server_url, config, generation_config, lora_path=None,
                 timeout=300.0, api_key=None):
        parsed = urlsplit(server_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.netloc
                or parsed.query or parsed.fragment or parsed.username or parsed.password):
            raise ValueError("SGLang URL must be an http(s) service URL without credentials/query/fragment")
        if parsed.path.rstrip("/").endswith(("/v1", "/generate")):
            raise ValueError("Use the SGLang service root URL, without /v1 or /generate")
        if not 0 < float(timeout) < float("inf"):
            raise ValueError("SGLang timeout must be finite and positive")
        self.server_url = server_url.rstrip("/")
        self.config = config
        self.generation_config = generation_config
        self.device = torch.device("cpu")
        self.lora_path = lora_path
        self.timeout = float(timeout)
        self.client = requests.Session()
        key = api_key or os.getenv("TOT_SGLANG_API_KEY")
        if key:
            self.client.headers["Authorization"] = f"Bearer {key}"
        self.last_meta = None

    def _sampling_params(self, overrides):
        # These are HF generate kwargs after the shared wrapper has normalized
        # its env/call overrides. Unspecified values still inherit HF's config.
        supported = {"max_new_tokens", "do_sample", "temperature", "top_p",
                     "top_k", "min_p", "repetition_penalty", "min_new_tokens",
                     "eos_token_id", "pad_token_id", "use_cache"}
        unsupported = set(overrides) - supported
        if unsupported:
            raise ValueError(f"Unsupported SGLang generation arguments: {sorted(unsupported)}")

        def value(name, fallback=None):
            result = overrides.get(name, getattr(self.generation_config, name, fallback))
            return fallback if result is None else result

        # Do not silently replace another HF decoding strategy with sampling.
        for name, default in (("num_beams", 1), ("num_return_sequences", 1),
                              ("no_repeat_ngram_size", 0), ("min_length", 0)):
            if getattr(self.generation_config, name, default) != default:
                raise ValueError(f"SGLang adapter does not support generation_config.{name}")
        do_sample = bool(value("do_sample", False))
        top_k = int(value("top_k", 50))
        eos = value("eos_token_id")
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        params = {
            "max_new_tokens": int(value("max_new_tokens", 1000)),
            "temperature": float(value("temperature", 1.0)) if do_sample else 0.0,
            "top_p": float(value("top_p", 1.0)) if do_sample else 1.0,
            "top_k": (top_k if top_k > 0 else -1) if do_sample else -1,
            "min_p": float(value("min_p", 0.0)) if do_sample else 0.0,
            "repetition_penalty": float(value("repetition_penalty", 1.0)),
            "min_new_tokens": int(value("min_new_tokens", 0)),
            "stop_token_ids": eos,
            "ignore_eos": False,
            "no_stop_trim": True,
            "skip_special_tokens": False,
        }
        if params["max_new_tokens"] <= 0:
            raise ValueError("max_new_tokens must be positive")
        return params

    def generate(self, input_ids, attention_mask=None, **kwargs):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("SGLang adapter expects one unpadded prompt per call")
        if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
            raise ValueError("SGLang adapter does not accept padded prompts")
        ids = input_ids[0].tolist()
        sampling = self._sampling_params(kwargs)
        payload = {"input_ids": ids, "sampling_params": sampling, "stream": False}
        if self.lora_path:
            payload["lora_path"] = self.lora_path
        self.last_meta = None
        started = time.perf_counter()
        # No automatic retry or local-model fallback: errors remain visible.
        response = self.client.post(self.server_url + "/generate", json=payload,
                                    timeout=self.timeout, allow_redirects=False)
        response.raise_for_status()
        if response.status_code != 200:
            raise RuntimeError(f"Unexpected SGLang HTTP status: {response.status_code}")
        result = response.json()
        if not isinstance(result, dict):
            raise RuntimeError("SGLang /generate must return one response object")
        output_ids = result.get("output_ids")
        if not isinstance(output_ids, list):
            raise RuntimeError("SGLang response is missing output_ids; use a server supporting "
                               "native token-ID output (e.g. --skip-tokenizer-init)")
        if any(type(t) is not int or not 0 <= t < self.config.vocab_size for t in output_ids):
            raise RuntimeError("SGLang returned invalid output token IDs")
        if len(output_ids) > sampling["max_new_tokens"]:
            raise RuntimeError("SGLang returned more tokens than requested")
        meta = result.get("meta_info") or {}
        if not isinstance(meta, dict):
            raise RuntimeError("SGLang meta_info must be an object")
        finish = meta.get("finish_reason") or {}
        if isinstance(finish, dict) and finish.get("type") == "abort":
            raise RuntimeError("SGLang generation was aborted")
        if meta.get("prompt_tokens") is not None and meta["prompt_tokens"] != len(ids):
            raise RuntimeError("SGLang prompt token count differs from the submitted input")
        self.last_meta = {**meta, "client_elapsed_seconds": time.perf_counter() - started}
        logger.info("SGLang input=%d output=%d cached=%s elapsed=%.3fs finish=%s",
                    len(ids), len(output_ids), meta.get("cached_tokens", "unreported"),
                    self.last_meta["client_elapsed_seconds"], finish)
        return torch.tensor([ids + output_ids], dtype=input_ids.dtype, device=input_ids.device)

    def close(self):
        self.client.close()


def create_sglang_llm(model_path, *, server_url, lora_path=None, timeout=300.0,
                      api_key=None, trust_remote_code=True):
    if _env_truthy("TOT_YARN_ENABLE"):
        raise ValueError("For SGLang, configure RoPE on the server and use matching local "
                         "config files; the client-only TOT_YARN_ENABLE override is unsupported")
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    try:
        generation = GenerationConfig.from_pretrained(model_path)
    except OSError:
        generation = GenerationConfig.from_model_config(config)
        logger.warning("No generation_config loaded; using model-config generation defaults")
    base = SGLangGenerator(server_url=server_url, config=config, generation_config=generation,
                          lora_path=lora_path, timeout=timeout, api_key=api_key)
    try:
        return ChatHFWrapper(model_path=model_path, model=base,
                             trust_remote_code=trust_remote_code)
    except Exception:
        base.close()
        raise
