from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace

import pytest
import requests
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import GenerationConfig, PreTrainedTokenizerFast

from tot.chat_hf_wrapper import ChatHFWrapper
from tot.protocol.tokens import token_contract
from tot.sglang_backend import SGLangGenerator


@pytest.fixture
def tokenizer():
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(["Question: A city. Thought: inspect. Action: {\"name\":\"Finish\"}"],
        trainers.BpeTrainer(vocab_size=280, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                            special_tokens=["<unk>", "<|im_start|>", "<|im_end|>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                  eos_token="<|im_end|>", pad_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}"
                         "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% if enable_thinking %}{{ '<think>\\n' }}{% endif %}{% endif %}")
    return tok


@pytest.fixture
def endpoint():
    state = SimpleNamespace(requests=[], status=200, response=None)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((self.path, payload, dict(self.headers)))
            result = state.response(payload) if callable(state.response) else state.response
            body = json.dumps(result).encode()
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown(); server.server_close(); thread.join()


def wrapped(tokenizer, endpoint, **kwargs):
    config = SimpleNamespace(max_position_embeddings=16384, vocab_size=len(tokenizer), use_cache=True)
    generation = GenerationConfig(do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                                  eos_token_id=[tokenizer.eos_token_id], pad_token_id=tokenizer.pad_token_id)
    base = SGLangGenerator(server_url=endpoint.url, config=config, generation_config=generation, **kwargs)
    return ChatHFWrapper(model=base, tokenizer=tokenizer)


@pytest.mark.parametrize("thinking", ["0", "1"])
def test_real_http_preserves_hf_input_ids_thinking_and_raw_output(tokenizer, endpoint, monkeypatch, thinking):
    monkeypatch.setenv("TOT_ENABLE_THINKING", thinking)
    monkeypatch.delenv("TOT_DO_SAMPLE", raising=False)
    target = '<think>Check the public result.</think>\n{"name":"Finish","args":{}}'
    output_ids = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    endpoint.response = lambda payload: {"output_ids": output_ids, "text": "must not use server text",
        "meta_info": {"prompt_tokens": len(payload["input_ids"]), "cached_tokens": 10,
                      "finish_reason": {"type": "stop"}}}
    wrapper = wrapped(tokenizer, endpoint, lora_path="adapter_a", api_key="test-only-key")
    prompt = 'Question: Which city?\nObservation: S0 has one public result.'
    try:
        assert wrapper.invoke(prompt, expect_json=True, temperature=0) == target
        path, request, headers = endpoint.requests[0]
        assert path == "/generate"
        expected = token_contract.chat_prompt_ids(tokenizer, [{"role":"user","content":prompt}],
                    add_generation_prompt=True, enable_thinking=thinking == "1")
        assert request["input_ids"] == expected
        assert wrapper.measure_prompt_tokens(prompt) == len(expected)
        assert request["lora_path"] == "adapter_a" and request["stream"] is False
        assert "text" not in request and "json_schema" not in request["sampling_params"]
        assert headers["Authorization"] == "Bearer test-only-key"
        # Existing HF wrapper leaves do_sample unspecified here; preserve the
        # model's true/.6/20/.95 defaults rather than silently force greedy.
        assert request["sampling_params"]["temperature"] == 0.6
        assert request["sampling_params"]["top_k"] == 20
        assert request["sampling_params"]["stop_token_ids"] == [tokenizer.eos_token_id]
        assert wrapper.model.last_meta["cached_tokens"] == 10
    finally:
        wrapper.model.close()


@pytest.mark.parametrize("overrides,expected", [
    ({"do_sample":False, "temperature":0.0}, {"temperature":0.0,"top_p":1.0,"top_k":-1}),
    # The existing wrapper enables sampling for a positive explicit temperature.
    ({"do_sample":False, "temperature":0.7}, {"temperature":0.7,"top_p":0.95,"top_k":20}),
    ({"temperature":0.2,"top_k":0,"top_p":0.8}, {"temperature":0.2,"top_p":0.8,"top_k":-1}),
])
def test_sampling_overrides_follow_shared_hf_wrapper(tokenizer, endpoint, overrides, expected):
    endpoint.response = {"output_ids": [tokenizer.eos_token_id]}
    wrapper = wrapped(tokenizer, endpoint)
    try:
        wrapper.invoke("Question: test", **overrides)
        params = endpoint.requests[0][1]["sampling_params"]
        assert {k:params[k] for k in expected} == expected
    finally:
        wrapper.model.close()


@pytest.mark.parametrize("response", [
    {"text":"no output ids"}, [{"output_ids":[1]}], {"output_ids":[-1]},
    {"output_ids":[True]}, {"output_ids":[999999]},
    {"output_ids":[],"meta_info":{"finish_reason":{"type":"abort"}}},
    {"output_ids":[],"meta_info":{"prompt_tokens":1}},
])
def test_bad_responses_are_visible_without_retry_or_fallback(tokenizer, endpoint, response):
    endpoint.response = response
    wrapper = wrapped(tokenizer, endpoint)
    try:
        with pytest.raises(RuntimeError):
            wrapper.invoke("Question: test")
        assert len(endpoint.requests) == 1
        assert wrapper.model.last_meta is None
    finally:
        wrapper.model.close()


def test_http_failure_is_not_retried(tokenizer, endpoint):
    endpoint.status, endpoint.response = 503, {"error":"unavailable"}
    wrapper = wrapped(tokenizer, endpoint)
    try:
        with pytest.raises(requests.HTTPError):
            wrapper.invoke("Question: test")
        assert len(endpoint.requests) == 1
    finally:
        wrapper.model.close()


def test_prompt_budget_fails_before_http(tokenizer, endpoint):
    wrapper = wrapped(tokenizer, endpoint)
    wrapper.max_len = 1500
    try:
        with pytest.raises(RuntimeError, match="prompt too long"):
            wrapper.invoke("word " * 3000)
        assert not endpoint.requests
    finally:
        wrapper.model.close()


def test_unsupported_decoding_does_not_silently_change_strategy(tokenizer, endpoint):
    wrapper = wrapped(tokenizer, endpoint)
    try:
        with pytest.raises(ValueError, match="Unsupported"):
            wrapper.invoke("test", num_beams=2)
        wrapper.model.generation_config.num_beams = 2
        with pytest.raises(ValueError, match="num_beams"):
            wrapper.invoke("test")
        assert not endpoint.requests
    finally:
        wrapper.model.close()


def test_factory_loads_only_config_and_tokenizer(tokenizer, endpoint, monkeypatch):
    from tot import sglang_backend, llm_factory, chat_hf_wrapper
    config = SimpleNamespace(max_position_embeddings=16384, vocab_size=len(tokenizer), use_cache=True)
    monkeypatch.setattr(sglang_backend.AutoConfig, "from_pretrained", lambda *a,**k: config)
    monkeypatch.setattr(sglang_backend.GenerationConfig, "from_pretrained", lambda *a,**k: GenerationConfig())
    monkeypatch.setattr(chat_hf_wrapper.AutoTokenizer, "from_pretrained", lambda *a,**k: tokenizer)
    monkeypatch.setattr(chat_hf_wrapper, "_safe_load_model", lambda *a,**k: pytest.fail("client must not load weights"))
    wrapper = llm_factory.get_llm("sglang", model_path="fixture", server_url=endpoint.url)
    assert type(wrapper) is ChatHFWrapper
    assert isinstance(wrapper.model, SGLangGenerator)
    wrapper.model.close()


def test_existing_hf_factory_selection_is_unchanged(monkeypatch):
    from tot import llm_factory
    sentinel = object()
    monkeypatch.setattr(llm_factory, "ChatHFWrapper", lambda **kw: sentinel)
    assert llm_factory.get_llm("hf_chat", model_path="fixture") is sentinel


@pytest.mark.parametrize("url", ["file:///tmp/model", "http://localhost:30000/v1",
                                  "http://localhost:30000/generate", "http://a:b@localhost:30000"])
def test_service_url_cannot_be_mistaken_for_chat_endpoint(url):
    with pytest.raises(ValueError):
        SGLangGenerator(server_url=url, config=None, generation_config=None)
