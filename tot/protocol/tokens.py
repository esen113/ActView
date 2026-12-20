from __future__ import annotations

import hashlib
import json
import sys
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


TOKEN_CONTRACT_VERSION = "actview_token_v1"


class _ChatEncodingCache:
    """Bounded encodings for one tokenizer's pinned public configuration."""

    max_bytes = 16 * 1024 * 1024
    max_entries = 32

    def __init__(self, identity):
        self.identity = identity
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = threading.RLock()

    def encode(self, text, encoder):
        with self.lock:
            cached = self.get(text)
            if cached is not None:
                return cached
            ids = encoder(text)
            self.put(text, ids)
            return ids

    def get(self, text):
        entry = self.entries.get(text)
        if entry is not None:
            self.entries.move_to_end(text)
            return list(entry[0])
        return None

    def put(self, text, ids):
        ids = tuple(ids)
        size = sys.getsizeof(text) + sys.getsizeof(ids) + len(ids) * sys.getsizeof(0)
        if size > self.max_bytes:
            return
        previous = self.entries.pop(text, None)
        if previous is not None:
            self.bytes -= previous[1]
        self.entries[text] = (ids, size)
        self.bytes += size
        while self.bytes > self.max_bytes or len(self.entries) > self.max_entries:
            _text, (_ids, removed) = self.entries.popitem(last=False)
            self.bytes -= removed


_CHAT_ENCODINGS = weakref.WeakKeyDictionary()
_CHAT_ENCODINGS_LOCK = threading.RLock()


def _as_id_list(value: Any) -> List[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, (list, tuple)):
        return []
    return [int(item) for item in value]


@dataclass(frozen=True)
class TokenBudget:
    context_limit: int
    prompt_limit: int
    generation_reserve: int
    clip_limit: int
    contract_version: str = TOKEN_CONTRACT_VERSION


@dataclass(frozen=True)
class EpisodeAdmission:
    accepted: bool
    reason: str
    row_lengths: Tuple[int, ...]
    max_row_tokens: int
    max_seq_len: int
    contract_version: str = TOKEN_CONTRACT_VERSION


class TokenContract:
    """One tokenizer/chat-template contract for runtime, SFT, and audits."""

    @staticmethod
    def invalidate_tokenizer_cache(tokenizer: Any) -> None:
        """Call after changing an encoder's vocabulary/normalization in place.

        Runtime tokenizers are configuration-pinned. Public identity changes
        are detected automatically; custom encoder mutations need this hook.
        """
        try:
            with _CHAT_ENCODINGS_LOCK:
                _CHAT_ENCODINGS.pop(tokenizer, None)
        except TypeError:
            pass

    @classmethod
    def _chat_encoding_cache(cls, tokenizer):
        identity = cls.tokenizer_identity(tokenizer)
        identity["instance_id"] = id(tokenizer)
        try:
            identity["total_vocab_size"] = len(tokenizer)
        except (TypeError, AttributeError):
            pass
        try:
            with _CHAT_ENCODINGS_LOCK:
                cache = _CHAT_ENCODINGS.get(tokenizer)
                if cache is None or cache.identity != identity:
                    cache = _ChatEncodingCache(identity)
                    _CHAT_ENCODINGS[tokenizer] = cache
                return cache
        except TypeError:
            # Foreign unhashable/non-weakref tokenizers retain the same path.
            return None

    @staticmethod
    def enable_thinking_for_mode(mode: Any) -> Optional[bool]:
        normalized = str(mode or "inherit").strip().lower()
        if normalized == "inherit":
            return None
        if normalized == "on":
            return True
        if normalized == "off":
            return False
        raise ValueError(f"unsupported_thinking_mode:{normalized}")

    @staticmethod
    def tokenizer_identity(tokenizer: Any) -> Dict[str, Any]:
        chat_template = str(getattr(tokenizer, "chat_template", "") or "")
        return {
            "class": type(tokenizer).__name__,
            "name_or_path": str(getattr(tokenizer, "name_or_path", "") or ""),
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "chat_template_sha256": hashlib.sha256(
                chat_template.encode("utf-8")
            ).hexdigest(),
        }

    @classmethod
    def tokenizer_digest(cls, tokenizer: Any) -> str:
        payload = json.dumps(
            cls.tokenizer_identity(tokenizer),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def is_thought_record(record: Mapping[str, Any]) -> bool:
        return (
            str(record.get("step_kind") or "").strip().lower() == "thought"
            or str(record.get("phase") or "").strip().lower() == "thought"
        )

    @staticmethod
    def training_conversations_from_record(
        record: Mapping[str, Any],
        *,
        system_text: str = "",
    ) -> List[Dict[str, str]]:
        """Build the one canonical action-SFT conversation for a record."""

        existing = record.get("conversations")
        if isinstance(existing, list):
            conversations: List[Dict[str, str]] = []
            for message in existing:
                if not isinstance(message, Mapping):
                    continue
                role = str(message.get("from") or message.get("role") or "").strip()
                value = message.get("value")
                if value is None:
                    value = message.get("content")
                if role:
                    conversations.append({"from": role, "value": str(value or "")})
            if conversations:
                return conversations

        user_text = record.get("state")
        if user_text is None:
            user_text = record.get("state_linear")
        assistant_text = record.get("action")
        if not str(user_text or "").strip() or not str(assistant_text or "").strip():
            raise ValueError("sft_action_row_missing_state_or_action")
        return [
            {"from": "system", "value": str(system_text or "")},
            {"from": "user", "value": str(user_text)},
            {"from": "assistant", "value": str(assistant_text).strip()},
        ]

    @classmethod
    def training_record_length(
        cls,
        tokenizer: Any,
        record: Mapping[str, Any],
        *,
        system_text: str = "",
        enable_thinking: Optional[bool] = None,
    ) -> int:
        return cls.training_example_length(
            tokenizer,
            cls.training_conversations_from_record(
                record,
                system_text=system_text,
            ),
            enable_thinking=enable_thinking,
        )

    @classmethod
    def admit_training_records(
        cls,
        tokenizer: Any,
        records: Iterable[Mapping[str, Any]],
        *,
        max_seq_len: int,
        system_text: str = "",
        enable_thinking: Optional[bool] = None,
        skip_thoughts: bool = False,
    ) -> EpisodeAdmission:
        lengths: List[int] = []
        for record in records:
            if skip_thoughts and cls.is_thought_record(record):
                continue
            lengths.append(
                cls.training_record_length(
                    tokenizer,
                    record,
                    system_text=system_text,
                    enable_thinking=enable_thinking,
                )
            )
        return cls.admit_episode(lengths, max_seq_len=max_seq_len)

    @staticmethod
    def effective_context_limit(
        *limits: Any,
        fallback: int = 16_384,
    ) -> int:
        values: List[int] = []
        for raw in limits:
            try:
                value = int(raw or 0)
            except (TypeError, ValueError):
                continue
            if value > 0:
                values.append(value)
        return min(values) if values else max(1, int(fallback))

    @classmethod
    def budget(
        cls,
        *,
        model_context_limit: Any,
        wrapper_context_limit: Any = 0,
        clip_limit: Any = 0,
        max_new_tokens: Any = 0,
        reserve_extra: int = 128,
        minimum_reserve: int = 512,
    ) -> TokenBudget:
        context = cls.effective_context_limit(
            model_context_limit,
            wrapper_context_limit,
            clip_limit,
        )
        try:
            requested = max(0, int(max_new_tokens or 0))
        except (TypeError, ValueError):
            requested = 0
        reserve = max(int(minimum_reserve), requested + int(reserve_extra))
        return TokenBudget(
            context_limit=context,
            prompt_limit=max(1, context - reserve),
            generation_reserve=reserve,
            clip_limit=context,
        )

    @staticmethod
    def encode_text(
        tokenizer: Any,
        text: Any,
        *,
        add_special_tokens: bool = False,
    ) -> List[int]:
        payload = str(text or "")
        try:
            encoded = tokenizer(
                payload,
                add_special_tokens=add_special_tokens,
                return_attention_mask=False,
            )
            if isinstance(encoded, Mapping):
                return _as_id_list(encoded.get("input_ids"))
        except (TypeError, AttributeError):
            pass
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            raise TypeError("tokenizer_has_no_encode_contract")
        try:
            return _as_id_list(encode(payload, add_special_tokens=add_special_tokens))
        except TypeError:
            return _as_id_list(encode(payload))

    @classmethod
    def render_chat_prompt(
        cls,
        tokenizer: Any,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
    ) -> Any:
        template_kwargs = {"add_generation_prompt": bool(add_generation_prompt)}
        if enable_thinking is not None:
            template_kwargs["enable_thinking"] = bool(enable_thinking)
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if not callable(apply_template):
            return "\n".join(
                str(message.get("content") or "") for message in messages
            )

        try:
            rendered = apply_template(messages, tokenize=False, **template_kwargs)
        except TypeError:
            try:
                # Some older wrappers do not expose ``tokenize`` but still
                # support Qwen's enable_thinking argument.
                rendered = apply_template(messages, **template_kwargs)
            except TypeError:
                if "enable_thinking" not in template_kwargs:
                    raise
                fallback_kwargs = dict(template_kwargs)
                fallback_kwargs.pop("enable_thinking", None)
                try:
                    rendered = apply_template(
                        messages,
                        tokenize=False,
                        **fallback_kwargs,
                    )
                except TypeError:
                    rendered = apply_template(messages, **fallback_kwargs)

        return rendered

    @classmethod
    def chat_prompt_ids(
        cls,
        tokenizer: Any,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
    ) -> List[int]:
        rendered = cls.render_chat_prompt(
            tokenizer,
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
        if isinstance(rendered, str):
            cache = cls._chat_encoding_cache(tokenizer)
            if cache is not None:
                return cache.encode(rendered, lambda text: cls.encode_text(
                    tokenizer, text, add_special_tokens=False))
            return cls.encode_text(tokenizer, rendered, add_special_tokens=False)
        return _as_id_list(rendered)

    @classmethod
    def answer_ids(
        cls,
        tokenizer: Any,
        answer: Any,
        *,
        append_eos: bool = True,
    ) -> List[int]:
        ids = cls.encode_text(tokenizer, answer, add_special_tokens=False)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if append_eos and eos_id is not None and (not ids or ids[-1] != int(eos_id)):
            ids.append(int(eos_id))
        return ids

    @classmethod
    def training_example_ids(
        cls,
        tokenizer: Any,
        conversations: Sequence[Mapping[str, Any]],
        *,
        enable_thinking: Optional[bool] = None,
    ) -> Tuple[List[int], List[int]]:
        """Tokenize one action-SFT row with the runtime chat contract."""

        prompt_messages, assistant_text = cls.training_example_parts(conversations)
        return (
            cls.chat_prompt_ids(
                tokenizer,
                prompt_messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            ),
            cls.answer_ids(tokenizer, assistant_text, append_eos=True),
        )

    @staticmethod
    def training_example_parts(
        conversations: Sequence[Mapping[str, Any]],
    ) -> Tuple[List[Mapping[str, Any]], str]:
        system_text = ""
        user_text = ""
        assistant_text = ""
        for message in conversations or ():
            role = str(message.get("from") or message.get("role") or "").lower()
            value = message.get("value")
            if value is None:
                value = message.get("content")
            if role == "system":
                system_text = str(value or "")
            elif role == "user":
                user_text = str(value or "")
            elif role == "assistant" and not assistant_text:
                assistant_text = str(value or "")
        prompt_messages: List[Mapping[str, Any]] = []
        if system_text:
            prompt_messages.append({"role": "system", "content": system_text})
        prompt_messages.append({"role": "user", "content": user_text})
        return prompt_messages, assistant_text

    @classmethod
    def training_example_length(
        cls,
        tokenizer: Any,
        conversations: Sequence[Mapping[str, Any]],
        *,
        enable_thinking: Optional[bool] = None,
    ) -> int:
        prompt_ids, answer_ids = cls.training_example_ids(
            tokenizer,
            conversations,
            enable_thinking=enable_thinking,
        )
        return len(prompt_ids) + len(answer_ids)

    @staticmethod
    def admit_episode(
        row_lengths: Iterable[Any],
        *,
        max_seq_len: int,
    ) -> EpisodeAdmission:
        """Accept or reject a complete episode; never return a partial suffix."""

        maximum = int(max_seq_len)
        if maximum <= 0:
            raise ValueError("max_seq_len_must_be_positive")
        lengths = tuple(int(value) for value in row_lengths)
        if not lengths:
            return EpisodeAdmission(False, "episode_empty", (), 0, maximum)
        longest = max(lengths)
        if any(value < 0 for value in lengths):
            return EpisodeAdmission(
                False,
                "episode_token_length_invalid",
                lengths,
                longest,
                maximum,
            )
        if longest > maximum:
            return EpisodeAdmission(
                False,
                "episode_exceeds_max_seq_len",
                lengths,
                longest,
                maximum,
            )
        return EpisodeAdmission(True, "", lengths, longest, maximum)

    @staticmethod
    def clip_head_tail(
        ids: Sequence[int],
        *,
        limit: int,
        head_tokens: int,
    ) -> List[int]:
        values = [int(item) for item in ids]
        maximum = max(0, int(limit))
        if maximum <= 0 or len(values) <= maximum:
            return values
        head = min(max(0, int(head_tokens)), maximum // 2)
        tail = maximum - head
        return values[:head] + (values[-tail:] if tail else [])

    @staticmethod
    def clip_window(
        length: int,
        *,
        limit: int,
        head_tokens: int,
    ) -> Tuple[int, int]:
        """Return the canonical head/tail window for tensor-like inputs."""

        total = max(0, int(length))
        maximum = max(0, int(limit))
        if maximum <= 0 or total <= maximum:
            return total, 0
        head = min(max(0, int(head_tokens)), maximum // 2)
        return head, maximum - head


token_contract = TokenContract()


__all__ = [
    "TOKEN_CONTRACT_VERSION",
    "EpisodeAdmission",
    "TokenBudget",
    "TokenContract",
    "token_contract",
]
