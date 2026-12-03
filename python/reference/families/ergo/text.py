"""OpenRouter Morph FP4 own-text source for the local Ergo BF16 reference."""
from pathlib import Path

from families.ergo import sources
from fidelity_generation import APIClient


class MorphTextClient(APIClient):
    def __init__(self, *args, identity, **kwargs):
        source = {
            **identity,
            "text_quantization": "Morph FP4",
            "text_tokenization": "checkpoint-native canonical reconstruction of visible assistant fields",
            "exact_provider_sampled_ids": False,
            "text_adapter_sha256": sources.digest(Path(__file__)),
        }
        super().__init__(*args, identity=source, **kwargs)
        if (self.endpoint != "https://openrouter.ai/api/v1/chat/completions"
                or self.model != "amazon/ergo-1.0"
                or self.extra_body.get("provider") != {"only": ["morph/fp4"], "allow_fallbacks": False}):
            raise ValueError("Ergo hosted text requires the pinned OpenRouter Morph FP4 backend")

    def __call__(self, body):
        result = super().__call__(body)
        _, record = self.resolved_request(body)
        raw = record["response"]
        if raw.get("provider") != "Morph" or raw.get("model") != self.model:
            raise ValueError("Ergo hosted text provider/model differs from its requested provenance")
        message = raw["choices"][0]["message"]
        details = message.get("reasoning_details") or []
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        reasoning_count = (raw.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        # Structured decoding can return a complete JSON answer without consuming
        # any reasoning tokens. Distinguish a reported zero from an absent count.
        empty_reasoning = (not reasoning and not details and "reasoning" in message
                           and type(reasoning_count) is int and reasoning_count == 0)
        if not empty_reasoning and (
                not isinstance(reasoning, str) or not reasoning or not details
                or any(d.get("type") != "reasoning.text" for d in details)
                or "".join(d.get("text", "") for d in details) != reasoning):
            raise ValueError("Ergo own-text requires accessible raw reasoning matching its text blocks")
        result["generation_provenance"]["reported_reasoning_tokens"] = reasoning_count
        for call in message.get("tool_calls") or []:
            if (call.get("type") != "function" or not call.get("id")
                    or not call.get("function", {}).get("name")
                    or not isinstance(call["function"].get("arguments"), str)):
                raise ValueError("Ergo own-text tool call lacks its native ordered function fields")
        result["generation_provenance"]["retokenization"] = self.identity["text_tokenization"]
        return result
