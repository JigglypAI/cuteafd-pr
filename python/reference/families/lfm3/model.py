"""Load LiquidAI's pinned BF16 checkpoint and its own local Transformers code."""
from __future__ import annotations

import hashlib
import inspect
import sys
from pathlib import Path


CHECKPOINT = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
SOURCE_HASHES = {
    "configuration_lfm3.py": "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5",
    "modeling_lfm3.py": "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab",
    "lfm3_conv.py": "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4",
    "config.json": "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d",
    "chat_template.jinja": "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818",
    "tokenizer_config.json": "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457",
    "generation_config.json": "0095ba7158e938b1e2d3082d412f00d8be85e42cbbd7608b63866f7a081cf270",
    "special_tokens_map.json": "7946f864cbfb62a1b041bda937244210a1a87f4a6cab3a48b791131b2cd57f88",
    "tokenizer.json": "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701",
    "model.safetensors": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
}


def verify_source(snapshot):
    if snapshot.name != REVISION:
        raise ValueError(f"LFM3 BF16 reference needs the official {REVISION} snapshot")
    for name, expected in SOURCE_HASHES.items():
        with (snapshot / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"LFM3 snapshot hash mismatch for {name}")


def load_model(snapshot: Path, device="cuda:0"):
    import torch
    from transformers import AutoModelForCausalLM

    verify_source(snapshot)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation="eager", use_kernels=False,
    ).eval().to(device)
    module = sys.modules[type(model).__module__]
    for obj in (type(model), type(model.config), module.lfm3_causal_conv1d):
        path = Path(inspect.getfile(obj))
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[path.name]:
            raise ValueError(f"imported vendor source differs from snapshot: {path.name}")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("expected all 286 source tensors to be BF16")
    return model


def greedy_ids(model, prompt_ids, max_tokens):
    """Use the checkpoint's past_key_values argument for each unpadded conversation."""
    import torch

    step = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    # The first decoder layer is recurrent. Its in-place convolution update does
    # not advance DynamicCache.get_seq_length(0). Supply the true RoPE position.
    positions = torch.arange(len(prompt_ids) + max_tokens, device=model.device).unsqueeze(0)
    position_ids = positions[:, :len(prompt_ids)]
    cache = None
    generated = []
    with torch.inference_mode():
        for i in range(max_tokens):
            output = model(input_ids=step, position_ids=position_ids, past_key_values=cache,
                           use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            step = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            token = step.item()
            generated.append(token)
            if token == model.config.eos_token_id:
                break
            position_ids = positions[:, len(prompt_ids) + i:len(prompt_ids) + i + 1]
    return generated
