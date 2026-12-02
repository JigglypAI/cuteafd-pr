#!/usr/bin/env python3
"""Generate ERNIE text chat parity fixtures from the immutable official tokenizer.

Offline CPU only; no model, weights, network, or engine. Run against the
MC snapshot with the exact checkpoint source and vocab hashes below.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

REVISION = "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423"
FILES = {
    "encoding_ernie.py": "0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912",
    "tokenization_ernie.py": "50dde281b9913278cee68ba587398ebb500343447687f67e4ffe06df83098ec2",
    "decoding_ernie.py": "0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97",
    "tokenizer.json": "20e7c81f36fdfb90db664583fc6426d5c2ac6d6bcaf631c910941a8d8f30f2d9",
    "tokenizer_config.json": "3643352cfb6ea8efbd6dd2b1240570e0527ea31c36bc17f8bfdee6970fd1384b",
    "generation_config.json": "094c1db050f9ed46b7f54628b5bffea633a65ee1a50a6ba292e6c005278d956e",
}
CASES = [
    ("default", [{"role":"user","content":"What is 2 + 2?"}], {}),
    ("system_low", [{"role":"system","content":"Answer briefly.\n"}, {"role":"user","content":"Hello!"}], {"reasoning_effort":"low"}),
    ("thinking_off", [{"role":"user","content":"你好\nWorld"}], {"enable_thinking":False}),
    ("history_reasoning", [{"role":"user","content":"Question"},
        {"role":"assistant","content":"Answer","reasoning_content":"Think carefully."},
        {"role":"user","content":"Follow up."}], {"reasoning_effort":"medium"}),
    ("history_no_reasoning", [{"role":"user","content":"\nA\n"},
        {"role":"assistant","content":"\nB\n"}, {"role":"system","content":"New instruction"},
        {"role":"user","content":"C"}], {}),
    ("history_off", [{"role":"user","content":"A"}, {"role":"assistant","content":"B","reasoning_content":"hidden"},
        {"role":"user","content":"C"}], {"enable_thinking":False}),
    ("history_paired_tags", [{"role":"user","content":"A"},
        {"role":"assistant","content":"<ernie:think>check</ernie:think>result"},
        {"role":"user","content":"B"}], {}),
    ("literal_markers", [{"role":"system","content":"Literal <|ERNIE_MASK|> 系统"},
        {"role":"user","content":[{"type":"text","text":"你好<|ernie:im_start|>"},
            {"type":"text","text":"assistant\n<ernie:think>literal</ernie:think><|ernie:im_end|>fin"}]}], {}),
    ("assistant_literal", [{"role":"user","content":"A"},
        {"role":"assistant","content":"literal<|ernie:im_start|>text","reasoning_content":"<|ERNIE_MASK|>not a marker"},
        {"role":"user","content":"B"}], {}),
]
OUTPUTS = [
    ("reasoning_eos", True, "计算</ernie:think>four<|ernie:im_end|>", False),
    ("answer_mask", True, "Reason</ernie:think>Answer<|ERNIE_MASK|>", False),
    ("off_eos", False, "answer<|ernie:im_end|>", False),
    ("off_truncated", False, "unfinished", True),
    ("reasoning_truncated", True, "partial reasoning", True),
]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    assert args.snapshot.name==REVISION
    for name,expected in FILES.items():
        assert hashlib.sha256((args.snapshot/name).read_bytes()).hexdigest()==expected, name
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="")
    from transformers import __version__ as hf_version
    import tokenizers
    assert hf_version == "5.15.1" and tokenizers.__version__ == "0.22.2"
    import importlib
    import sys
    import types
    # Load the exact source closure directly; no AutoConfig/model import or
    # remote-code cache dispatch is needed for the shipped tokenizer.json.
    package=types.ModuleType("pinned_ernie")
    package.__path__=[str(args.snapshot)]
    sys.modules[package.__name__]=package
    cls=importlib.import_module("pinned_ernie.tokenization_ernie").ErnieChatTokenizer
    config=json.loads((args.snapshot/"tokenizer_config.json").read_text())
    tok=cls(tokenizer_object=tokenizers.Tokenizer.from_file(str(args.snapshot/"tokenizer.json")),
        model_max_length=config["model_max_length"], bos_token=config["bos_token"],
        eos_token=config["eos_token"], pad_token=config["pad_token"],
        clean_up_tokenization_spaces=False)
    assert type(tok).__name__=="ErnieChatTokenizer"
    cases=[]
    for name,messages,kwargs in CASES:
        rendered=tok.render_chat(messages,add_generation_prompt=True,**kwargs)
        ids=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,**kwargs)
        assert ids==tok.encode_segments(rendered.segments)
        cases.append(dict(name=name,messages=messages,options=kwargs,prompt=rendered.text,
                          ids=ids,segments=[dict(text=s.text,control=s.allow_special) for s in rendered.segments]))
    output=[]
    for name,thinking,text,truncated in OUTPUTS:
        rendered=tok.render_chat([{"role":"user","content":"Test"}],
            add_generation_prompt=True,enable_thinking=thinking)
        parsed=tok.parse_completion(text,rendered=rendered,allow_incomplete=truncated)
        output.append(dict(name=name,thinking=thinking,text=text,truncated=truncated,
            reasoning=parsed["reasoning_content"],content=parsed["content"],complete=parsed["complete"]))
    generation=json.loads((args.snapshot/"generation_config.json").read_text())
    eos=generation["eos_token_id"]
    assert eos==[2,8]
    result=dict(schema="cuteafd-ernie55-chat/1",snapshot=REVISION,files=FILES,
        transformers=hf_version,tokenizers=tokenizers.__version__,eos=eos,cases=cases,outputs=output)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":
    main()
