#!/usr/bin/env python3
"""Bounded #509/#512 client for an existing Ling service on loopback.

For a hardware turn use wip-cards --panels none --client with this script's
absolute path. The caller owns admission, build identity and teardown.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
from urllib.parse import urlsplit

MODEL = "inclusionAI/Ling-3.2-flash"
ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "rust/crates/cuteafd-api/src/openai/chat/ling3/fixtures/goldens.json"
LIMIT = 1 << 20
TOKENS = 2048


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def client(url, key_file):
    target = urlsplit(url)
    require(target.scheme == "http" and target.hostname == "127.0.0.1" and target.port
            and target.path in ("", "/") and not (target.username or target.password
            or target.query or target.fragment), "expected a loopback HTTP endpoint with port")
    headers = {"Content-Type": "application/json"}
    if key_file:
        headers["Authorization"] = "Bearer " + Path(key_file).read_text().strip()

    def request(path, body=None):
        conn = http.client.HTTPConnection(target.hostname, target.port, timeout=135)
        try:
            conn.request("GET" if body is None else "POST", "/v1/" + path,
                         None if body is None else json.dumps(dict(body, model=MODEL)), headers)
            response = conn.getresponse()
            require(response.status == 200, f"{path} HTTP {response.status}")
            data = response.read(LIMIT + 1)
            require(len(data) <= LIMIT, f"{path} oversized reply")
            if body and body.get("stream"):
                require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
                events = [line[5:].strip() for line in data.decode().splitlines() if line.startswith("data:")]
                if path == "chat/completions":
                    require(events and events.pop() == "[DONE]", "incomplete Chat stream")
                return [json.loads(event) for event in events]
            return json.loads(data)
        finally:
            conn.close()
    return request


def tool_stream(events, chat, expected):
    if chat:
        chunks = []
        for index, event in enumerate(events):
            require(isinstance(event, dict) and "error" not in event, "invalid Chat event")
            choices = event.get("choices")
            if choices == []:
                # include_usage emits exactly one usage-only chunk just before [DONE].
                usage = event.get("usage")
                require(index == len(events) - 1 and isinstance(usage, dict)
                        and not any(k in event for k in ("delta", "finish_reason", "message", "tool_calls"))
                        and all(type(usage.get(k)) is int and usage[k] >= 0
                                for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
                        and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
                        "invalid Chat usage trailer")
                continue
            require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
                    "expected one Chat choice")
            chunks.append(choices[0])
        require([c.get("finish_reason") for c in chunks if c.get("finish_reason")] == ["tool_calls"]
                and chunks[-1]["finish_reason"] == "tool_calls", "Chat tool completion")
        deltas = [c["delta"] for c in chunks]
        require(not any(d.get("content") for d in deltas), "Chat leaked tool or reasoning text")
        reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
        calls = [call for d in deltas for call in d.get("tool_calls", [])]
        require(all(c["index"] == 0 for c in calls) and
                [c["function"]["name"] for c in calls if c["function"].get("name")] == ["lookup"],
                "Chat call identity")
        arguments = "".join(c["function"].get("arguments") or "" for c in calls)
    else:
        require(events and events[-1]["type"] == "response.completed"
                and sum(e["type"] == "response.completed" for e in events) == 1
                and not any(e["type"] in ("error", "response.failed", "response.incomplete",
                                          "response.output_text.delta") for e in events),
                "Responses tool completion")
        result = events[-1]["response"]
        call, = [i for i in result["output"] if i["type"] == "function_call"]
        require(result["status"] == call["status"] == "completed" and call["name"] == "lookup",
                "Responses call identity")
        reasoning = "".join(e["delta"] for e in events if e["type"] == "response.reasoning_summary_text.delta")
        summary, = [i for i in result["output"] if i["type"] == "reasoning"]
        require(reasoning == "".join(part["text"] for part in summary["summary"]),
                "Responses reasoning deltas differ from completed summary")
        deltas = [e for e in events if e["type"] == "response.function_call_arguments.delta"]
        arguments = "".join(e["delta"] for e in deltas)
        done, = [e for e in events if e["type"] == "response.function_call_arguments.done"]
        item, = [e for e in events if e["type"] == "response.output_item.done"
                 and e["item"]["type"] == "function_call"]
        index = result["output"].index(call)
        require(deltas and all(e["item_id"] == call["id"] and e["output_index"] == index
                               for e in deltas + [done]) and item["item"] == call and item["output_index"] == index
                and events.index(deltas[-1]) < events.index(done) < events.index(item)
                and arguments == done["arguments"] == call["arguments"],
                "Responses argument deltas differ from completed call")
    require(reasoning.strip() and not any(s in reasoning for s in ("<think>", "</think>", "<tool_call>", "</tool_call>")),
            "missing or unseparated reasoning")
    require(json.dumps(json.loads(arguments), sort_keys=True) == json.dumps(expected, sort_keys=True),
            "raw tool types")
    return dict(reasoning_chars=len(reasoning), arguments=json.loads(arguments))


def structured(reply, chat):
    if chat:
        choice, = reply["choices"]
        message = choice["message"]
        require(choice["finish_reason"] == "stop" and not message.get("reasoning_content")
                and not message.get("tool_calls"), "Chat structured completion")
        content = message["content"]
    else:
        item, = reply["output"]
        part, = item["content"]
        require(reply["status"] == "completed" and item["type"] == "message"
                and part["type"] == "output_text", "Responses structured completion")
        content = part["text"]
    require(json.loads(content) == {"city": "Taipei"}, "structured value")


def prompt_cases(snapshot):
    from tokenizers import Tokenizer

    fixture = json.loads(ORACLE.read_bytes())
    for name in ("chat_template.jinja", "generation_config.json", "tokenizer.json"):
        digest = hashlib.sha256((snapshot / name).read_bytes()).hexdigest()
        require(digest == fixture["files"][name], f"unexpected snapshot file {name}")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for case in fixture["cases"]:
        if case["name"] in ("default", "thinking_off", "history_default", "history_drop"):
            body = dict(messages=case["messages"], chat_template_kwargs=case["kwargs"])
            yield case["name"], body, len(tokenizer.encode(case["prompt"], add_special_tokens=False).ids)


def qualify(request, snapshot):
    model = request("models")["data"][0]
    require(model["id"] == MODEL and model["supports_tools"] is True
            and model["supports_thinking_off"] is True and model["capabilities"]["strict_tools"] is True
            and model["capabilities"]["json_schema"] is True, "incorrect served profile")
    counts = {}
    for name, body, expected in prompt_cases(snapshot):
        count = request("bench/count_tokens", body)
        require(count["exact_token_count"] is True and count["input_tokens"] == expected, f"{name} template")
        counts[name] = expected
    require(len(counts) == 4, "missing official prompt cases")

    tool = dict(name="lookup", strict=True, parameters={
        "type": "object", "additionalProperties": False, "required": ["code", "count"],
        "$defs": {"code": {"type": "string"}},
        "properties": {"code": {"allOf": [{"$ref": "#/$defs/code"}]}, "count": {"type": "integer"}}})
    fmt = dict(name="place", strict=True, schema={"type": "object", "required": ["city"],
               "additionalProperties": False, "properties": {"city": {"type": "string", "enum": ["Taipei"]}}})
    streams = {}
    for chat in (True, False):
        path = "chat/completions" if chat else "responses"
        for calling in (True, False):
            prompt = ("Think briefly then call lookup exactly once with code string 123 and integer count 2."
                      if calling else "Return Taipei in the city field.")
            body = dict(stream=calling, temperature=0)
            if chat:
                body.update(messages=[dict(role="user", content=prompt)], max_tokens=TOKENS)
            else:
                body.update(input=prompt, store=False, max_output_tokens=TOKENS)
            if calling:
                if not chat:
                    body["reasoning"] = dict(effort="high", summary="auto")
                body.update(tools=[dict(type="function", function=tool) if chat else dict(type="function", **tool)],
                            tool_choice="required")
                streams[path] = tool_stream(request(path, body), chat, {"code": "123", "count": 2})
            else:
                if chat:
                    body.update(enable_thinking=False, response_format=dict(type="json_schema", json_schema=fmt))
                else:
                    body.update(reasoning=dict(effort="none"), text=dict(format=dict(type="json_schema", **fmt)))
                structured(request(path, body), chat)
    report = dict(model=MODEL, streams=streams, local_snapshot=snapshot.name, exact_counts=counts, requests=9, generated_requests=4,
                max_output_tokens_per_request=TOKENS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("CUTEAFD_SMOKE_URL"))
    parser.add_argument("--api-key-file", default=os.getenv("CUTEAFD_API_KEY_FILE"))
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    signal.alarm(600)
    if not args.url:
        parser.error("missing --url or CUTEAFD_SMOKE_URL")
    report = qualify(client(args.url, args.api_key_file), args.snapshot)
    report.update(evidence="endpoint", hardware_verified=False)
    out = args.out or (Path(os.environ["CUTEAFD_CLIENT_OUT"]) / "ling-api.json"
                       if "CUTEAFD_CLIENT_OUT" in os.environ else None)
    if out:
        with out.open("x") as receipt:
            json.dump(report, receipt, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
