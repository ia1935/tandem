"""OpenAI Chat Completions compatibility, driven by the official `openai` client (Mac -> llama-swap -> engine).

  .venv/bin/python -m tests.test_openai_compat [--base $INKLING_BASE] [--model inkling-2m]
"""
import argparse
import json
import os
import sys
import traceback

import openai

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=os.environ.get("INKLING_BASE", "http://127.0.0.1:8080/v1"))
ap.add_argument("--model", default="inkling-2m")
a = ap.parse_args()
c = openai.OpenAI(base_url=a.base, api_key="none", timeout=600)
M = a.model
NOTHINK = {"reasoning_effort": "none"}   # minimum effort; the model still writes a short reasoning block
# reasoning tokens count toward max_tokens (as with OpenAI reasoning models), so budgets leave room for it
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]
results = {}


def case(fn):
    try:
        fn()
        results[fn.__name__] = "ok"
    except Exception as e:  # noqa: BLE001
        results[fn.__name__] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
        traceback.print_exc(limit=1)
    print(fn.__name__, results[fn.__name__], flush=True)
    return fn


@case
def basic():
    r = c.chat.completions.create(model=M, messages=[{"role": "user", "content": "Reply with just: pong"}],
                                  max_tokens=300, temperature=0, **NOTHINK)
    assert r.object == "chat.completion" and r.id
    assert r.model == M, f"model echo {r.model!r}"
    ch = r.choices[0]
    assert ch.message.role == "assistant" and "pong" in ch.message.content.lower(), ch.message.content
    assert ch.finish_reason == "stop", ch.finish_reason
    assert r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0
    assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens


@case
def system_multiturn_developer():
    r = c.chat.completions.create(model=M, max_tokens=300, temperature=0, **NOTHINK, messages=[
        {"role": "developer", "content": "Always answer in uppercase."},
        {"role": "user", "content": "My name is Ada."},
        {"role": "assistant", "content": "NICE TO MEET YOU, ADA."},
        {"role": "user", "content": "What is my name? One word."}])
    assert "ADA" in r.choices[0].message.content, r.choices[0].message.content


@case
def content_parts():
    r = c.chat.completions.create(model=M, max_tokens=300, temperature=0, **NOTHINK, messages=[
        {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
        {"role": "user", "content": [{"type": "text", "text": "What is 2+3?"},
                                     {"type": "text", "text": "Digits only."}]}])
    assert "5" in r.choices[0].message.content, r.choices[0].message.content


@case
def max_completion_tokens_length():
    r = c.chat.completions.create(model=M, max_completion_tokens=5, **NOTHINK,
                                  messages=[{"role": "user", "content": "Count from 1 to 100."}])
    assert r.usage.completion_tokens == 5, r.usage
    assert r.choices[0].finish_reason == "length", r.choices[0].finish_reason


@case
def stop_sequence():
    r = c.chat.completions.create(model=M, max_tokens=400, temperature=0, stop=["5"], **NOTHINK,
                                  messages=[{"role": "user", "content": "Count from 1 to 10, comma separated."}])
    t = r.choices[0].message.content
    assert "5" not in t and "4" in t and r.choices[0].finish_reason == "stop", (t, r.choices[0].finish_reason)


@case
def stream_with_usage():
    s = c.chat.completions.create(model=M, stream=True, stream_options={"include_usage": True}, max_tokens=300,
                                  temperature=0, **NOTHINK, messages=[{"role": "user", "content": "Say hello."}])
    text, fins, usage, n = "", [], None, 0
    for ch in s:
        n += 1
        assert ch.object == "chat.completion.chunk" and ch.model == M, (ch.object, ch.model)
        if ch.choices:
            text += ch.choices[0].delta.content or ""
            if ch.choices[0].finish_reason:
                fins.append(ch.choices[0].finish_reason)
        if ch.usage:
            usage = ch.usage
            assert not ch.choices, "usage chunk must have empty choices"
    assert text.strip() and fins == ["stop"] and usage and usage.completion_tokens > 0, (text, fins, usage)


@case
def stream_without_usage():
    s = c.chat.completions.create(model=M, stream=True, max_tokens=10, **NOTHINK,
                                  messages=[{"role": "user", "content": "Say hi."}])
    assert all(ch.usage is None for ch in s)


@case
def tool_round_trip():
    msgs = [{"role": "user", "content": "What's the weather in Paris? Use the tool."}]
    r = c.chat.completions.create(model=M, messages=msgs, tools=TOOLS, temperature=0, max_tokens=300, **NOTHINK)
    m = r.choices[0].message
    assert r.choices[0].finish_reason == "tool_calls" and m.tool_calls, (r.choices[0].finish_reason, m)
    tc = m.tool_calls[0]
    assert tc.type == "function" and tc.function.name == "get_weather" and tc.id
    assert json.loads(tc.function.arguments)["city"].lower() == "paris"
    msgs.append({"role": "assistant", "content": m.content, "tool_calls": [tc.model_dump()]})
    msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"temp_c": 17, "sky": "cloudy"})})
    r2 = c.chat.completions.create(model=M, messages=msgs, tools=TOOLS, temperature=0, max_tokens=200, **NOTHINK)
    t = r2.choices[0].message.content or ""
    assert "17" in t and r2.choices[0].finish_reason == "stop", (t, r2.choices[0].finish_reason)


@case
def tool_stream():
    s = c.chat.completions.create(model=M, stream=True, tools=TOOLS, temperature=0, max_tokens=300, **NOTHINK,
                                  messages=[{"role": "user", "content": "Weather in Tokyo? Use the tool."}])
    calls, fin = {}, None
    for ch in s:
        if not ch.choices:
            continue
        d = ch.choices[0].delta
        for tc in d.tool_calls or []:
            e = calls.setdefault(tc.index, {"name": "", "args": "", "id": None})
            e["id"] = tc.id or e["id"]
            e["name"] += (tc.function.name or "") if tc.function else ""
            e["args"] += (tc.function.arguments or "") if tc.function else ""
        fin = ch.choices[0].finish_reason or fin
    assert fin == "tool_calls" and calls[0]["name"] == "get_weather" and calls[0]["id"], (fin, calls)
    assert json.loads(calls[0]["args"])["city"].lower() == "tokyo"


@case
def tool_choice_none():
    r = c.chat.completions.create(model=M, tools=TOOLS, tool_choice="none", temperature=0, max_tokens=100,
                                  **NOTHINK, messages=[{"role": "user", "content": "Say ok."}])
    assert not r.choices[0].message.tool_calls and r.choices[0].message.content


@case
def reasoning_content():
    r = c.chat.completions.create(model=M, reasoning_effort="low", max_tokens=400, temperature=0,
                                  messages=[{"role": "user", "content": "What is 17*3? Answer with the number."}])
    m = r.choices[0].message
    assert "51" in (m.content or ""), m.content
    assert getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content")


@case
def json_mode():
    r = c.chat.completions.create(model=M, response_format={"type": "json_object"}, temperature=0, max_tokens=100,
                                  **NOTHINK, messages=[{"role": "user", "content":
                                                        "Give a JSON object with keys name and age for Bob, 30."}])
    d = json.loads(r.choices[0].message.content)
    assert d.get("age") == 30, d


@case
def error_shape():
    try:
        c.chat.completions.create(model=M, messages="not a list", max_tokens=5)
    except openai.BadRequestError as e:
        assert isinstance(e.body, dict) and "message" in e.body, e.body
        return
    raise AssertionError("no 400")


@case
def models_list():
    ids = [m.id for m in c.models.list().data]
    assert M in ids, ids


@case
def seed_determinism():
    kw = dict(model=M, max_tokens=30, temperature=0.8, seed=123, **NOTHINK,
              messages=[{"role": "user", "content": "Invent a random fruit name."}])
    a1 = c.chat.completions.create(**kw).choices[0].message.content
    a2 = c.chat.completions.create(**kw).choices[0].message.content
    assert a1 == a2, (a1, a2)


bad = {k: v for k, v in results.items() if v != "ok"}
print(f"\n{len(results) - len(bad)}/{len(results)} ok")
sys.exit(1 if bad else 0)
