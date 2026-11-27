"""Tokenizer + chat template from the checkpoint (no transformers dependency)."""
import re
from pathlib import Path

import json

import jinja2
from tokenizers import Tokenizer


class Chat:
    def __init__(self, ckpt: str):
        self.tok = Tokenizer.from_file(str(Path(ckpt) / "tokenizer.json"))
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
        # same as transformers' chat-template tojson (supports indent/separators/sort_keys, keeps unicode)
        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(msg):
            raise ValueError(msg)

        env.globals["raise_exception"] = raise_exception
        src = (Path(ckpt) / "chat_template.jinja").read_text()
        # transformers' {% generation %} marker only tags assistant spans for training masks
        src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
        self.template = env.from_string(src)
        self.end_ids = {self.tok.token_to_id(t) for t in ("<|content_model_end_sampling|>",)}
        self.end_ids.add(200006)

    def render(self, messages, reasoning_effort=None, tools=None) -> str:
        kw = {"messages": messages, "tools": tools}
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        return self.template.render(**kw)

    def encode(self, text: str):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special=False):
        return self.tok.decode(ids, skip_special_tokens=skip_special)
