"""CPU-side configuration and append-only evidence. Never log credentials or HTTP responses."""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from openai import AsyncOpenAI
from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from course.agent_utils import MODEL_NAME

ROOT = Path(__file__).resolve().parent
TF = "https://api.tokenfactory.nebius.com/v1/"
LOCAL = "Qwen3-VL-4B-Instruct-Q4_K_M"


class SetupError(ValueError):
    """Only constant, operator-facing messages should use this exception."""


def required(key):
    value = os.getenv(key, "").strip()
    if not value:
        raise SetupError(f"Set {key} in the environment or module .env.")
    return value


def model(role, local=False):
    if local:
        url, name, key = "http://127.0.0.1:8081/v1/", LOCAL, "local"
    else:
        url = os.getenv("LLM_BASE_URL", TF)
        u = urlsplit(url)
        if u.scheme != "https" or not u.netloc or u.username or u.query or u.fragment:
            raise SetupError("Expected a plain HTTPS LLM_BASE_URL.")
        key = required("NEBIUS_API_KEY" if url.rstrip("/") == TF.rstrip("/") else "LLM_API_KEY")
        name = os.getenv(role.upper() + "_MODEL", MODEL_NAME)
    client = AsyncOpenAI(api_key=key, base_url=url, max_retries=0, timeout=180)
    return OpenAIChatModel(name, provider=OpenAIProvider(openai_client=client))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def usage(result):
    u = result.usage
    return dict(input_tokens=u.input_tokens, output_tokens=u.output_tokens, requests=u.requests)


class Run:
    def __init__(self, label, folder=None):
        self.folder = folder or ROOT / "runs" / (label + "-" + uuid4().hex[:12])
        self.folder.mkdir(parents=True, exist_ok=False)
        self.calls = []
        self.start = time.monotonic()
        self.log("start", label=label)

    def log(self, event, **fields):
        obj = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            event=event,
            elapsed_s=round(time.monotonic() - self.start, 4),
            **fields,
        )
        with (self.folder / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, allow_nan=False) + "\n")

    async def callback(self, ctx, events):
        async for event in events:
            if isinstance(event, FunctionToolCallEvent):
                part = event.part
                self.calls.append(part.tool_name)
                print("TOOL CALL", part.tool_name, flush=True)
                self.log("tool", name=part.tool_name, id=part.tool_call_id, arguments=part.args)
            elif isinstance(event, FunctionToolResultEvent):
                part = event.part
                self.log(
                    "tool_result",
                    id=part.tool_call_id,
                    kind=part.part_kind,
                    content=str(part.content)[:4000],
                )

    def save(self, **fields):
        summary = dict(tool_calls=self.calls, elapsed_s=time.monotonic() - self.start, **fields)
        write_json(self.folder / "summary.json", summary)
        return summary
