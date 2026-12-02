"""NOT Gemini on Vertex AI, wrapped with a disk cache and a token log.
This patched version of LLM.PY calls a standard Gemini API for the purpose of 12/01's demo

Every call goes through GeminiClient.generate():
  * the cache key is sha256(model + system prompt + prompt + schema + temperature + max tokens),
    so re-running a benchmark or the demo never spends credits twice;
  * every call (cached or not) appends one JSON line to logs/tokens.jsonl.
"""
import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from . import config


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    model: str
    cache_key: str


def _schema_repr(schema):
    if schema is None:
        return ""
    if hasattr(schema, "model_json_schema"):          # a Pydantic model class
        schema = schema.model_json_schema()
    return json.dumps(schema, sort_keys=True)


class GeminiClient:
    def __init__(self, model=None, cache_dir=None, token_log=None, sdk_client=None):
        self.model = model or config.MODEL
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self.token_log = Path(token_log or config.TOKEN_LOG)
        self._sdk = sdk_client                         # injectable for tests

    # -- SDK ---------------------------------------------------------------
    def _client(self):
        if self._sdk is None:
            from google import genai
            import os  # PPL_API_KEY_PATCH: use GEMINI_API_KEY (Gemini Developer API) when it is set
            if os.environ.get('GEMINI_API_KEY'):
                from google import genai as _genai
                self._sdk = _genai.Client(api_key=os.environ['GEMINI_API_KEY'])
                self.model = os.environ.get('PPL_MODEL', self.model)
                return self._sdk
            if not config.PROJECT:
                raise RuntimeError("Set GOOGLE_CLOUD_PROJECT to your class GCP project id.")
            self._sdk = genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)
        return self._sdk

    # -- cache -------------------------------------------------------------
    def cache_key(self, prompt, system, schema, temperature, max_tokens):
        raw = json.dumps([self.model, system, prompt, _schema_repr(schema), temperature, max_tokens])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _log(self, result, tag):
        self.token_log.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": time.time(), "tag": tag, **asdict(result)}
        row.pop("text")
        with self.token_log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    # -- main entry --------------------------------------------------------
    def generate(self, prompt, system="", schema=None, temperature=None,
                 max_tokens=None, tag="", use_cache=True):
        temperature = config.TEMPERATURE if temperature is None else temperature
        key = self.cache_key(prompt, system, schema, temperature, max_tokens)
        path = self.cache_dir / f"{key}.json"

        if use_cache and path.exists():
            data = json.loads(path.read_text())
            result = LLMResult(data["text"], data["prompt_tokens"], data["completion_tokens"],
                               True, self.model, key)
            self._log(result, tag)
            return result

        from google.genai import types
        cfg = dict(temperature=temperature)
        if system:
            cfg["system_instruction"] = system
        if max_tokens:
            cfg["max_output_tokens"] = max_tokens
        if schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = schema
        resp = self._client().models.generate_content(
            model=self.model, contents=prompt, config=types.GenerateContentConfig(**cfg))

        usage = getattr(resp, "usage_metadata", None)
        result = LLMResult(
            text=resp.text or "",
            prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            completion_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            cached=False, model=self.model, cache_key=key)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"prompt": prompt, "text": result.text,
                                    "prompt_tokens": result.prompt_tokens,
                                    "completion_tokens": result.completion_tokens}, indent=1))
        self._log(result, tag)
        return result
