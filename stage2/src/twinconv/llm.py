"""One LLM client for every twin design: option probabilities and short text, cached on disk.

Spec strings (`--llm`):
* `hf:<model>`       transformers in this process. `choice_probs` reads the next-token probabilities of the
                     option letters (A, B, ...), the token-probability read-out of Argyle et al. (2023).
* `openai:<model>`   OpenAI-compatible /chat/completions; `choice_probs` from top_logprobs of a one-token
                     answer. Base URL TWINCONV_LLM_BASE_URL (default https://api.openai.com/v1), key
                     TWINCONV_LLM_API_KEY or OPENAI_API_KEY.
* `ollama:<model>`   local Ollama; it returns no token probabilities, so the model is asked for a JSON
                     probability vector over the options (recorded as such in the manifest).
* `mock`             deterministic hash-based stand-in, NOT a language model: only for tests and dry runs.

The cache key is sha256(spec, kind, system, prompt, options), so a rerun of the same experiment costs no call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "twinconv_llm.sqlite"


@dataclass
class LLMStats:
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"calls": self.calls, "cache_hits": self.cache_hits, "failures": self.failures,
                "seconds": round(self.seconds, 1), "errors": list(dict.fromkeys(self.errors))[:5]}


def format_options(options) -> str:
    return "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(options))


class LLM:
    def __init__(self, spec: str = "mock", cache_path: Path = DEFAULT_CACHE, timeout: float = 600.0, seed: int = 0):
        self.spec = spec
        self.provider, _, self.model = spec.partition(":")
        if self.provider not in ("hf", "openai", "ollama", "mock"):
            raise ValueError(f"unknown --llm {spec!r}: use hf:<model>, openai:<model>, ollama:<model> or mock")
        self.timeout, self.seed = timeout, seed
        self.stats = LLMStats()
        self._hf = None
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.base_url = os.environ.get("TWINCONV_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path))
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT, created REAL)")
        self.db.commit()

    def describe(self) -> dict:
        d = {"spec": self.spec, "provider": self.provider, "model": self.model, "temperature": 0}
        if self.provider == "mock":
            d["warning"] = "mock provider: hash-based outputs, not a language model"
        if self.provider == "ollama":
            d["choice_readout"] = "JSON probability vector stated by the model (no token probabilities)"
        else:
            d["choice_readout"] = "next-token probabilities of the option letters"
        return d

    # -------------------------------------------------------------------------------------------- cache
    def _cached(self, kind: str, system: str, prompt: str, extra, fn):
        key = hashlib.sha256(json.dumps([self.spec, kind, system, prompt, extra]).encode()).hexdigest()
        row = self.db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.stats.cache_hits += 1
            return json.loads(row[0])
        t0 = time.time()
        last = None
        for _ in range(3):
            try:
                out = fn()
                break
            except Exception as exc:  # noqa: BLE001  (network / parse errors: retry, then count)
                last = exc
        else:
            self.stats.failures += 1
            self.stats.errors.append(f"{type(last).__name__}: {str(last)[:160]}")
            return None
        self.stats.calls += 1
        self.stats.seconds += time.time() - t0
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, json.dumps(out), time.time()))
        self.db.commit()
        return out

    # ------------------------------------------------------------------------------------------- public
    def choice_probs(self, system: str, prompt: str, options) -> np.ndarray:
        """Probability of each option. The prompt lists the options as letters; the model answers one letter."""
        options = tuple(options)
        full = f"{prompt}\n\nOptions:\n{format_options(options)}\n\nAnswer with the letter of one option only."
        out = self._cached("choice", system, full, options, lambda: self._choice(system, full, len(options)))
        if out is None:                                            # failure: uninformative answer, counted
            return np.full(len(options), 1.0 / len(options))
        p = np.asarray(out, float)
        p = np.clip(p, 1e-6, None)
        return p / p.sum()

    def generate(self, system: str, prompt: str, max_tokens: int = 80) -> str:
        out = self._cached("gen", system, prompt, max_tokens, lambda: self._generate(system, prompt, max_tokens))
        return out or ""

    # ---------------------------------------------------------------------------------------- providers
    def _choice(self, system: str, prompt: str, n: int) -> list[float]:
        if self.provider == "mock":
            h = hashlib.sha256((system + prompt).encode()).digest()
            w = np.array([1.0 + h[k % len(h)] for k in range(n)])
            return (w / w.sum()).round(6).tolist()
        if self.provider == "hf":
            import torch
            tok, mdl = self._hf_load()
            text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to(mdl.device)
            with torch.no_grad():
                logits = mdl(**enc).logits[0, -1].float()
            ids = [tok.encode(LETTERS[k], add_special_tokens=False)[0] for k in range(n)]
            return torch.softmax(logits[ids], dim=0).cpu().numpy().round(6).tolist()
        if self.provider == "openai":
            body = {"model": self.model, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
            out = self._post(f"{self.base_url}/chat/completions", body, self._auth())
            top = out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            p = np.full(n, 1e-6)
            for t in top:
                s = t["token"].strip().rstrip(".")
                if len(s) == 1 and s in LETTERS[:n]:
                    p[LETTERS.index(s)] += np.exp(t["logprob"])
            return (p / p.sum()).round(6).tolist()
        # ollama: stated probability vector
        ask = (f"{prompt}\n\nInstead of one letter, return JSON {{\"p\": [...]}} with exactly {n} numbers: the "
               f"probability that the person picks each option, in option order, summing to 1.")
        body = {"model": self.model, "stream": False, "format": "json", "keep_alive": "30m",
                "options": {"temperature": 0, "seed": self.seed, "num_predict": 120},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": ask}]}
        txt = self._post(f"{self.host}/api/chat", body)["message"]["content"]
        p = np.asarray(json.loads(txt)["p"], float)[:n]
        if len(p) != n or not np.all(np.isfinite(p)) or p.sum() <= 0:
            raise ValueError(f"bad probability vector {txt[:80]!r}")
        return (np.clip(p, 0, None) / np.clip(p, 0, None).sum()).round(6).tolist()

    def _generate(self, system: str, prompt: str, max_tokens: int) -> str:
        if self.provider == "mock":
            h = hashlib.sha256((system + prompt).encode()).hexdigest()[:6]
            return f"[mock text {h}]"
        if self.provider == "hf":
            import torch
            tok, mdl = self._hf_load()
            text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to(mdl.device)
            with torch.no_grad():
                out = mdl.generate(**enc, max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None,
                                   top_k=None, pad_token_id=tok.pad_token_id)
            return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        if self.provider == "openai":
            body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens, "messages": msgs}
            return self._post(f"{self.base_url}/chat/completions", body, self._auth())["choices"][0]["message"][
                "content"].strip()
        body = {"model": self.model, "stream": False, "keep_alive": "30m", "messages": msgs,
                "options": {"temperature": 0, "seed": self.seed, "num_predict": max_tokens}}
        return self._post(f"{self.host}/api/chat", body)["message"]["content"].strip()

    def _auth(self) -> dict:
        key = os.environ.get("TWINCONV_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        return {"Authorization": f"Bearer {key}"}

    def _post(self, url: str, body: dict, headers: dict | None = None) -> dict:
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def _hf_load(self):
        if self._hf is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.model)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            cuda = torch.cuda.is_available()
            kw = {"torch_dtype": torch.float16 if cuda else torch.float32, "device_map": "auto" if cuda else None}
            if os.environ.get("TWINCONV_HF_QUANT", "").lower() == "4bit":
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            mdl = AutoModelForCausalLM.from_pretrained(self.model, **kw)
            mdl.eval()
            self._hf = (tok, mdl)
        return self._hf


def parse_lines(text: str, k: int = 3) -> list[str]:
    """First k non-empty lines of a generated list, bullets / numbers stripped."""
    out = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s).strip() for s in text.splitlines()]
    return [s for s in out if s][:k]
