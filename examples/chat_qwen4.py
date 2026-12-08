"""Streaming browser chat for Qwen4-35B-A3B (W4A16 / FP8PLE).

The script loads the model once, then serves a self-contained chat window with
token-by-token SSE streaming.  It is intentionally small: no CDN, no frontend
build step, no per-request model reload.

Quick local smoke test without touching the 35B checkpoint:

    python examples/chat_qwen4.py --mock

Normal launch:

    python examples/chat_qwen4.py

The server prints ``CHAT_READY http://127.0.0.1:8765`` after the model is warm
and uvicorn has entered its startup phase.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue as queue_lib
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, StreamingResponse
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - dependency error path
    raise SystemExit(
        "chat_qwen4.py needs fastapi, uvicorn and pydantic: "
        "python -m pip install fastapi uvicorn"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL_DIR = r"D:\model\Qwen4-35B-A3B-W4A16-FP8PLE"
MODEL_STATUS = "Qwen4-35B-A3B-W4A16 • RTX 5070"
QWEN4_EOS = 248046


# ---------------------------------------------------------------------------
# mock runtime (used by --mock and create_chat_app(mock=True))
# ---------------------------------------------------------------------------
_MOCK_REPLY = """你好！我是 **Qwen4-35B-A3B** 的本地流式演示。零 CDN，数据不出本机。

- 逐 token 流式输出，中文不乱码
- 支持 Markdown 与代码块
- Enter 发送，Shift+Enter 换行

```python
print("Hello, Qwen4!")
```

试着问我一个问题吧。"""


class MockTokenizer:
    """Tiny byte-fragment tokenizer that exercises safe incremental UTF-8.

    The reply is split at arbitrary 3-byte boundaries, so many tokens end in
    the middle of a Chinese character.  Decoding the *full* generated list is
    correct, while naive per-token decoding would show replacement characters.
    """

    eos_token_id = QWEN4_EOS

    def __init__(self) -> None:
        raw = _MOCK_REPLY.encode("utf-8")
        self._chunks: List[bytes] = [raw[i : i + 3] for i in range(0, len(raw), 3)]
        self._chunk_by_id = {
            1000 + i: chunk for i, chunk in enumerate(self._chunks)
        }
        self.reply_token_ids = [1000 + i for i in range(len(self._chunks))]

    def apply_chat_template(self, messages: Sequence[Mapping[str, Any]], **_: Any) -> dict:
        chars = 0
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                chars += len(content)
            else:
                chars += len(str(content))
        prompt_len = max(8, min(96, 8 + chars // 4))
        return {"input_ids": [500000 + i for i in range(prompt_len)]}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        blob = b"".join(
            self._chunk_by_id[int(token_id)]
            for token_id in ids
            if int(token_id) in self._chunk_by_id
        )
        return blob.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# prompt formatting + incremental UTF-8 decoding
# ---------------------------------------------------------------------------
def _format_prompt_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    enable_thinking: bool,
) -> List[int]:
    kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "reasoning_effort": "high" if enable_thinking else "off",
    }
    try:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Older tokenizer wrappers do not know ``reasoning_effort``.
        kwargs.pop("reasoning_effort", None)
        encoded = tokenizer.apply_chat_template(messages, **kwargs)

    ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    result = [int(token_id) for token_id in (ids or [])]
    if not result:
        raise ValueError("chat template produced an empty prompt")
    return result


def _safe_text_suffix(full_text: str, emitted: str, *, final: bool) -> str:
    """Return only the newly decodable suffix of a full decode.

    A token can end in the middle of a multi-byte UTF-8 character.  In that
    case ``full_text`` ends with U+FFFD until the following token arrives, so
    hold the suffix back instead of streaming a replacement character.  On the
    final flush, emit whatever remains (including a genuine U+FFFD).
    """
    if not final and full_text.endswith("\ufffd"):
        return ""
    if full_text.startswith(emitted):
        return full_text[len(emitted) :]
    if emitted.startswith(full_text):
        return ""
    # Decoder resynchronised (rare).  Emit from the longest common prefix.
    common = 0
    limit = min(len(full_text), len(emitted))
    while common < limit and full_text[common] == emitted[common]:
        common += 1
    return full_text[common:]


def _rate(ms_values: Sequence[float]) -> float:
    total = sum(ms_values) / 1000.0
    return len(ms_values) / total if total > 0 else 0.0


def _sse(payload: Mapping[str, Any]) -> str:
    return (
        "data: "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + "\n\n"
    )


# ---------------------------------------------------------------------------
# generation engine
# ---------------------------------------------------------------------------
class ChatEngine:
    """One model, one generation lock, one stop event per active request."""

    def __init__(
        self,
        adapter: Any = None,
        tokenizer: Any = None,
        *,
        mock: bool = False,
    ) -> None:
        self.mock = bool(mock)
        if self.mock:
            self.tokenizer = tokenizer or MockTokenizer()
            self.adapter = adapter
        else:
            if tokenizer is None or adapter is None:
                raise ValueError("real mode needs both a tokenizer and an adapter")
            self.tokenizer = tokenizer
            self.adapter = adapter

        self.lock = threading.Lock()
        self._active_guard = threading.Lock()
        self._active_stop: Optional[threading.Event] = None
        self._closed = False
        self.eos_ids = self._collect_eos_ids()

    def _collect_eos_ids(self) -> set[int]:
        values: List[Any] = [QWEN4_EOS, getattr(self.tokenizer, "eos_token_id", None)]
        result: set[int] = set()
        for value in values:
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                result.update(int(v) for v in value if v is not None)
            else:
                result.add(int(value))
        return result

    @property
    def model_label(self) -> str:
        return MODEL_STATUS

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.request_stop()
        if not self.mock and self.adapter is not None:
            close = getattr(self.adapter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    traceback.print_exc()

    def request_stop(self) -> bool:
        with self._active_guard:
            event = self._active_stop
        if event is None:
            return False
        event.set()
        return True

    def _mount_stop(self, event: threading.Event) -> None:
        with self._active_guard:
            self._active_stop = event

    def _unmount_stop(self, event: threading.Event) -> None:
        with self._active_guard:
            if self._active_stop is event:
                self._active_stop = None

    # -- HTTP -> worker ----------------------------------------------------
    def start(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_new_tokens: int,
        enable_thinking: bool,
    ) -> Tuple["queue_lib.Queue[Optional[dict]]", threading.Event]:
        events: "queue_lib.Queue[Optional[dict]]" = queue_lib.Queue()
        stop_event = threading.Event()
        worker = threading.Thread(
            target=self._worker,
            args=(events, stop_event, list(messages), int(max_new_tokens), bool(enable_thinking)),
            name="qwen4-chat-generation",
            daemon=True,
        )
        worker.start()
        return events, stop_event

    def _worker(
        self,
        events: "queue_lib.Queue[Optional[dict]]",
        stop_event: threading.Event,
        messages: List[Mapping[str, Any]],
        max_new_tokens: int,
        enable_thinking: bool,
    ) -> None:
        with self.lock:
            self._mount_stop(stop_event)
            try:
                if stop_event.is_set():
                    return
                if self.mock:
                    self._generate_mock(
                        events, stop_event, messages, max_new_tokens, enable_thinking
                    )
                else:
                    self._generate_real(
                        events, stop_event, messages, max_new_tokens, enable_thinking
                    )
            except Exception as exc:  # surface failures as an SSE event
                traceback.print_exc()
                events.put(
                    {
                        "type": "error",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                self._unmount_stop(stop_event)
                events.put(None)

    # -- shared event helpers ---------------------------------------------
    def _token_event(
        self,
        delta: str,
        step: int,
        decode_ms: Sequence[float],
        hit_rate: float,
    ) -> dict:
        return {
            "type": "token",
            "delta": delta,
            "step": int(step),
            "tok_s": round(_rate(decode_ms), 3),
            "hit_rate": round(float(hit_rate), 6),
        }

    def _done_event(
        self,
        text: str,
        generated: Sequence[int],
        decode_ms: Sequence[float],
        hit_rate: float,
    ) -> dict:
        return {
            "type": "done",
            "text": text,
            "decode_tokens": len(decode_ms),
            "tok_s": round(_rate(decode_ms), 3),
            "steady_tok_s": round(_rate(decode_ms[2:]), 3),
            "hit_rate": round(float(hit_rate), 6),
        }

    def _hit_rate(self) -> float:
        if self.mock:
            return 0.0
        cache = getattr(self.adapter, "cache", None)
        if cache is None:
            return 0.0
        try:
            value = cache.hit_rate() if hasattr(cache, "hit_rate") else 0.0
            return float(value)
        except Exception:
            return 0.0

    # -- mock generation ---------------------------------------------------
    def _generate_mock(
        self,
        events: "queue_lib.Queue[Optional[dict]]",
        stop_event: threading.Event,
        messages: List[Mapping[str, Any]],
        max_new_tokens: int,
        enable_thinking: bool,
    ) -> None:
        prompt_ids = _format_prompt_ids(self.tokenizer, messages, enable_thinking)
        time.sleep(0.012)
        events.put(
            {
                "type": "meta",
                "prompt_len": len(prompt_ids),
                "prefill_ms": 12.4,
            }
        )

        reply_ids = list(getattr(self.tokenizer, "reply_token_ids", []))
        generated: List[int] = []
        decode_ms: List[float] = []
        emitted = ""
        hit_rate = 0.0

        for step in range(min(max_new_tokens, len(reply_ids))):
            if stop_event.is_set():
                break
            if step > 0:
                latency = 8.0 + (step % 5) * 0.45
                time.sleep(latency / 1000.0)
                decode_ms.append(latency)
            generated.append(int(reply_ids[step]))
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            delta = _safe_text_suffix(text, emitted, final=False)
            if delta:
                emitted += delta
                hit_rate = min(0.94, 0.78 + 0.008 * step)
                events.put(self._token_event(delta, step, decode_ms, hit_rate))

        full_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        remainder = _safe_text_suffix(full_text, emitted, final=True)
        if remainder:
            events.put(
                self._token_event(
                    remainder,
                    max(0, len(generated) - 1),
                    decode_ms,
                    hit_rate,
                )
            )
        events.put(
            self._done_event(
                full_text,
                generated,
                decode_ms,
                hit_rate,
            )
        )

    # -- real generation ---------------------------------------------------
    @staticmethod
    def _sync_cuda(device: Any) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                return
            target = None
            if device is not None:
                try:
                    target = torch.device(device)
                except (TypeError, RuntimeError):
                    target = None
            torch.cuda.synchronize(target)
        except Exception:
            pass

    def _generate_real(
        self,
        events: "queue_lib.Queue[Optional[dict]]",
        stop_event: threading.Event,
        messages: List[Mapping[str, Any]],
        max_new_tokens: int,
        enable_thinking: bool,
    ) -> None:
        import torch

        from moe_cache.greedy import greedy_argmax

        prompt_ids = _format_prompt_ids(self.tokenizer, messages, enable_thinking)
        device = getattr(self.adapter, "device", "cuda")
        tie_eps = float(getattr(self.adapter, "greedy_tie_eps", 1e-4))

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        self.adapter.start_session()
        self._sync_cuda(device)
        started = time.perf_counter()
        prefill_out = self.adapter.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
            logits_to_keep=1,
            mode="prefill",
        )
        self._sync_cuda(device)
        prefill_ms = (time.perf_counter() - started) * 1000.0

        past = prefill_out.past_key_values
        next_token = greedy_argmax(prefill_out.logits[0, -1], tie_eps=tie_eps)

        # Prefill churns the dynamic L2 arena.  Keep this off the critical path
        # of the first visible token, but never let a cache failure kill chat.
        try:
            self.adapter.cache_cold_tail()
        except Exception as exc:  # pragma: no cover - cache is an optimisation
            print(f"[chat] cache_cold_tail skipped: {exc}", file=sys.stderr, flush=True)

        events.put(
            {
                "type": "meta",
                "prompt_len": len(prompt_ids),
                "prefill_ms": round(prefill_ms, 2),
            }
        )

        generated: List[int] = []
        decode_ms: List[float] = []
        emitted = ""
        hit_rate = self._hit_rate()

        for step in range(max_new_tokens):
            if stop_event.is_set():
                break
            token_id = int(next_token)
            generated.append(token_id)
            if token_id in self.eos_ids:
                break

            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            delta = _safe_text_suffix(text, emitted, final=False)
            if delta:
                emitted += delta
                hit_rate = self._hit_rate()
                events.put(self._token_event(delta, step, decode_ms, hit_rate))

            if len(generated) >= max_new_tokens:
                break
            if stop_event.is_set():
                break

            token = torch.tensor(
                [[token_id]], dtype=torch.long, device=device
            )
            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(token)], dim=1
            )
            self._sync_cuda(device)
            step_started = time.perf_counter()
            decode_out = self.adapter.forward(
                input_ids=token,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                mode="decode",
            )
            self._sync_cuda(device)
            decode_ms.append((time.perf_counter() - step_started) * 1000.0)
            past = decode_out.past_key_values
            next_token = greedy_argmax(
                decode_out.logits[0, -1], tie_eps=tie_eps
            )

        full_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        remainder = _safe_text_suffix(full_text, emitted, final=True)
        if remainder:
            hit_rate = self._hit_rate()
            events.put(
                self._token_event(
                    remainder,
                    max(0, len(generated) - 1),
                    decode_ms,
                    hit_rate,
                )
            )

        hit_rate = self._hit_rate()
        events.put(
            self._done_event(
                full_text,
                generated,
                decode_ms,
                hit_rate,
            )
        )


# ---------------------------------------------------------------------------
# request model + app factory
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    enable_thinking: bool = False


def create_chat_app(
    adapter: Any = None,
    tokenizer: Any = None,
    *,
    mock: bool = False,
    announce_url: Optional[str] = None,
) -> FastAPI:
    """Build the FastAPI app around one loaded adapter (or the mock runtime)."""
    engine = ChatEngine(adapter=adapter, tokenizer=tokenizer, mock=mock)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if announce_url:
            print(f"CHAT_READY {announce_url}", flush=True)
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(
        title="Qwen4 Chat",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.engine = engine

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(HTML_PAGE)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "mock": engine.mock, "model": engine.model_label}

    @app.post("/api/stop")
    def stop() -> dict:
        return {"ok": True, "stopping": engine.request_stop()}

    @app.post("/api/chat")
    async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
        messages = body.messages
        if not messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        for message in messages:
            if not isinstance(message, dict):
                raise HTTPException(status_code=400, detail="each message must be an object")
            if not message.get("role"):
                raise HTTPException(status_code=400, detail="each message needs a role")
            if "content" not in message:
                raise HTTPException(status_code=400, detail="each message needs content")

        events, stop_event = engine.start(
            messages,
            body.max_new_tokens,
            body.enable_thinking,
        )

        async def event_stream():
            try:
                while True:
                    if await request.is_disconnected():
                        stop_event.set()
                        break
                    try:
                        item = events.get_nowait()
                    except queue_lib.Empty:
                        await asyncio.sleep(0.015)
                        continue
                    if item is None:
                        break
                    yield _sse(item)
            except asyncio.CancelledError:
                stop_event.set()
                raise
            finally:
                stop_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


# ---------------------------------------------------------------------------
# zero-CDN web UI
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<meta name="color-scheme" content="dark"/>
<title>Qwen4 Chat · 本地流式对话</title>
<style>
  :root{
    --bg:#070b14;
    --panel:#0d1424;
    --panel-2:#111b2f;
    --line:rgba(148,163,184,.16);
    --line-strong:rgba(148,163,184,.28);
    --text:#e6edf7;
    --muted:#8b9bb4;
    --faint:#64748b;
    --accent:#67e8f9;
    --accent-2:#818cf8;
    --ok:#34d399;
    --warn:#fbbf24;
    --danger:#f87171;
    --code-bg:#070d19;
    --radius:18px;
    --mono:ui-monospace,SFMono-Regular,"Cascadia Code","JetBrains Mono",Consolas,monospace;
  }
  *{box-sizing:border-box}
  html,body{height:100%}
  body{
    margin:0;
    color:var(--text);
    background:
      radial-gradient(1100px 620px at 12% -12%,rgba(56,189,248,.16),transparent 62%),
      radial-gradient(900px 520px at 92% -4%,rgba(129,140,248,.15),transparent 58%),
      var(--bg);
    font-family:"Segoe UI","PingFang SC","Microsoft YaHei",system-ui,-apple-system,sans-serif;
    -webkit-font-smoothing:antialiased;
  }
  .app{
    width:min(1080px,100%);
    height:100dvh;
    margin:0 auto;
    padding:20px 22px 16px;
    display:flex;
    flex-direction:column;
    gap:12px;
  }
  .top{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
  .brand{display:flex;align-items:center;gap:12px;min-width:0}
  .mark{
    width:44px;height:44px;border-radius:14px;display:grid;place-items:center;
    font:800 15px/1 var(--mono);color:#061018;
    background:linear-gradient(135deg,#67e8f9 0%,#38bdf8 48%,#818cf8 100%);
    box-shadow:0 10px 30px rgba(56,189,248,.22),inset 0 1px 0 rgba(255,255,255,.45);
    flex:0 0 auto;
  }
  .brand h1{margin:0;font-size:18px;letter-spacing:.01em;line-height:1.25}
  .brand p{margin:3px 0 0;color:var(--muted);font-size:12px}
  .badges{display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end}
  .badge{
    display:inline-flex;align-items:center;gap:7px;
    padding:7px 11px;border:1px solid var(--line);border-radius:999px;
    background:rgba(13,20,36,.74);color:#c7d2e5;font-size:11.5px;
    white-space:nowrap;backdrop-filter:blur(10px);
  }
  .badge .dot{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 3px rgba(52,211,153,.12)}
  .badge.model{color:#dbeafe;border-color:rgba(103,232,249,.2)}
  .badge.model .dot{background:var(--accent);box-shadow:0 0 0 3px rgba(103,232,249,.12)}
  .badge.status[data-kind="busy"] .dot{background:var(--warn);box-shadow:0 0 0 3px rgba(251,191,36,.13);animation:pulse 1s ease-in-out infinite}
  .badge.status[data-kind="error"] .dot{background:var(--danger);box-shadow:0 0 0 3px rgba(248,113,113,.13)}
  .stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
  .stat{
    position:relative;overflow:hidden;
    border:1px solid var(--line);border-radius:14px;
    background:linear-gradient(180deg,rgba(17,27,47,.9),rgba(11,18,32,.84));
    padding:10px 14px 11px;
  }
  .stat::before{
    content:"";position:absolute;inset:0 0 auto 0;height:1px;
    background:linear-gradient(90deg,transparent,rgba(103,232,249,.48),transparent);
    opacity:.65;
  }
  .stat-label{font:600 10px/1.3 var(--mono);letter-spacing:.15em;text-transform:uppercase;color:var(--muted)}
  .stat-value{margin-top:3px;font:650 19px/1.25 var(--mono);color:#f1f7ff;font-variant-numeric:tabular-nums}
  .stat-sub{margin-top:2px;font-size:10.5px;color:var(--faint);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .chat-shell{
    flex:1;min-height:0;display:flex;flex-direction:column;overflow:hidden;
    border:1px solid var(--line);border-radius:22px;
    background:linear-gradient(180deg,rgba(13,20,36,.86),rgba(8,13,24,.92));
    box-shadow:0 24px 70px rgba(0,0,0,.34),inset 0 1px 0 rgba(255,255,255,.03);
  }
  .chat{flex:1;min-height:0;overflow-y:auto;padding:22px 22px 10px;scroll-behavior:smooth}
  .chat::-webkit-scrollbar{width:10px}
  .chat::-webkit-scrollbar-thumb{background:rgba(148,163,184,.22);border:3px solid transparent;background-clip:padding-box;border-radius:999px}
  .empty{
    min-height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;
    text-align:center;gap:10px;padding:28px 14px 36px;
  }
  .orb{
    width:66px;height:66px;border-radius:22px;display:grid;place-items:center;
    font:800 20px/1 var(--mono);color:#061018;
    background:linear-gradient(135deg,#67e8f9,#818cf8);
    box-shadow:0 18px 50px rgba(56,189,248,.2);
    animation:float 5s ease-in-out infinite;
  }
  .empty h2{margin:6px 0 0;font-size:20px;letter-spacing:.01em}
  .empty p{margin:0;color:var(--muted);font-size:12.5px}
  .chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:10px;max-width:640px}
  .chip{
    border:1px solid var(--line);border-radius:999px;background:rgba(17,27,47,.7);
    color:#c7d2e5;padding:7px 12px;font-size:12px;cursor:pointer;
    transition:border-color .18s,background .18s,transform .18s;
  }
  .chip:hover{border-color:rgba(103,232,249,.42);background:rgba(23,37,62,.85);transform:translateY(-1px)}
  .msg{display:flex;align-items:flex-start;gap:10px;margin:0 0 18px;animation:rise .22s ease both}
  .msg.user{flex-direction:row-reverse}
  .avatar{
    width:30px;height:30px;border-radius:10px;display:grid;place-items:center;flex:0 0 auto;
    font:700 10.5px/1 var(--mono);color:#dbeafe;
    background:linear-gradient(135deg,rgba(30,64,175,.95),rgba(37,99,235,.9));
    border:1px solid rgba(147,197,253,.28);
  }
  .avatar.assistant{color:#061018;background:linear-gradient(135deg,#67e8f9,#818cf8);border-color:rgba(255,255,255,.2)}
  .bubble{
    max-width:min(80%,780px);border-radius:18px;padding:12px 15px;
    font-size:14.5px;line-height:1.72;overflow-wrap:anywhere;
  }
  .msg.user .bubble{
    color:#f8fbff;background:linear-gradient(145deg,#2563eb,#1d4ed8);
    border:1px solid rgba(147,197,253,.3);border-top-right-radius:6px;
    white-space:pre-wrap;
  }
  .msg.assistant .bubble{
    background:rgba(15,23,42,.86);border:1px solid var(--line);
    border-top-left-radius:6px;box-shadow:0 8px 30px rgba(0,0,0,.12);
  }
  .md p{margin:.25em 0 .8em}
  .md p:first-child{margin-top:0}
  .md p:last-child{margin-bottom:0}
  .md h1,.md h2,.md h3{margin:1em 0 .4em;line-height:1.35;color:#f1f7ff}
  .md h1{font-size:1.45em}.md h2{font-size:1.25em}.md h3{font-size:1.1em}
  .md ul,.md ol{margin:.3em 0 .8em;padding-left:1.35em}
  .md li{margin:.2em 0}
  .md blockquote{
    margin:.7em 0;padding:.35em .9em;border-left:3px solid rgba(103,232,249,.5);
    background:rgba(103,232,249,.05);color:#b9c7dc;border-radius:0 8px 8px 0;
  }
  .md hr{border:0;border-top:1px solid var(--line);margin:1em 0}
  .md a{color:#7dd3fc;text-decoration:none;border-bottom:1px solid rgba(125,211,252,.35)}
  .md a:hover{border-bottom-color:#7dd3fc}
  .md code{
    font-family:var(--mono);font-size:.9em;background:rgba(148,163,184,.14);
    border:1px solid rgba(148,163,184,.12);border-radius:5px;padding:.1em .36em;
  }
  .code-block{
    margin:12px 0;border:1px solid rgba(148,163,184,.18);border-radius:12px;
    overflow:hidden;background:var(--code-bg);
  }
  .code-head{
    display:flex;align-items:center;justify-content:space-between;gap:12px;
    padding:6px 10px;background:rgba(148,163,184,.07);border-bottom:1px solid rgba(148,163,184,.12);
    color:var(--muted);font:600 10px/1.4 var(--mono);letter-spacing:.08em;text-transform:uppercase;
  }
  .copy-btn{
    border:1px solid var(--line);border-radius:6px;background:rgba(15,23,42,.7);
    color:#b9c7dc;padding:3px 7px;font:500 10px/1.3 "Segoe UI","Microsoft YaHei",sans-serif;
    cursor:pointer;letter-spacing:0;text-transform:none;
  }
  .copy-btn:hover{border-color:rgba(103,232,249,.4);color:#e6edf7}
  .code-block pre{margin:0;padding:12px 14px;overflow:auto}
  .code-block pre code{
    display:block;background:none;border:0;border-radius:0;padding:0;
    font-size:12.5px;line-height:1.62;color:#cfe3ff;white-space:pre;
  }
  .cursor{
    display:inline-block;width:7px;height:1.05em;border-radius:2px;margin-left:2px;
    vertical-align:-.15em;background:var(--accent);animation:blink 1s steps(2,end) infinite;
  }
  .error-box{
    margin-top:8px;padding:8px 10px;border:1px solid rgba(248,113,113,.32);
    border-radius:8px;background:rgba(127,29,29,.18);color:#fecaca;font-size:12.5px;
  }
  .composer{
    border-top:1px solid var(--line);padding:11px 12px 9px;
    background:rgba(8,13,24,.82);backdrop-filter:blur(12px);
  }
  .composer-top{
    display:flex;align-items:flex-end;gap:9px;
    background:rgba(15,23,42,.94);border:1px solid var(--line);
    border-radius:16px;padding:7px 7px 7px 13px;
    transition:border-color .18s,box-shadow .18s;
  }
  .composer-top:focus-within{border-color:rgba(103,232,249,.45);box-shadow:0 0 0 3px rgba(34,211,238,.075)}
  textarea{
    flex:1;min-height:26px;max-height:160px;resize:none;border:0;outline:0;
    background:transparent;color:var(--text);padding:4px 0;
    font:400 15px/1.6 "Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
  }
  textarea::placeholder{color:#61708a}
  button{font-family:inherit}
  .send{
    display:inline-flex;align-items:center;gap:7px;border:0;border-radius:11px;
    padding:9px 13px;cursor:pointer;color:#041018;font:700 13px/1 "Segoe UI","Microsoft YaHei",sans-serif;
    background:linear-gradient(135deg,#67e8f9,#38bdf8 58%,#818cf8);
    box-shadow:0 8px 22px rgba(56,189,248,.2);
    transition:filter .18s,transform .18s,opacity .18s;
    white-space:nowrap;
  }
  .send:hover:not(:disabled){filter:brightness(1.07);transform:translateY(-1px)}
  .send:disabled{opacity:.45;cursor:not-allowed;transform:none;box-shadow:none}
  .send .kbd{font:600 9.5px/1 var(--mono);padding:3px 5px;border-radius:5px;background:rgba(4,16,24,.16)}
  .composer-bottom{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:9px;color:var(--muted);font-size:11.5px}
  .spacer{flex:1}
  .switch{display:inline-flex;align-items:center;gap:7px;cursor:pointer;user-select:none;white-space:nowrap}
  .switch input{position:absolute;opacity:0;width:1px;height:1px}
  .switch .track{
    width:31px;height:17px;border-radius:999px;background:#334155;position:relative;
    transition:background .18s;flex:0 0 auto;
  }
  .switch .track::after{
    content:"";position:absolute;top:2px;left:2px;width:13px;height:13px;border-radius:50%;
    background:#cbd5e1;transition:transform .18s,background .18s;
  }
  .switch input:checked + .track{background:rgba(56,189,248,.72)}
  .switch input:checked + .track::after{transform:translateX(14px);background:#fff}
  .switch input:focus-visible + .track{box-shadow:0 0 0 3px rgba(103,232,249,.18)}
  .switch .switch-label{color:#b9c7dc}
  .select-wrap{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
  .select-wrap select{
    appearance:none;border:1px solid var(--line);border-radius:8px;
    background:rgba(17,27,47,.9);color:#dbeafe;padding:5px 22px 5px 8px;
    font:600 11px/1.3 var(--mono);outline:0;cursor:pointer;
    background-image:linear-gradient(45deg,transparent 50%,#8b9bb4 50%),linear-gradient(135deg,#8b9bb4 50%,transparent 50%);
    background-position:calc(100% - 12px) 50%,calc(100% - 8px) 50%;
    background-size:4px 4px,4px 4px;background-repeat:no-repeat;
  }
  .select-wrap select:focus{border-color:rgba(103,232,249,.42)}
  .stop{
    border:1px solid rgba(248,113,113,.4);border-radius:9px;padding:6px 10px;
    background:rgba(127,29,29,.2);color:#fecaca;font-size:11.5px;font-weight:600;cursor:pointer;
    transition:background .18s,opacity .18s;
  }
  .stop:hover:not(:disabled){background:rgba(127,29,29,.32)}
  .stop:disabled{opacity:.35;cursor:not-allowed}
  .ghost{
    border:1px solid var(--line);border-radius:9px;padding:6px 10px;
    background:rgba(17,27,47,.6);color:#b9c7dc;font-size:11.5px;cursor:pointer;
    transition:border-color .18s,color .18s,background .18s;
  }
  .ghost:hover{border-color:var(--line-strong);color:#e6edf7;background:rgba(23,37,62,.8)}
  .hint{margin:7px 2px 0;color:#5d6b82;font-size:10.5px;text-align:center}
  .toast{
    position:fixed;left:50%;bottom:26px;transform:translate(-50%,14px);
    max-width:min(560px,88vw);padding:10px 14px;border-radius:10px;
    border:1px solid rgba(248,113,113,.35);background:rgba(40,14,20,.96);
    color:#fecaca;font-size:12.5px;box-shadow:0 16px 45px rgba(0,0,0,.4);
    opacity:0;pointer-events:none;transition:opacity .2s,transform .2s;z-index:50;
  }
  .toast.show{opacity:1;transform:translate(-50%,0)}
  @keyframes blink{0%,45%{opacity:1}50%,100%{opacity:.15}}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
  @keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
  @keyframes rise{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
  @media (max-width:720px){
    .app{padding:12px 12px 10px;gap:9px;height:100dvh}
    .mark{width:38px;height:38px;border-radius:12px;font-size:13px}
    .brand h1{font-size:16px}
    .brand p{display:none}
    .badges{gap:6px;width:100%;justify-content:flex-start}
    .badge{font-size:10px;padding:6px 9px}
    .stat{padding:8px 10px}
    .stat-value{font-size:16px}
    .stat-sub{font-size:9.5px}
    .chat{padding:14px 12px 8px}
    .bubble{max-width:88%;font-size:14px}
    .composer{padding:9px 8px 7px}
    .composer-bottom{gap:8px}
    .hint{display:none}
    .empty h2{font-size:18px}
    .chip{font-size:11px}
  }
</style>
</head>
<body>
<div class="app">
  <header class="top">
    <div class="brand">
      <div class="mark">Q4</div>
      <div>
        <h1>Qwen4 Chat</h1>
        <p>本地 35B MoE · 流式推理 · 数据不出本机</p>
      </div>
    </div>
    <div class="badges">
      <span class="badge model"><i class="dot"></i>Qwen4-35B-A3B-W4A16 • RTX 5070</span>
      <span class="badge status" id="connBadge" data-kind="busy"><i class="dot"></i><span id="connText">连接中</span></span>
    </div>
  </header>

  <section class="stats" aria-label="实时推理统计">
    <div class="stat">
      <div class="stat-label">Prefill</div>
      <div class="stat-value" id="prefillValue">—</div>
      <div class="stat-sub" id="prefillSub">等待输入</div>
    </div>
    <div class="stat">
      <div class="stat-label">Decode tok/s</div>
      <div class="stat-value" id="decodeValue">—</div>
      <div class="stat-sub" id="decodeSub">tokens / 秒</div>
    </div>
    <div class="stat">
      <div class="stat-label">L1 命中率</div>
      <div class="stat-value" id="hitValue">—</div>
      <div class="stat-sub" id="hitSub">专家缓存</div>
    </div>
  </section>

  <section class="chat-shell">
    <div class="chat" id="chat" aria-live="polite">
      <div class="empty" id="empty">
        <div class="orb">Q4</div>
        <h2>今天想聊点什么？</h2>
        <p>Qwen4-35B-A3B 已就绪，直接输入即可开始流式对话。</p>
        <div class="chips">
          <button class="chip" type="button" data-prompt="用三句话解释 MoE 混合专家模型">解释 MoE</button>
          <button class="chip" type="button" data-prompt="写一个 Python 快速排序，并解释时间复杂度">写段代码</button>
          <button class="chip" type="button" data-prompt="帮我润色一段工作周报：本周完成了推理缓存优化，首 token 延迟下降 18%。">润色周报</button>
        </div>
      </div>
    </div>

    <div class="composer">
      <div class="composer-top">
        <textarea id="input" rows="1" placeholder="输入消息…（Enter 发送，Shift+Enter 换行）" autocomplete="off"></textarea>
        <button class="send" id="send" type="button">发送 <span class="kbd">Enter</span></button>
      </div>
      <div class="composer-bottom">
        <label class="switch" title="开启后先进行 Thinking 推理，速度会变慢">
          <input type="checkbox" id="thinking"/>
          <span class="track"></span>
          <span class="switch-label">Thinking</span>
        </label>
        <label class="select-wrap">
          <span>Max tokens</span>
          <select id="maxTokens" aria-label="最大生成 token 数">
            <option value="128">128</option>
            <option value="256" selected>256</option>
            <option value="512">512</option>
          </select>
        </label>
        <div class="spacer"></div>
        <button class="stop" id="stop" type="button" disabled>停止</button>
        <button class="ghost" id="clear" type="button">清空对话</button>
      </div>
      <p class="hint">Enter 发送 · Shift + Enter 换行 · 流式输出 · 全程本地</p>
    </div>
  </section>
</div>

<div class="toast" id="toast" role="status" aria-live="polite"></div>

<script>
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const chat = $("chat");
  const input = $("input");
  const sendBtn = $("send");
  const stopBtn = $("stop");
  const clearBtn = $("clear");
  const thinking = $("thinking");
  const maxTokens = $("maxTokens");
  const connBadge = $("connBadge");
  const connText = $("connText");
  const prefillValue = $("prefillValue");
  const prefillSub = $("prefillSub");
  const decodeValue = $("decodeValue");
  const decodeSub = $("decodeSub");
  const hitValue = $("hitValue");
  const hitSub = $("hitSub");
  const toast = $("toast");
  const initialEmpty = $("empty");
  const emptyHTML = initialEmpty ? initialEmpty.outerHTML : "";

  const state = {
    messages: [],
    streaming: false,
    controller: null,
    generation: 0,
    composing: false,
    raw: "",
    answered: false,
    stopRequested: false,
    hadError: false,
  };
  let toastTimer = 0;

  // ------------------------------------------------------------ rendering
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[ch]));
  }

  function inline(text) {
    let out = escapeHtml(text);
    const codes = [];
    out = out.replace(/`([^`\n]+)`/g, (_, code) => {
      codes.push(code);
      return "\u0000" + (codes.length - 1) + "\u0000";
    });
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    out = out.replace(/\u0000(\d+)\u0000/g, (_, i) => "<code>" + codes[Number(i)] + "</code>");
    return out;
  }

  function renderBlocks(text) {
    const lines = String(text ?? "").split("\n");
    let html = "";
    let paragraph = [];
    let list = null;
    let quote = [];

    const flushParagraph = () => {
      if (!paragraph.length) return;
      html += "<p>" + paragraph.map(inline).join("<br>") + "</p>";
      paragraph = [];
    };
    const flushList = () => {
      if (!list) return;
      html += "<" + list.tag + ">" + list.items.map((item) => "<li>" + inline(item) + "</li>").join("") + "</" + list.tag + ">";
      list = null;
    };
    const flushQuote = () => {
      if (!quote.length) return;
      html += "<blockquote>" + quote.map(inline).join("<br>") + "</blockquote>";
      quote = [];
    };
    const flushAll = () => {
      flushParagraph();
      flushList();
      flushQuote();
    };

    for (const rawLine of lines) {
      const line = rawLine.replace(/\s+$/, "");
      if (!line.trim()) {
        flushAll();
        continue;
      }
      let match;
      if ((match = line.match(/^(#{1,3})\s+(.*)$/))) {
        flushAll();
        const level = match[1].length;
        html += "<h" + level + ">" + inline(match[2]) + "</h" + level + ">";
        continue;
      }
      if (/^(?:---+|\*\*\*+)$/.test(line.trim())) {
        flushAll();
        html += "<hr/>";
        continue;
      }
      if ((match = line.match(/^>\s?(.*)$/))) {
        flushParagraph();
        flushList();
        quote.push(match[1]);
        continue;
      }
      if ((match = line.match(/^\s*[-*+]\s+(.*)$/))) {
        flushParagraph();
        flushQuote();
        if (!list || list.tag !== "ul") {
          flushList();
          list = { tag: "ul", items: [] };
        }
        list.items.push(match[1]);
        continue;
      }
      if ((match = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushParagraph();
        flushQuote();
        if (!list || list.tag !== "ol") {
          flushList();
          list = { tag: "ol", items: [] };
        }
        list.items.push(match[1]);
        continue;
      }
      flushList();
      flushQuote();
      paragraph.push(line);
    }
    flushAll();
    return html;
  }

  function renderMarkdown(text) {
    const parts = String(text ?? "").split("```");
    let html = "";
    for (let i = 0; i < parts.length; i += 1) {
      if (i % 2 === 0) {
        if (parts[i].trim()) html += renderBlocks(parts[i]);
        continue;
      }
      let body = parts[i];
      let language = "";
      const newline = body.indexOf("\n");
      if (newline >= 0) {
        const firstLine = body.slice(0, newline).trim();
        if (firstLine && !firstLine.includes(" ")) language = firstLine;
        body = body.slice(newline + 1);
      } else {
        language = body.trim();
        body = "";
      }
      body = body.replace(/\n$/, "");
      html += '<div class="code-block"><div class="code-head"><span>' +
        escapeHtml(language || "code") +
        '</span><button type="button" class="copy-btn">复制</button></div><pre><code>' +
        escapeHtml(body) + "</code></pre></div>";
    }
    return html;
  }

  function renderAssistant(body, text, streaming) {
    body.innerHTML = renderMarkdown(text) +
      (streaming ? '<span class="cursor" aria-hidden="true"></span>' : "");
  }

  function isNearBottom() {
    return chat.scrollHeight - chat.scrollTop - chat.clientHeight < 130;
  }

  function scrollToBottom(force) {
    if (force || isNearBottom()) chat.scrollTop = chat.scrollHeight;
  }

  function removeEmpty() {
    const empty = $("empty");
    if (empty) empty.remove();
  }

  function appendMessage(role, text) {
    removeEmpty();
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;
    const avatar = document.createElement("div");
    avatar.className = "avatar " + role;
    avatar.textContent = role === "user" ? "你" : "Q4";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    const body = document.createElement("div");
    body.className = role === "user" ? "user-text" : "md";
    if (role === "user") body.textContent = text;
    else renderAssistant(body, text, false);
    bubble.appendChild(body);
    wrap.appendChild(avatar);
    wrap.appendChild(bubble);
    chat.appendChild(wrap);
    scrollToBottom(true);
    return { wrap, bubble, body };
  }

  // ------------------------------------------------------------- statuses
  function setStatus(text, kind) {
    connText.textContent = text;
    connBadge.dataset.kind = kind || "ready";
  }

  function setBusy(busy) {
    state.streaming = busy;
    sendBtn.disabled = busy;
    stopBtn.disabled = !busy;
    input.focus({ preventScroll: true });
  }

  function showToast(message) {
    toast.textContent = message;
    toast.classList.add("show");
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => toast.classList.remove("show"), 4200);
  }

  function percentage(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return ((number <= 1 ? number * 100 : number)).toFixed(1) + "%";
  }

  function resetStats() {
    prefillValue.textContent = "—";
    prefillSub.textContent = "等待输入";
    decodeValue.textContent = "—";
    decodeSub.textContent = "tokens / 秒";
    hitValue.textContent = "—";
    hitSub.textContent = "专家缓存";
  }

  function updateMeta(event) {
    if (Number.isFinite(Number(event.prefill_ms))) {
      prefillValue.textContent = Math.round(Number(event.prefill_ms)) + " ms";
    }
    if (Number.isFinite(Number(event.prompt_len))) {
      prefillSub.textContent = Number(event.prompt_len) + " prompt tokens";
    }
  }

  function updateTokenStats(event) {
    const rate = Number(event.tok_s);
    if (Number.isFinite(rate) && rate > 0) {
      decodeValue.textContent = rate.toFixed(1);
      decodeSub.textContent = "第 " + (Number(event.step) + 1) + " 个 token";
    }
    if (Number.isFinite(Number(event.hit_rate))) {
      hitValue.textContent = percentage(event.hit_rate);
      hitSub.textContent = "L1 命中率";
    }
  }

  function updateDoneStats(event) {
    const rate = Number(event.tok_s);
    decodeValue.textContent = Number.isFinite(rate) && rate > 0 ? rate.toFixed(1) : "—";
    const steady = Number(event.steady_tok_s);
    decodeSub.textContent = Number.isFinite(steady) && steady > 0
      ? "steady " + steady.toFixed(1) + " tok/s"
      : (Number(event.decode_tokens) || 0) + " decode tokens";
    if (Number.isFinite(Number(event.hit_rate))) {
      hitValue.textContent = percentage(event.hit_rate);
      hitSub.textContent = "L1 命中率";
    }
  }

  // --------------------------------------------------------------- stream
  function parseFrame(frame) {
    const data = frame.split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return null;
    try {
      return JSON.parse(data);
    } catch (error) {
      return null;
    }
  }

  async function sendMessage() {
    if (state.streaming) return;
    const text = input.value.trim();
    if (!text) return;

    const generation = ++state.generation;
    state.raw = "";
    state.answered = false;
    state.stopRequested = false;
    state.hadError = false;
    state.messages.push({ role: "user", content: text });

    appendMessage("user", text);
    input.value = "";
    resizeInput();

    const assistant = appendMessage("assistant", "");
    assistant.body.innerHTML = '<span class="cursor" aria-hidden="true"></span>';
    state.controller = new AbortController();
    setBusy(true);
    setStatus("正在生成", "busy");

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: state.messages,
          max_new_tokens: Number(maxTokens.value),
          enable_thinking: thinking.checked,
        }),
        signal: state.controller.signal,
      });

      if (!response.ok) {
        let detail = "HTTP " + response.status;
        try {
          const payload = await response.json();
          if (payload && payload.detail) {
            detail = typeof payload.detail === "string"
              ? payload.detail
              : JSON.stringify(payload.detail);
          }
        } catch (error) { /* keep HTTP status */ }
        throw new Error(detail);
      }
      if (!response.body) throw new Error("当前浏览器不支持流式读取");

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const handle = (frame) => {
        if (generation !== state.generation) return;
        const event = parseFrame(frame);
        if (!event) return;

        if (event.type === "meta") {
          updateMeta(event);
          setStatus("生成中", "busy");
        } else if (event.type === "token") {
          state.raw += String(event.delta || "");
          renderAssistant(assistant.body, state.raw, true);
          updateTokenStats(event);
          scrollToBottom(false);
        } else if (event.type === "done") {
          state.answered = true;
          if (typeof event.text === "string") state.raw = event.text;
          renderAssistant(assistant.body, state.raw, false);
          updateDoneStats(event);
          setStatus(state.stopRequested ? "已停止" : "完成", "ready");
          scrollToBottom(false);
        } else if (event.type === "error") {
          throw new Error(event.message || "生成失败");
        }
      };

      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        let boundary;
        while ((boundary = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          handle(frame);
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) handle(buffer);
    } catch (error) {
      if (error && error.name === "AbortError") {
        if (generation === state.generation) setStatus("已停止", "ready");
      } else {
        state.hadError = true;
        if (generation === state.generation) {
          setStatus("出错了", "error");
          const message = (error && error.message) ? error.message : String(error);
          showToast(message);
          assistant.body.innerHTML = renderMarkdown(state.raw) +
            '<div class="error-box">请求失败：' + escapeHtml(message) + "</div>";
        }
      }
    } finally {
      if (generation === state.generation) {
        state.controller = null;
        setBusy(false);
        if (state.raw) {
          state.messages.push({ role: "assistant", content: state.raw });
          renderAssistant(assistant.body, state.raw, false);
        } else if (!state.hadError) {
          assistant.wrap.remove();
          if (state.messages.length &&
              state.messages[state.messages.length - 1].role === "user") {
            state.messages.pop();
          }
        }
        if (!state.answered && !state.hadError) {
          setStatus(state.stopRequested ? "已停止" : "就绪", "ready");
        }
      }
    }
  }

  async function stopGeneration() {
    if (!state.streaming) return;
    state.stopRequested = true;
    stopBtn.disabled = true;
    setStatus("正在停止", "busy");
    try {
      await fetch("/api/stop", { method: "POST" });
    } catch (error) {
      showToast("停止请求未送达，正在断开连接");
      if (state.controller) state.controller.abort();
    }
  }

  function clearConversation() {
    if (state.streaming) {
      state.generation += 1;
      state.stopRequested = true;
      fetch("/api/stop", { method: "POST" }).catch(() => {});
      if (state.controller) state.controller.abort();
      state.streaming = false;
      state.controller = null;
      setBusy(false);
    }
    state.messages = [];
    state.raw = "";
    state.answered = false;
    state.hadError = false;
    chat.innerHTML = emptyHTML;
    resetStats();
    setStatus("就绪", "ready");
    input.value = "";
    resizeInput();
    input.focus();
  }

  function resizeInput() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }

  // --------------------------------------------------------------- events
  sendBtn.addEventListener("click", sendMessage);
  stopBtn.addEventListener("click", stopGeneration);
  clearBtn.addEventListener("click", clearConversation);

  input.addEventListener("input", resizeInput);
  input.addEventListener("compositionstart", () => { state.composing = true; });
  input.addEventListener("compositionend", () => { state.composing = false; });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey &&
        !event.isComposing && !state.composing) {
      event.preventDefault();
      sendMessage();
    }
  });

  chat.addEventListener("click", async (event) => {
    const chip = event.target.closest("[data-prompt]");
    if (chip) {
      input.value = chip.dataset.prompt || "";
      resizeInput();
      input.focus();
      return;
    }
    const copy = event.target.closest(".copy-btn");
    if (copy) {
      const block = copy.closest(".code-block");
      const code = block ? block.querySelector("code") : null;
      if (!code) return;
      try {
        await navigator.clipboard.writeText(code.textContent || "");
        copy.textContent = "已复制";
        window.setTimeout(() => { copy.textContent = "复制"; }, 1400);
      } catch (error) {
        showToast("复制失败，请手动选择代码");
      }
    }
  });

  setStatus("就绪", "ready");
  resizeInput();
  input.focus();
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _browse_url(host: str, port: int) -> str:
    shown = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
    if ":" in shown and not shown.startswith("["):
        shown = "[" + shown + "]"
    return f"http://{shown}:{port}"


def _gpu_burn(seconds: float) -> None:
    if seconds <= 0:
        return
    try:
        import torch
    except ImportError:
        print("[chat] torch unavailable; skipping GPU burn", file=sys.stderr, flush=True)
        return
    if not torch.cuda.is_available():
        print("[chat] CUDA unavailable; skipping GPU burn", file=sys.stderr, flush=True)
        return

    print(f"[chat] warming GPU clocks for {seconds:.1f}s ...", flush=True)
    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    deadline = time.perf_counter() + float(seconds)
    try:
        while time.perf_counter() < deadline:
            for _ in range(20):
                a = a @ b
            torch.cuda.synchronize()
    finally:
        del a, b
        torch.cuda.empty_cache()


def _load_runtime(model_dir: str, args: argparse.Namespace):
    from moe_cache import load_qwen4
    from moe_cache.qwen4_tokenizer import load_qwen4_tokenizer

    print(f"[chat] loading tokenizer from {model_dir}", flush=True)
    tokenizer = load_qwen4_tokenizer(model_dir)
    l2_bytes = int(args.l2_gb * 1e9) if args.l2_gb and args.l2_gb > 0 else None

    print(
        f"[chat] loading model (L1={args.l1_slots}, "
        f"L2={args.l2_gb:.1f} GB, pin_l2={args.pin_l2}, "
        f"native_cuda={args.native_cuda}) ...",
        flush=True,
    )
    started = time.perf_counter()
    adapter = load_qwen4(
        model_dir,
        device="cuda",
        l1_slots=args.l1_slots,
        l2_bytes=l2_bytes,
        pin_l2=args.pin_l2,
        native_cuda=args.native_cuda,
        cpu_embed=True,
        fused_experts=True,
        compile_core=True,
    )
    print(f"[chat] model loaded in {time.perf_counter() - started:.1f}s", flush=True)
    return adapter, tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Streaming web chat for Qwen4-35B-A3B (single model load).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Qwen4 checkpoint directory")
    parser.add_argument("--host", default="127.0.0.1", help="bind address")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    parser.add_argument("--l1-slots", type=int, default=620, help="L1 expert slots")
    parser.add_argument("--l2-gb", type=float, default=17.0, help="L2 arena size in GB (<=0 = auto)")
    parser.add_argument(
        "--pin-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pin the L2 host arena for faster H2D copies",
    )
    parser.add_argument(
        "--native-cuda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use fused int4 CUDA GEMV kernels",
    )
    parser.add_argument(
        "--gpu-burn-s",
        type=float,
        default=2.0,
        help="GPU clock warm-up before serving (0 disables)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="run a fast offline demo without loading the 35B checkpoint",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.port < 1 or args.port > 65535:
        raise SystemExit("--port must be between 1 and 65535")
    if args.l1_slots < 1:
        raise SystemExit("--l1-slots must be >= 1")

    adapter = tokenizer = None
    if args.mock:
        print("[chat] MOCK mode: no checkpoint is loaded", flush=True)
    else:
        if not Path(args.model_dir).exists():
            raise SystemExit(f"model directory not found: {args.model_dir}")
        adapter, tokenizer = _load_runtime(args.model_dir, args)
        _gpu_burn(args.gpu_burn_s)

    url = _browse_url(args.host, args.port)
    app = create_chat_app(
        adapter,
        tokenizer,
        mock=args.mock,
        announce_url=url,
    )

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("uvicorn is required: python -m pip install uvicorn") from exc

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        access_log=False,
    )
    server = uvicorn.Server(config)
    try:
        server.run()
    except KeyboardInterrupt:  # pragma: no cover - interactive Ctrl-C
        print("\n[chat] interrupted", flush=True)
    return 0 if server.started else 1


if __name__ == "__main__":
    raise SystemExit(main())
