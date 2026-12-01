#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""OpenAI Chat Completions in front of `inkling_serve`, for piccosta or any client.

    serve_chat.py [--host H] [--port P] [--model-directory DIR] [--model-id NAME] -- <inkling_serve flags>

Everything after `--` goes to inkling_serve as written: which fit, which dense file, the drafter,
the context size, the session store. This script adds --stop-token. It needs `tokenizers` and
`jinja2`. inkling_serve is built by `make -C runtime_hip -f serve.mk`.

One engine holds the card and serves several requests at once, as many as its --streams: every
pass of the model carries a token of each reply being written and what room is left of the prompts
going in. A request past that number waits for a place. The engine keeps conversations between
requests (on the card, in host memory and on disk: see session_hip.cuh), so a request only
prefills what no earlier one has. It picks the most likely token every time: temperature and the
other sampling fields are read and ignored. The model's vision tower is not in the engine, so
image parts are refused.
"""
import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.sandbox
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

# The port when neither --port nor INKLING_SERVE_PORT names one. Nothing else on the workstation
# listened on it on 2026-11-30.
DEFAULT_PORT = 8642
# The reply length when a request names none: piccosta's own default for a model that states none.
DEFAULT_MAX_NEW_TOKENS = 16384
# How often a streaming request is told that its prompt is going in or that it waits for a place
# in the engine. piccosta drops a request that has sent it nothing for 300 s (its HEADER_TIMEOUT
# and BODY_IDLE_TIMEOUT), and a long prompt behind others can take longer than that.
NOTICE_SECONDS = 5
# How long a request the engine has no place for waits before it asks again: a place frees when
# another reply ends, which the engine says in the pass it happens.
BUSY_RETRY_SECONDS = 0.25
# Context left unused past a reply: a drafter step writes up to 8 positions before it knows how
# many it keeps, and inkling_serve takes no prompt that leaves fewer.
CONTEXT_MARGIN_TOKENS = 16

# The model's reply format, from the weights directory's chat_template.jinja and the
# response_template of its tokenizer_config.json. A reply is a run of messages, each
# <|message_model|>[tool name]<kind>body<|end_message|>, and after the last one the end-of-turn
# token. The kind token says which field of the answer the body belongs to.
MESSAGE_MODEL = "<|message_model|>"
END_MESSAGE = "<|end_message|>"
FIELD_OF_KIND = {
    "<|content_thinking|>": "reasoning_content",
    "<|content_text|>": "content",
    "<|content_tool_error|>": "content",
    "<|content_invoke_tool_text|>": "content",
    "<|content_invoke_tool_json|>": "tool_call",
}


class GenerationBlock(jinja2.ext.Extension):
    """`{% generation %}`, which Hugging Face templates put around the assistant's text to mark it
    for training masks. Rendering a prompt only needs the text inside it."""

    tags = {"generation"}

    def parse(self, parser):
        line_number = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(line_number)

    def _body(self, caller):
        return caller()


def load_chat_template(path):
    """Compile the model's chat template the way transformers does (its _compile_jinja_template):
    the same whitespace settings, a tojson that takes sort_keys and separators and leaves `<`
    alone, and raise_exception. Input: the template file. Output: the compiled template."""

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    environment = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[GenerationBlock, jinja2.ext.loopcontrols]
    )
    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = raise_exception
    return environment.from_string(path.read_text())


def template_messages(messages):
    """A request's messages as the template reads them. `developer` is OpenAI's newer name for the
    system role, and a tool call's arguments arrive as JSON text where the template wants the
    object. Raises ValueError for a content part that is not text."""
    converted = []
    for message in messages:
        message = dict(message)
        if message.get("role") == "developer":
            message["role"] = "system"
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if isinstance(part, dict) and part.get("type", "text") not in ("text", "input_text"):
                    raise ValueError(f"this engine reads text only, not a {part['type']} part")
        if message.get("tool_calls"):
            message["tool_calls"] = [
                {**call, "function": {**call["function"], "arguments": json.loads(call["function"].get("arguments") or "{}")}}
                for call in message["tool_calls"]
            ]
        converted.append(message)
    return converted


class Engine:
    """The inkling_serve child, its line protocol (see SessionServer::run in session_hip.cuh),
    and the one thread that speaks it. Requests ask through `commands` and hear through a queue
    of their own."""

    def __init__(self, command):
        # Its load report comes first; READY carries the context it serves. RETRY means the model
        # is in but the desktop would be left less than its reserve: the engine names the context
        # that fits and ends, and it is started again with that (the later flag wins). Twice at
        # most: the desktop can take more between two starts, but not without end.
        for attempt in range(3):
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            fits = None
            for line in self.process.stdout:
                print(line, end="", flush=True)
                if line.startswith("READY"):
                    facts = dict(word.split("=") for word in line.split()[1:])
                    self.max_context, self.stream_count = int(facts["max_ctx"]), int(facts["streams"])
                    self.commands, self.listeners = queue.Queue(), {}
                    threading.Thread(target=self.pump, daemon=True).start()
                    return
                if line.startswith("RETRY"):
                    fits = line.split("max_ctx=")[1].strip()
            self.process.wait()
            if fits is None:
                break
            command = [*command, "--max-ctx", fits]
        raise SystemExit("inkling_serve ended before it was ready")

    def ask(self, request):
        """Send one request line. Output: the reply's words. Ends the server when the engine is
        gone: nothing can be answered without it, and the unit should show as failed."""
        try:
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
            reply = self.process.stdout.readline().split()
        except BrokenPipeError:
            reply = []
        if not reply:
            print("inkling_serve ended", flush=True)
            os._exit(1)
        return reply

    def fail_all(self, why):
        """The engine answered ERROR: it has emptied every slot, so no stream goes on."""
        for listener in self.listeners.values():
            listener.put(("error", why))
        self.listeners.clear()

    def pump(self):
        """The engine's side of every request, in one thread: what requests ask (to be opened,
        to be closed), then one pass of the model, again and again while any stream is open, and
        nothing while none is. `listeners` maps an open stream to the queue its request reads:
        ("opened", tokens kept), ("busy",), ("prefill", tokens in), ("tokens", ids),
        ("end", "stop" | "length"), ("error", why)."""
        while True:
            try:
                command = self.commands.get(block=not self.listeners)
            except queue.Empty:
                command = None
            while command is not None:
                if command[0] == "close":
                    if self.listeners.pop(command[1], None):
                        self.ask(f"CLOSE {command[1]}")
                else:
                    _, stream, listener, max_new_tokens, marks, prompt_ids = command
                    reply = self.ask(f"OPEN {stream} {max_new_tokens} {','.join(map(str, marks)) or 0} " + ",".join(map(str, prompt_ids)))
                    if reply[0] == "OPENED":
                        self.listeners[stream] = listener
                        listener.put(("opened", int(reply[2])))
                    elif reply[0] == "BUSY":
                        listener.put(("busy",))
                    else:
                        listener.put(("error", " ".join(reply[2:] if reply[0] == "REFUSED" else reply[1:])))
                        if reply[0] == "ERROR":
                            self.fail_all(" ".join(reply[1:]))
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    command = None
            if not self.listeners:
                continue
            reply = self.ask("STEP")
            if reply[0] == "ERROR":
                self.fail_all(" ".join(reply[1:]))
            for event in reply[1:] if reply[0] == "STEP" else ():
                kind, stream, value = event.split(":")[:3]
                listener = self.listeners.get(int(stream))
                if listener is None:
                    continue
                if kind == "P":
                    listener.put(("prefill", int(value)))
                elif kind == "T":
                    listener.put(("tokens", [int(word) for word in value.split(",")]))
                else:
                    listener.put(("end", value))
                    del self.listeners[int(stream)]


def generate(prompt_ids, marks, max_new_tokens):
    """Run one request on the engine and sort its tokens into the fields of an answer.
    Input: the rendered prompt's ids, the token counts the engine should keep a stop at on the
    way (see marks_of), and the most tokens to generate, which the engine holds the reply to: it
    never commits a token this reply does not carry, so the conversation it keeps is exactly the
    one the client has. Yields, in order: ("waiting",) each time the engine has no place for the
    request yet; ("prefill", tokens in, tokens) while the prompt goes in; ("content" |
    "reasoning_content", text) and ("tool_call", OpenAI tool call) as the reply comes; last
    ("finish", reason, usage). Tokens outside any message, or a kind token this does not know,
    come out as content with their literal text, so a model that has lost the format is seen and
    not hidden. A caller that stops reading closes the stream, and the engine stops working on it."""
    stream, listener = next(stream_numbers), queue.Queue()
    field, header, body, decoder = "content", "", "", DecodeStream(skip_special_tokens=False)
    generated, tool_calls, finish_reason, kept = 0, 0, None, None
    try:
        while kept is None:
            engine.commands.put(("open", stream, listener, max_new_tokens, marks, prompt_ids))
            kind, *values = listener.get()
            if kind == "error":
                raise RuntimeError(values[0])
            if kind == "opened":
                kept = values[0]
            else:
                yield ("waiting",)
                time.sleep(BUSY_RETRY_SECONDS)
        yield "prefill", kept, len(prompt_ids)
        while finish_reason is None:
            kind, *values = listener.get()
            if kind == "error":
                raise RuntimeError(values[0])
            if kind == "prefill":
                yield "prefill", values[0], len(prompt_ids)
                continue
            if kind == "end":
                # The engine ends a stream at the end-of-turn token, which the loop below has
                # seen by now, or when the reply has all the tokens asked for.
                finish_reason = "length"
                break
            for token in values[0]:
                generated += 1
                if token == end_of_turn:
                    finish_reason = "tool_calls" if tool_calls else "stop"
                    break
                if token == message_model:
                    # What follows up to the kind token is the message's name: a tool's, or nothing.
                    field, body = "header", ""
                elif token in field_of_kind:
                    field, header, body = field_of_kind[token], body, ""
                elif token == end_message:
                    if field == "tool_call":
                        # The body is {"name": ..., "args": {...}}. A body that does not parse goes
                        # out as it is under the header's name, for the client to report.
                        try:
                            call = json.loads(body)
                            name, arguments = call["name"], json.dumps(call.get("args", {}))
                        except (ValueError, KeyError, TypeError):
                            name, arguments = header.strip(), body
                        yield "tool_call", {"index": tool_calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                            "function": {"name": name, "arguments": arguments}}
                        tool_calls += 1
                    field, body = "content", ""
                else:
                    # None while the bytes so far stop in the middle of a character.
                    piece = decoder.step(tokenizer, token)
                    if piece and field in ("content", "reasoning_content"):
                        yield field, piece
                    elif piece:
                        body += piece
                    continue
                decoder = DecodeStream(skip_special_tokens=False)
    finally:
        # Harmless when the engine has ended the stream itself.
        engine.commands.put(("close", stream))
    if field == "tool_call" and body:
        yield "content", body
    yield "finish", finish_reason, {
        "prompt_tokens": len(prompt_ids), "completion_tokens": generated, "total_tokens": len(prompt_ids) + generated,
        "prompt_tokens_details": {"cached_tokens": kept},
    }


def marks_of(messages, tools, reasoning_effort, prompt_ids):
    """Where in a prompt the engine should checkpoint, as token counts, so that a later prompt
    which is the same up to there starts there. Two places, both found by rendering:
    where the template's thinking-effort line begins, which is the end of the tool list and system
    prompt that every conversation of a session type shares, whatever its thinking level; and
    where the newest message begins, which a new turn or an edit of that message shares.
    Input: the template's messages and the prompt's ids. Output: the counts, rising. They are
    hints: a mark in an odd place costs a checkpoint, never a wrong token."""
    def ids_of(some_messages, some_tools):
        return tokenizer.encode(template.render(messages=some_messages, tools=some_tools, reasoning_effort=reasoning_effort),
                                add_special_tokens=False).ids

    marks = set()
    # With no message and no tool the template renders the effort line alone.
    effort_line = ids_of([], None)
    for at in range(len(prompt_ids) - len(effort_line) + 1 if effort_line else 0):
        if prompt_ids[at] == effort_line[0] and prompt_ids[at:at + len(effort_line)] == effort_line:
            marks.add(at)
            break
    earlier_ids = ids_of(messages[:-1], tools)
    marks.add(next((at for at, (ours, theirs) in enumerate(zip(prompt_ids, earlier_ids)) if ours != theirs),
                   min(len(prompt_ids), len(earlier_ids))))
    return sorted(marks)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *arguments):
        pass  # answer() prints one line per request with what matters

    def send_json(self, status, body):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self.send_json(200, {"object": "list", "data": [
                {"id": options.model_id, "object": "model", "owned_by": "local", "context_length": engine.max_context}]})
        else:
            self.send_json(404, {"error": {"message": "only /v1/models and /v1/chat/completions are served"}})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self.send_json(404, {"error": {"message": "only /v1/models and /v1/chat/completions are served"}})
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            messages = template_messages(request["messages"])
            rendered = template.render(messages=messages, tools=request.get("tools"), reasoning_effort=request.get("reasoning_effort"))
            prompt_ids = tokenizer.encode(rendered, add_special_tokens=False).ids
            marks = marks_of(messages, request.get("tools"), request.get("reasoning_effort"), prompt_ids)
        except (KeyError, ValueError, TypeError, AttributeError, jinja2.TemplateError) as error:
            return self.send_json(400, {"error": {"message": f"{type(error).__name__}: {error}", "type": "invalid_request_error"}})
        room = engine.max_context - CONTEXT_MARGIN_TOKENS - len(prompt_ids)
        if room < 1:
            # OpenAI's wording and code: what clients match on to compact the conversation and ask
            # again (piccosta's retry.rs: "maximum context length is \d+ tokens").
            return self.send_json(400, {"error": {
                "message": f"This model's maximum context length is {engine.max_context} tokens. "
                           f"However, your messages resulted in {len(prompt_ids)} tokens.",
                "type": "invalid_request_error", "code": "context_length_exceeded"}})
        wanted = request.get("max_completion_tokens") or request.get("max_tokens") or DEFAULT_MAX_NEW_TOKENS
        self.close_connection = True
        self.answer(prompt_ids, marks, min(int(wanted), room), bool(request.get("stream")))

    def answer(self, prompt_ids, marks, max_new_tokens, streaming):
        """Generate and send the answer: server-sent chunks as the tokens come when streaming,
        else one JSON body at the end. While it waits for a place in the engine or its prompt
        goes in, a streaming client gets a comment line every few seconds, which keeps its idle
        timer quiet and is how a client that left is noticed."""
        identifier, created, started = "chatcmpl-" + uuid.uuid4().hex, int(time.time()), time.monotonic()
        message = {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": []}
        finish_reason, usage, first_token_at, kept, noticed_at = "error", {}, None, None, 0.0
        try:
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            for kind, *values in generate(prompt_ids, marks, max_new_tokens):
                if kind in ("waiting", "prefill"):
                    # The first prefill item says how much of the prompt the engine already had.
                    if kind == "prefill" and kept is None:
                        kept = values[0]
                    if time.monotonic() - noticed_at < NOTICE_SECONDS:
                        continue
                    noticed_at = time.monotonic()
                    frame = b": waiting for the engine\n\n" if kind == "waiting" else f": prompt {values[0]}/{values[1]}\n\n".encode()
                else:
                    first_token_at = first_token_at or time.monotonic()
                    if kind == "finish":
                        finish_reason, usage = values
                        delta = {}
                    elif kind == "tool_call":
                        message["tool_calls"].append(values[0])
                        delta = {"tool_calls": [values[0]]}
                    else:
                        message[kind] += values[0]
                        delta = {kind: values[0]}
                    chunk = {"id": identifier, "object": "chat.completion.chunk", "created": created, "model": options.model_id,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason if kind == "finish" else None}]}
                    if kind == "finish":
                        chunk["usage"] = usage
                    frame = b"data: " + json.dumps(chunk).encode() + b"\n\n"
                if streaming:
                    self.wfile.write(frame)
                    self.wfile.flush()
            if streaming:
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                message = {key: value for key, value in message.items() if value or key in ("role", "content")}
                self.send_json(200, {"id": identifier, "object": "chat.completion", "created": created, "model": options.model_id,
                                     "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}], "usage": usage})
        except (BrokenPipeError, ConnectionResetError):
            finish_reason = "client left"
        except RuntimeError as error:
            finish_reason = f"engine error: {error}"
            if streaming:
                self.wfile.write(b"data: " + json.dumps({"error": {"message": str(error)}}).encode() + b"\n\n")
            else:
                self.send_json(500, {"error": {"message": str(error)}})
        ended = time.monotonic()
        generated = usage.get("completion_tokens", 0)
        decode_seconds = ended - (first_token_at or ended)
        print(f"prompt {len(prompt_ids)} tok ({kept} kept) in {(first_token_at or ended) - started:.2f} s | "
              f"{generated} tok in {decode_seconds:.2f} s" + (f" = {generated / decode_seconds:.1f} tok/s" if decode_seconds > 0 else "")
              + f" | {finish_reason}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=os.environ.get("INKLING_SERVE_HOST", "127.0.0.1"),
                        help="address to listen on (INKLING_SERVE_HOST, default loopback: there is no authentication)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("INKLING_SERVE_PORT", DEFAULT_PORT)),
                        help=f"port to listen on (INKLING_SERVE_PORT, default {DEFAULT_PORT})")
    parser.add_argument("--model-directory", type=Path, default=os.environ.get("INKLING_WEIGHTS_DIRECTORY_HERE"),
                        help="directory with tokenizer.json, tokenizer_config.json and chat_template.jinja (INKLING_WEIGHTS_DIRECTORY_HERE)")
    parser.add_argument("--model-id", default="inkling-2-mini", help="the model name clients see")
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parent / "inkling_serve",
                        help="the inkling_serve binary (default: the one beside this script)")
    arguments = sys.argv[1:]
    split = arguments.index("--") if "--" in arguments else len(arguments)
    options = parser.parse_args(arguments[:split])
    engine_arguments = arguments[split + 1:]
    if options.model_directory is None:
        parser.error("name the weights directory with --model-directory or INKLING_WEIGHTS_DIRECTORY_HERE")

    tokenizer = Tokenizer.from_file(str(options.model_directory / "tokenizer.json"))
    template = load_chat_template(options.model_directory / "chat_template.jinja")
    end_of_turn_text = json.loads((options.model_directory / "tokenizer_config.json").read_text())["eos_token"]
    end_of_turn, message_model, end_message = (tokenizer.token_to_id(text) for text in (end_of_turn_text, MESSAGE_MODEL, END_MESSAGE))
    field_of_kind = {tokenizer.token_to_id(text): field for text, field in FIELD_OF_KIND.items()}

    engine = Engine([str(options.engine), *engine_arguments, "--stop-token", str(end_of_turn)])
    stream_numbers = itertools.count(1)
    server = ThreadingHTTPServer((options.host, options.port), Handler)
    print(f"serving {options.model_id} ({engine.max_context} tokens of context, {engine.stream_count} requests at once) "
          f"on http://{options.host}:{options.port}/v1", flush=True)
    server.serve_forever()
