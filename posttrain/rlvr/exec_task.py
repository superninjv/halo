"""Single-turn research tool tasks. Only interpret literal lookups; never run proposed code."""

import ast
import json
import random
import re
from dataclasses import dataclass

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run Python in the persistent session. Only printed output returns. read(path) returns file text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "lang": {"type": "string", "enum": ["python", "bash", "js"]},
                    "restart": {"type": "boolean"},
                },
                "required": ["code"],
            },
        },
    }
]
# The template can emit one reasoning message before the action, never after it.
TURN = re.compile(
    r"(?:<\|message_model\|><\|content_thinking\|>(?:(?!<\|).)*<\|end_message\|>)?"
    r"<\|message_model\|>exec<\|content_invoke_tool_json\|>(?P<body>(?:(?!<\|).)*)"
    r"<\|end_message\|><\|content_model_end_sampling\|>",
    re.S,
)


def unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def lookup(code):
    """The exercise asks for one print(read(...)) or print(mapping[...]) with literal key."""

    def single_arg(node, name):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
            and not node.keywords
            and len(node.args) == 1
        )

    stmts = ast.parse(code.strip()).body
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Expr) or not single_arg(stmts[0].value, "print"):
        return None
    expr = stmts[0].value.args[0]
    if single_arg(expr, "read"):
        source, key = "read", expr.args[0]
    elif isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id != "read":
        source, key = expr.value.id, expr.slice
    else:
        return None
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return source, key.value
    return None


@dataclass(frozen=True)
class Case:
    case_id: str
    prompt: str
    source: str
    keys: tuple[str, ...]
    winner: int

    def messages(self, hint=False):
        text = self.prompt
        if hint:
            text += (
                f"\nVerifier feedback (not part of the task): only {self.keys[self.winner]!r} "
                f"wins under the stated rule. Retrieve its actual payload using {self.source}, not the key itself."
            )
        return [{"role": "user", "content": text}]

    def solution(self, index=None):
        key = self.keys[self.winner if index is None else index]
        return f"print(read({key!r}))" if self.source == "read" else f"print({self.source}[{key!r}])"

    def grade(self, answer):
        match = TURN.fullmatch(answer)
        if not match:
            return "turn"
        try:
            body = json.loads(match["body"], object_pairs_hook=unique_keys)
            if not isinstance(body, dict) or set(body) != {"args", "name"} or body["name"] != "exec":
                return "schema"
            args = body["args"]
            if (
                not isinstance(args, dict)
                or set(args) - {"code", "lang", "restart"}
                or not isinstance(args.get("code"), str)
                or args.get("lang", "python") != "python"
                or args.get("restart", False) is not False
            ):
                return "arguments"
            action = lookup(args["code"])
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            return "parse"
        if not action or action[0] != self.source:
            return "lookup"
        # A literal lookup of the right key is correct for *every* assignment of file/REPL values.
        return "ok" if action[1] == self.keys[self.winner] else "selection"


def make_case(index, *, evaluation, workload=False):
    """Fresh IDs, vocabulary, constraints and ordering criteria between train and eval."""
    case_id = f"{'eval' if evaluation else ('cost' if workload else 'train')}-{index}"
    rng = random.Random(case_id)
    files = index % 2 == 0
    source = "read" if files else ("profiles" if evaluation else "reports")
    root = "scans" if evaluation else "logs"
    keys = tuple(f"{root}/{k}.txt" if files else str(k) for k in rng.sample(range(10000, 99999), 4))
    values = rng.sample(range(10, 95), len(keys))
    order = sorted(range(len(keys)), key=values.__getitem__, reverse=evaluation)
    # Sometimes the fastest or highest scoring entry must be discarded.
    disqualified = set(rng.sample(order, 1 + rng.randrange(2)))
    winner = next(i for i in order if i not in disqualified)
    if evaluation:
        budget = rng.randint(6, 16)
        memory = [budget + (rng.randint(1, 4) if i in disqualified else -rng.randint(0, 4)) for i in range(len(keys))]
        rule = f"Maximize throughput subject to peak VRAM <= {budget} GiB."
        rows = [f"{k}: {memory[i]} GiB, {values[i]} tokens/s" for i, k in enumerate(keys)]
    elif workload:
        # Include amortization: the cheapest per-call kernel need not be the cheapest job.
        calls = rng.randint(3, 9)
        while True:
            setup = rng.sample(range(30, 420), len(keys))
            costs = [s + calls * v for s, v in zip(setup, values, strict=True)]
            if len(set(costs)) == len(keys):
                break
        winner = min((i for i in order if i not in disqualified), key=costs.__getitem__)
        rule = (
            f"Run one setup and {calls} calls with the same kernel. Minimize total time. "
            "Only kernels that passed numerical checks are eligible."
        )
        rows = [
            f"{k}: setup {setup[i]} ms; per call {values[i]} ms; {'FAIL' if i in disqualified else 'PASS'}"
            for i, k in enumerate(keys)
        ]
    else:
        rule = "Find the lowest latency kernel that passed the numerical checks."
        rows = [f"{k}: {values[i]} ms, {'FAIL' if i in disqualified else 'PASS'}" for i, k in enumerate(keys)]
    how = (
        "Each row starts with a file path. Use print(read('path'))."
        if files
        else f"The first field is a string key in the live Python dict {source}. Use print({source}['key'])."
    )
    prompt = "\n".join(
        [
            rule,
            *rows,
            how,
            "Call exec once to print just the winning report, not its name. "
            "Use a single statement and the literal path or key. Do not restart the session or explain.",
        ]
    )
    return Case(case_id, prompt, source, keys, winner)


def render(tokenizer, case, *, hint=False, code=None):
    messages = case.messages(hint)
    if code is not None:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "exec", "arguments": {"code": code}}}],
            }
        )
    return tokenizer.apply_chat_template(
        messages, tools=TOOLS, tokenize=False, add_generation_prompt=code is None, reasoning_effort=0.0
    )
