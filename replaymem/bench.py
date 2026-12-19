"""Evaluate when an agent should refresh retrieved experience."""
import argparse
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Task:
    id: str
    item: str
    procedure: str
    moved: bool


PROCEDURES = {"rinse": "rinse", "scan": "scan", "pad": "add padding"}
ITEMS = ("vase", "lamp", "mug", "clock", "bowl", "frame", "jar", "plate")
MODES = ("none", "static", "always", "gated")


class Packing:
    """A text environment with delayed instructions and occasional route changes."""

    def __init__(self, task):
        self.task = task
        self.stage = 0
        self.success = False
        self.observation = "Packing desk. The parcel instruction card is face down."

    @property
    def goal(self):
        return f"Prepare and dispatch the {self.task.item} using its instruction card."

    @property
    def actions(self):
        return (
            ["inspect card", "dispatch standard", "dispatch alternate"],
            list(PROCEDURES.values()) + ["inspect card"],
            ["dispatch standard", "dispatch alternate", "inspect card"],
        )[self.stage]

    def step(self, action):
        if self.stage == 0 and action == "inspect card":
            self.stage = 1
            self.observation = f"Card for {self.task.item}. Required procedure: {self.task.procedure}."
        elif self.stage == 1 and action == PROCEDURES[self.task.procedure]:
            self.stage = 2
            station = "alternate" if self.task.moved else "standard"
            self.observation = f"Procedure finished. Dispatch station: {station}."
        elif self.stage == 2 and action == (
            "dispatch alternate" if self.task.moved else "dispatch standard"
        ):
            self.success = True
            self.observation = "Parcel dispatched."
        return self.success


def tasks(split):
    if split == "train":
        return [
            Task(f"train-{i:02}", item, procedure, moved)
            for i, (item, procedure, moved) in enumerate(
                (item, procedure, moved)
                for item in ("parcel", "sample")
                for procedure in PROCEDURES
                for moved in (False, True)
            )
        ]
    return [
        Task(f"eval-{i:02}", item, procedure, moved)
        for i, (item, procedure, moved) in enumerate(
            (item, procedure, moved)
            for item in ITEMS
            for procedure in PROCEDURES
            for moved in (False, True)
        )
    ]


def train_bank():
    bank = []
    for task in tasks("train"):
        env = Packing(task)
        rows = []
        for action in (
            "inspect card",
            PROCEDURES[task.procedure],
            "dispatch alternate" if task.moved else "dispatch standard",
        ):
            rows.append({"observation": env.observation, "action": action})
            env.step(action)
        assert env.success
        bank.append({"id": task.id, "goal": env.goal, "steps": rows})
    return bank


def words(value):
    return set(re.findall(r"[a-z]+", value.lower()))


def retrieve(bank, goal, observation, top_k, *, episode=False):
    query = words(goal if episode else observation)
    candidates = [
        (entry["id"], entry["goal"], entry["steps"] if episode else step)
        for entry in bank
        for step in ([None] if episode else entry["steps"])
    ]

    def similarity(candidate):
        _, candidate_goal, payload = candidate
        terms = words(candidate_goal if episode else payload["observation"])
        return len(query & terms) / max(1, len(query | terms))

    return sorted(candidates, key=similarity, reverse=True)[:top_k]


class Backend:
    def __init__(self, args):
        self.args = args
        self.calls = []

    def complete(self, kind, prompt, seed, *, env=None):
        start = time.perf_counter()
        if self.args.backend == "fixture":
            # Deterministic loop check. The fixture has access to the simulator.
            if kind == "strategy":
                answer = "Use the latest observation and verify the dispatch station."
            elif env.stage == 0:
                answer = "inspect card"
            elif env.stage == 1:
                answer = PROCEDURES[env.task.procedure]
            else:
                answer = "dispatch alternate" if env.task.moved else "dispatch standard"
            usage = {}
        else:
            payload = {
                "model": self.args.model,
                "temperature": self.args.temperature,
                "seed": seed,
                "max_tokens": 80 if kind == "strategy" else 24,
                "messages": [{"role": "user", "content": prompt}],
            }
            headers = {"Content-Type": "application/json"}
            if api_key := os.environ.get("REPLAYMEM_API_KEY"):
                headers["Authorization"] = f"Bearer {api_key}"
            req = Request(
                self.args.url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode(),
                headers=headers,
            )
            with urlopen(req, timeout=180) as response:
                result = json.load(response)
            answer = result["choices"][0]["message"]["content"] or ""
            usage = result.get("usage") or {}
        self.calls.append({
            "kind": kind, "seconds": time.perf_counter() - start,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        })
        return answer.strip()


def should_refresh(mode, observation, previous_observation, refreshes, budget):
    return mode == "always" or (
        mode == "gated" and previous_observation is not None
        and observation != previous_observation and refreshes < budget
    )


def strategy_prompt(env, examples):
    return (
        f"Goal: {env.goal}\nCurrent observation: {env.observation}\n"
        f"Past successful examples: {json.dumps(examples)}\n"
        "Write one short instruction grounded in the current observation. "
        "Transfer the procedure only when the old observation matches."
    )


def action_prompt(env, strategy):
    return (
        f"You control a packing desk. Goal: {env.goal}\n"
        f"Current observation: {env.observation}\n"
        f"Memory (may be irrelevant): {strategy or 'none'}\n"
        f"Available actions: {json.dumps(env.actions)}\n"
        "Use the latest observation as authoritative. Return exactly one action, without explanation."
    )


def parse_action(raw):
    return raw.strip(" .`'\"").lower()


def run_task(task, mode, bank, args, seed):
    env = Packing(task)
    backend = Backend(args)
    steps = []
    strategy = ""
    examples = []
    refreshes = 0
    previous_observation = None
    started = time.perf_counter()
    if mode == "static":
        examples = retrieve(bank, env.goal, env.observation, args.top_k, episode=True)
        strategy = json.dumps(examples)
    for turn in range(args.max_steps):
        observation = env.observation
        retrieved_ids = []
        refresh = should_refresh(mode, observation, previous_observation, refreshes, args.refresh_budget)
        if refresh:
            examples = retrieve(bank, env.goal, observation, args.top_k)
            retrieved_ids = [example[0] for example in examples]
            suggestion = backend.complete(
                "strategy", strategy_prompt(env, examples), seed + turn, env=env,
            )
            strategy = suggestion or strategy
            refreshes += 1
        actions = env.actions
        raw = backend.complete(
            "action", action_prompt(env, strategy), seed + turn, env=env,
        )
        action = parse_action(raw)
        valid = action in actions
        if valid:
            env.step(action)
        steps.append({
            "observation": observation, "available_actions": actions,
            "raw_action": raw, "action": action, "valid": valid,
            "progressed": env.observation != observation,
            "strategy": strategy, "refreshed": refresh,
            "retrieved_ids": retrieved_ids if mode != "static" or turn else [
                example[0] for example in examples
            ],
        })
        if env.success:
            break
        previous_observation = observation
    return {
        "task": asdict(task), "mode": mode, "seed": seed, "success": env.success,
        "seconds": time.perf_counter() - started, "refreshes": refreshes,
        "steps": steps, "calls": backend.calls,
    }


def summarize(rows):
    calls = [call for row in rows for call in row["calls"]]
    tokens = [call[key] for call in calls for key in ("prompt_tokens", "completion_tokens")]
    durations = sorted(row["seconds"] for row in rows)
    return {
        "n": len(rows), "successes": sum(r["success"] for r in rows),
        "success_rate": statistics.mean(r["success"] for r in rows),
        "mean_calls": len(calls) / len(rows),
        "mean_refreshes": statistics.mean(r["refreshes"] for r in rows),
        "mean_seconds": statistics.mean(durations),
        "p95_seconds": durations[(95 * len(rows) + 99) // 100 - 1],
        "mean_tokens_per_episode": sum(tokens) / len(rows) if None not in tokens else None,
        "invalid_actions": sum(not step["valid"] for row in rows for step in row["steps"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("fixture", "openai"))
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--refresh-budget", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--runner", choices=("loop", "graph"), default="loop")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.limit, args.top_k, args.max_steps) < 1 or args.refresh_budget < 0:
        parser.error("limit, top-k and max-steps must be positive, and refresh-budget non-negative")
    runner = run_task
    if args.runner == "graph":
        from replaymem.graph_agent import run_task as runner
    modes = MODES
    bank = train_bank()
    pool = tasks("eval")[:args.limit]
    rows = []
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"config": vars(args), "bank": bank}, default=str) + "\n")
        output.flush()
        for index, task in enumerate(pool):
            # Rotate the mode order to reduce systematic warmup effects.
            order = modes[index % len(modes):] + modes[:index % len(modes)]
            for mode in order:
                row = runner(task, mode, bank, args, args.seed + index * args.max_steps)
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(f"{task.id} {mode} success={row['success']}", flush=True)
        summary = {mode: summarize([row for row in rows if row["mode"] == mode]) for mode in modes}
        output.write(json.dumps({"summary": summary}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
