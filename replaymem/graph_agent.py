"""Run and resume a ReplayMem packing agent with LangGraph and SQLite."""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from replaymem.bench import (
    MODES, Backend, Packing, Task, action_prompt, parse_action, retrieve,
    should_refresh, strategy_prompt, tasks, train_bank,
)


class Environment(TypedDict):
    stage: int
    observation: str
    success: bool


class AgentState(TypedDict, total=False):
    task: dict
    environment: Environment
    settings: dict
    mode: str
    seed: int
    review_dispatch: bool
    status: str
    strategy: str
    retrieved_ids: list[str]
    refresh_reason: str | None
    refreshes: int
    steps: list[dict]
    calls: list[dict]
    pending: dict


def snapshot(env: Packing) -> Environment:
    return {"stage": env.stage, "observation": env.observation, "success": env.success}


def restore(task: dict, environment: Environment) -> Packing:
    env = Packing(Task(**task))
    env.stage = environment["stage"]
    env.observation = environment["observation"]
    env.success = environment["success"]
    return env


@tool
def read_card(task: dict, environment: Environment) -> Environment:
    """Read the packing instruction card."""
    env = restore(task, environment)
    env.step("inspect card")
    return snapshot(env)


@tool
def process_parcel(task: dict, environment: Environment, procedure: Literal["rinse", "scan", "add padding"]) -> Environment:
    """Apply the requested procedure to the parcel."""
    env = restore(task, environment)
    env.step(procedure)
    return snapshot(env)


@tool
def dispatch_parcel(task: dict, environment: Environment, station: Literal["standard", "alternate"]) -> Environment:
    """Dispatch a prepared parcel to the specified station."""
    env = restore(task, environment)
    env.step(f"dispatch {station}")
    return snapshot(env)


class ToolJournal:
    """Commit simulated effects and their idempotency records together."""

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        with self.connection:
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS packing_operations (
                    thread_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    request TEXT NOT NULL,
                    result TEXT NOT NULL,
                    PRIMARY KEY (thread_id, operation_id)
                )
            """)

    def apply(self, thread_id, operation_id, packing_tool, inputs):
        request = json.dumps({"tool": packing_tool.name, "inputs": inputs}, sort_keys=True)
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            existing = self.connection.execute(
                "SELECT request, result FROM packing_operations WHERE thread_id = ? AND operation_id = ?",
                (thread_id, operation_id),
            ).fetchone()
            if existing:
                if request != existing[0]:
                    raise ValueError(f"Operation {operation_id} was already used with different inputs")
                return json.loads(existing[1]), True
            result = packing_tool.invoke(inputs)
            self.connection.execute(
                "INSERT INTO packing_operations VALUES (?, ?, ?, ?)",
                (thread_id, operation_id, request, json.dumps(result)),
            )
            return result, False


def initial_state(task, mode, args, seed, *, review_dispatch=False) -> AgentState:
    settings = {
        key: getattr(args, key)
        for key in ("backend", "url", "model", "temperature", "top_k", "max_steps", "refresh_budget")
    }
    return {
        "task": asdict(task), "environment": snapshot(Packing(task)), "settings": settings,
        "mode": mode, "seed": seed, "review_dispatch": review_dispatch, "status": "running",
        "strategy": "", "retrieved_ids": [], "refresh_reason": None, "refreshes": 0,
        "steps": [], "calls": [],
    }


def build_graph(connection, bank, *, journal=None):
    journal = journal if journal is not None else ToolJournal(connection)

    def prepare(state: AgentState):
        if state["mode"] == "static":
            env = restore(state["task"], state["environment"])
            examples = retrieve(bank, env.goal, env.observation, state["settings"]["top_k"], episode=True)
            return {"strategy": json.dumps(examples), "retrieved_ids": [row[0] for row in examples]}
        return {}

    def plan(state: AgentState):
        previous_observation = state["steps"][-1]["observation"] if state["steps"] else None
        refresh = should_refresh(
            state["mode"], state["environment"]["observation"], previous_observation,
            state["refreshes"], state["settings"]["refresh_budget"],
        )
        reason = {"always": "every_step", "gated": "observation_changed"}[state["mode"]] if refresh else None
        return {"refresh_reason": reason}

    def refresh_strategy(state: AgentState):
        env = restore(state["task"], state["environment"])
        backend = Backend(SimpleNamespace(**state["settings"]))
        examples = retrieve(bank, env.goal, env.observation, state["settings"]["top_k"])
        suggestion = backend.complete(
            "strategy", strategy_prompt(env, examples), state["seed"] + len(state["steps"]), env=env,
        )
        return {
            "strategy": suggestion or state["strategy"], "refreshes": state["refreshes"] + 1,
            "retrieved_ids": [row[0] for row in examples], "calls": state["calls"] + backend.calls,
        }

    def choose_action(state: AgentState):
        env = restore(state["task"], state["environment"])
        backend = Backend(SimpleNamespace(**state["settings"]))
        raw = backend.complete(
            "action", action_prompt(env, state["strategy"]), state["seed"] + len(state["steps"]), env=env,
        )
        action = parse_action(raw)
        return {
            "pending": {"action": action, "raw_action": raw, "valid": action in env.actions},
            "calls": state["calls"] + backend.calls,
        }

    def action_route(state: AgentState) -> Literal["review", "execute"]:
        pending = state["pending"]
        if state["review_dispatch"] and state["environment"]["stage"] == 2 and pending["valid"]:
            if pending["action"].startswith("dispatch "):
                return "review"
        return "execute"

    def review(state: AgentState) -> Command[Literal["execute", "__end__"]]:
        approved = interrupt({
            "task": state["task"]["id"], "observation": state["environment"]["observation"],
            "action": state["pending"]["action"],
        })
        if approved is True:
            return Command(goto="execute")
        return Command(update={"status": "rejected"}, goto=END)

    def execute(state: AgentState, config: RunnableConfig):
        before = state["environment"]
        env = restore(state["task"], before)
        pending = state["pending"]
        action = pending["action"]
        operation_id = None
        tool_name = None
        replayed = False
        after = before
        if pending["valid"]:
            inputs = {"task": state["task"], "environment": before}
            if action == "inspect card":
                packing_tool = read_card
            elif action.startswith("dispatch "):
                packing_tool = dispatch_parcel
                inputs["station"] = action.removeprefix("dispatch ")
            else:
                packing_tool = process_parcel
                inputs["procedure"] = action
            tool_name = packing_tool.name
            operation_id = f"step-{len(state['steps']) + 1}"
            after, replayed = journal.apply(config["configurable"]["thread_id"], operation_id, packing_tool, inputs)
        step = {
            **pending, "observation": before["observation"], "available_actions": env.actions,
            "next_observation": after["observation"], "progressed": before != after,
            "strategy": state["strategy"], "refreshed": state["refresh_reason"] is not None,
            "refresh_reason": state["refresh_reason"], "retrieved_ids": state["retrieved_ids"],
            "tool": tool_name, "operation_id": operation_id, "replayed": replayed,
        }
        steps = state["steps"] + [step]
        status = "running"
        if after["success"]:
            status = "succeeded"
        elif len(steps) >= state["settings"]["max_steps"]:
            status = "budget_exhausted"
        return {"environment": after, "steps": steps, "status": status, "retrieved_ids": []}

    def plan_route(state: AgentState) -> Literal["refresh_strategy", "choose_action"]:
        return "refresh_strategy" if state["refresh_reason"] else "choose_action"

    def next_step(state: AgentState) -> Literal["plan", "__end__"]:
        return "plan" if state["status"] == "running" else END

    builder = StateGraph(AgentState)
    for node in (prepare, plan, refresh_strategy, choose_action, review, execute):
        builder.add_node(node)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "plan")
    builder.add_conditional_edges("plan", plan_route)
    builder.add_edge("refresh_strategy", "choose_action")
    builder.add_conditional_edges("choose_action", action_route)
    builder.add_conditional_edges("execute", next_step)
    return builder.compile(checkpointer=SqliteSaver(connection))


def graph_config(thread_id, max_steps=6):
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": max_steps * 5 + 4}


def run_task(task, mode, bank, args, seed):
    initial = initial_state(task, mode, args, seed)
    started = time.perf_counter()
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as connection:
        graph = build_graph(connection, bank)
        state = graph.invoke(initial, graph_config(task.id, args.max_steps), durability="sync")
    return {
        "task": state["task"], "mode": mode, "seed": seed, "success": state["environment"]["success"],
        "seconds": time.perf_counter() - started, "refreshes": state["refreshes"],
        "steps": state["steps"], "calls": state["calls"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    resume = commands.add_parser("resume")
    status = commands.add_parser("status")
    for command in (start, resume, status):
        command.add_argument("--db", type=Path, required=True)
        command.add_argument("--thread-id", required=True)
    start.add_argument("--task", choices=[task.id for task in tasks("eval")], default="eval-01")
    start.add_argument("--mode", choices=MODES, default="gated")
    start.add_argument("--backend", choices=("fixture", "openai"), required=True)
    start.add_argument("--url", default="http://127.0.0.1:8080/v1")
    start.add_argument("--model", default="qwen-local")
    start.add_argument("--seed", type=int, default=42)
    start.add_argument("--temperature", type=float, default=0)
    start.add_argument("--top-k", type=int, default=1)
    start.add_argument("--max-steps", type=int, default=6)
    start.add_argument("--refresh-budget", type=int, default=2)
    start.add_argument("--review-dispatch", action="store_true")
    approval = resume.add_mutually_exclusive_group()
    approval.add_argument("--approve", action="store_const", const=True, dest="decision")
    approval.add_argument("--reject", action="store_const", const=False, dest="decision")
    args = parser.parse_args()

    if args.command == "start":
        if min(args.top_k, args.max_steps) < 1 or args.refresh_budget < 0:
            parser.error("top-k and max-steps must be positive, and refresh-budget non-negative")
        args.db.parent.mkdir(parents=True, exist_ok=True)
    elif not args.db.is_file():
        parser.error(f"Database does not exist: {args.db}")

    with closing(sqlite3.connect(args.db, check_same_thread=False, timeout=30)) as connection:
        graph = build_graph(connection, train_bank())
        config = graph_config(args.thread_id)
        checkpoint = graph.get_state(config)
        if args.command == "start":
            if checkpoint.values:
                parser.error("Thread already exists. Use status, resume, or a new thread ID.")
            task = next(task for task in tasks("eval") if task.id == args.task)
            config = graph_config(args.thread_id, args.max_steps)
            initial = initial_state(task, args.mode, args, args.seed, review_dispatch=args.review_dispatch)
            graph.invoke(initial, config, durability="sync")
        elif not checkpoint.values:
            parser.error("Thread does not exist")
        elif args.command == "resume" and checkpoint.next:
            config = graph_config(args.thread_id, checkpoint.values["settings"]["max_steps"])
            waiting_for_review = any(task.interrupts for task in checkpoint.tasks)
            if waiting_for_review and args.decision is None:
                parser.error("Dispatch approval required. Pass --approve or --reject.")
            if not waiting_for_review and args.decision is not None:
                parser.error("Thread is not waiting for a dispatch decision")
            command = Command(resume=args.decision) if waiting_for_review else None
            graph.invoke(command, config, durability="sync")
        checkpoint = graph.get_state(config)
        interrupts = [item.value for task in checkpoint.tasks for item in task.interrupts]
        state = {
            **checkpoint.values, "thread_id": args.thread_id, "next": checkpoint.next,
            "interrupts": interrupts,
        }
        print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
