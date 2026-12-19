"""Run resumable, paired full-split ALFWorld experiments from WSL."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from urllib.request import urlopen

from replaymem.prepare_alfworld import manifest, prepare

SPLITS = {
    "seen": ("valid_seen", "eval_in_distribution", 140),
    "unseen": ("valid_unseen", "eval_out_of_distribution", 134),
}
MODES = {"none": "", "synapse": "synapse", "low": "adamem-low"}
PAPER_PCT = {
    "seen": {"none": 45.2, "synapse": 52.1, "low": 54.0},
    "unseen": {"none": 46.8, "synapse": 52.2, "low": 58.2},
}
MODEL = "Qwen_Qwen3-4B-Instruct-2507"
UPSTREAM = "4ea93e239f8dbec2fa6013a28bc8555419037e12"
INDEX_PATH = Path("retrieval_data/alfworld") / MODEL
SMALL_BANK = Path(".build/alfworld/adamem-final") / INDEX_PATH
INDEX_FILES = (
    "train_hnsw_correct_only.index", "train_hnsw_meta_correct_only.json",
    "train_values_correct_only.pkl", "train_traj_level_hnsw_correct_only.index",
    "train_traj_level_hnsw_meta_correct_only.json", "train_traj_level_values_correct_only.pkl",
)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def game_id(row):
    return "/".join(Path(row["game_id"]).parts[-4:])


def run_block(checkout, run, split, ids, mode, seed, tag):
    checkpoint = run / "blocks" / f"{tag}.json"
    if checkpoint.exists():
        rows = json.loads(checkpoint.read_text(encoding="utf8"))
        if [game_id(row) for row in rows] != ids:
            raise ValueError(f"Saved block does not match its task IDs: {checkpoint}")
        return rows

    block_manifest = checkpoint.with_suffix(".manifest.json")
    write_json(block_manifest, {split: ids})
    tag = f"{tag}-attempt-{os.urandom(4).hex()}"
    env = dict(os.environ, ALF_GAME_MANIFEST=str(block_manifest),
               SPLIT=split, MEM_TYPE=mode, EVAL_BATCH_SIZE=str(len(ids)),
               CORRECT_ONLY="true" if mode else "false", ALF_MODEL_SEED=str(seed),
               TRAIN_ROLLOUTS="1", TEST_TIMES="1", RUN_TAG=tag)
    print(f"{tag}: {len(ids)} tasks", flush=True)
    subprocess.run([sys.executable, "-u", "-m", "examples.prompt_agent.gpt4o_alfworld"],
                   cwd=checkout, env=env, check=True)
    raw, = (checkout / "logs" / "alfworld" / MODEL).glob(f"traj_{split}*_{tag}.json")
    rows = json.loads(raw.read_text(encoding="utf8"))
    if [game_id(row) for row in rows] != ids or any(type(row["won"]) is not bool for row in rows):
        raise ValueError(f"Incomplete or unpaired rollout: {raw}")
    write_json(checkpoint, rows)
    return rows


def blocks(ids, size):
    return enumerate(ids[i:i + size] for i in range(0, len(ids), size))


def run_experiment(args, plan, run):
    if args.stage == "plan":
        print(json.dumps({k: len(v) for k, v in plan.items()}, indent=2))
        return
    for port in (8001, 8002):
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            if json.load(response).get("status") != "ok":
                raise RuntimeError(f"Start both services and the WSL bridge. Port {port} is not ready.")
    run.mkdir(parents=True, exist_ok=True)
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, plan, run)


def run_locked(args, plan, run):
    config = {"block_size": args.block_size, "rounds": args.rounds, "manifest": plan,
              "upstream": UPSTREAM, "policy": "Qwen3-4B-Instruct-2507 Q4_K_M",
              "embedding": "Qwen3-Embedding-0.6B Q8_0", "train_seed": 42,
              "temperature": 0.7, "context": 8192, "actions_cap": 50,
              "history_steps": 16, "generated_tokens_cap": 256, "top_k": 1,
              "eval_seeds": list(range(42, 42 + args.rounds))}
    if args.reuse_small_bank:
        config["memory"] = {
            "source": str(SMALL_BANK), "training_successes": 5,
            "sha256": {name: hashlib.sha256((SMALL_BANK / name).read_bytes()).hexdigest()
                       for name in INDEX_FILES},
        }
    record = run / "protocol.json"
    if record.exists() and json.loads(record.read_text(encoding="utf8")) != config:
        raise ValueError("This run name already belongs to a different protocol. Choose a new --name.")
    write_json(record, config)
    (run / "blocks").mkdir(exist_ok=True)
    checkout = run / "adamem"
    if not checkout.exists():
        prepare(Path(".scratch-upstream"), checkout)
    if args.reuse_small_bank:
        target = checkout / INDEX_PATH
        target.mkdir(parents=True, exist_ok=True)
        for name in INDEX_FILES:
            shutil.copyfile(SMALL_BANK / name, target / name)
        (run / "indexes.ready").touch()
    if args.stage == "train" or (args.stage == "all" and not (run / "train-success.json").exists()):
        train = [row for i, ids in blocks(plan["train"], args.block_size)
                 for row in run_block(checkout, run, "train", ids, "", 42, f"train-{i:04}")]
        winners = [row for row in train if row["won"]]
        if not winners:
            raise RuntimeError("No successful training trajectories available for indexing.")
        write_json(run / "train-success.json", winners)
        print(f"Training successes: {len(winners)}/{len(train)}", flush=True)
    if args.stage == "index" or (args.stage == "all" and not (run / "indexes.ready").exists()):
        bank = run / "train-success.json"
        if not bank.is_file():
            raise RuntimeError("Complete the train stage first.")
        ready = run / "indexes.ready"
        ready.unlink(missing_ok=True)
        env = dict(os.environ, ALF_TRAIN_TRAJECTORIES=str(bank))
        for script in ("build_index.py", "build_index_traj_level.py"):
            subprocess.run([sys.executable, "-u", script, "--dataset_name", "alfworld",
                            "--base_model_name", os.environ["MODEL_NAME"], "--correct_only"],
                           cwd=checkout, env=env, check=True)
        ready.touch()
    if args.stage in {"eval", "all"}:
        if not (run / "indexes.ready").is_file():
            raise RuntimeError("Complete the index stage first.")
        summary = {}
        for label, (_, split, _) in SPLITS.items():
            if split not in plan:
                continue
            results = {mode: [] for mode in MODES}
            for seed in config["eval_seeds"]:
                for name, mode in MODES.items():
                    rows = [row for i, ids in blocks(plan[split], args.block_size)
                            for row in run_block(checkout, run, split, ids, mode, seed,
                                                 f"{label}-{seed}-{name}-{i:04}")]
                    results[name].append(sum(row["won"] for row in rows))
            n = len(plan[split])
            summary[label] = {}
            for mode, wins in results.items():
                mean = 100 * statistics.mean(wins) / n
                reference = PAPER_PCT[label][mode]
                summary[label][mode] = {
                    "n_per_round": n, "successes_by_round": wins, "mean_pct": mean,
                    "std_pct": 100 * statistics.stdev(wins) / n if len(wins) > 1 else None,
                    "paper_mean_pct": reference, "difference_pp": mean - reference,
                }
            write_json(run / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "train", "index", "eval", "all"))
    parser.add_argument("--name", default="full-q4")
    parser.add_argument("--block-size", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--split", choices=("both", "seen", "unseen"), default="both")
    parser.add_argument("--reuse-small-bank", action="store_true",
                        help="Evaluate with the existing five-trajectory memory and indexes.")
    args = parser.parse_args()
    if args.reuse_small_bank:
        if args.stage not in {"plan", "eval"}:
            parser.error("--reuse-small-bank is available for plan and eval.")
        missing = [name for name in INDEX_FILES if not (SMALL_BANK / name).is_file()]
        if missing:
            parser.error(f"Missing existing index files: {', '.join(missing)}")
    elif args.split != "both":
        parser.error("--split currently requires --reuse-small-bank.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name) or min(args.rounds, args.block_size) < 1:
        parser.error("Use an alphanumeric run name and positive rounds and block size.")
    data = Path(os.environ["ALFWORLD_DATA"]) / "json_2.1.1"
    plan = {} if args.reuse_small_bank else {"train": manifest(data, "train")}
    for label, (folder, split, size) in SPLITS.items():
        if args.split not in {"both", label}:
            continue
        plan[split] = manifest(data, folder)
        if len(plan[split]) != size:
            raise ValueError(f"Expected {size} benchmark games in {folder}, found {len(plan[split])}.")
    run_experiment(args, plan, Path(".build/alfworld/full", args.name).resolve())


if __name__ == "__main__":
    main()
