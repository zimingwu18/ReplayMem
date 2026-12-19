"""Summarize the paired ALFWorld run and validate split separation."""
import argparse
import json
from pathlib import Path
import re

MODES = {"none": "", "synapse": "_synapse_correct_only", "low": "_adamem-low_correct_only"}
REFERENCE = {"none": (46.8, 2.5), "synapse": (52.2, 0.7), "low": (58.2, 3.9)}


def read_rows(path, expected):
    rows = json.loads(path.read_text(encoding="utf8"))
    ids = ["/".join(Path(row["game_id"]).parts[-4:]) for row in rows]
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError(f"{path} uses different game IDs than the manifest")
    if any(not isinstance(row["won"], bool) for row in rows):
        raise ValueError(f"{path} contains unfinished episodes")
    return dict(zip(ids, rows))


def invalid_actions(steps):
    count = 0
    for step in steps:
        options = re.search(r"Your admissible actions of the current situation are:\s*\[(.*?)\]\.",
                            step["curr_prompt"], flags=re.S)
        if not options:
            raise ValueError("Missing admissible actions in the original environment prompt.")
        allowed = {action.lower() for action in re.findall(r"'([^']*)'", options.group(1))}
        action = re.search(r"<action>(.*?)</action>", step["curr_action"], flags=re.S | re.I)
        count += action is None or action.group(1).strip().lower() not in allowed
    return count


def collect(run, manifest_path, train_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    train = read_rows(train_path, manifest["train"])
    successes = [name for name,row in train.items() if row["won"]]
    themes = sorted({name.split("/")[1].split("-")[0] for name in successes})
    expected = manifest["eval_out_of_distribution"]
    if set(expected) & set(train):
        raise ValueError("Train and evaluation IDs overlap.")
    results = {}
    evidence = {}
    paired = {name: {} for name in expected}
    for mode, stem in MODES.items():
        path = run/f"traj_eval_out_of_distribution{stem}_eval12.json"
        rows = read_rows(path, expected)
        with path.with_name(path.name.replace("traj_", "stats_",1)).with_suffix(".txt").open(encoding="utf8") as f:
            log = f.read()
        usage = re.findall(r"API call: (\d+) input tokens .*?, (\d+) output tokens", log)
        if not usage:
            raise ValueError(f"Missing model usage for {mode}.")
        active_steps = {
            name: [step for step in row["steps"] if step.get("curr_prompt") != "None"]
            for name,row in rows.items()
        }
        evidence[mode] = {
            name: [m.group(1).strip() for step in ep[-8:]
                   if (m := re.search(r"<action>(.*?)</action>", step["curr_action"], flags=re.S))]
            for name,ep in active_steps.items()
        }
        steps = sum(map(len,active_steps.values()))
        refreshes = sum(step.get("retrieval_requested",False) for ep in active_steps.values() for step in ep)
        if mode == "synapse" and not all(
            ep and "Here are some task solving trajectories on similar tasks:" in ep[0]["curr_prompt"]
            for ep in active_steps.values()
        ):
            raise ValueError("Synapse did not inject a trajectory on every episode.")
        if mode == "low" and not refreshes:
            raise ValueError("LOW did not refresh on any evaluated step.")
        won = sum(row["won"] for row in rows.values())
        for name in expected:
            paired[name][mode] = rows[name]["won"]
        original, std = REFERENCE[mode]
        results[mode] = {
            "successes":won, "n":len(rows), "success_rate":100*won/len(rows),
            "paper_mean":original,"paper_std":std,"difference_pp":100*won/len(rows)-original,
            "model_calls":len(usage),"model_tokens":sum(int(token) for call in usage for token in call),
            "action_steps":steps,"invalid_action_outputs":sum(invalid_actions(episode) for episode in active_steps.values()),
            "low_refreshes":refreshes if mode=="low" else None,
        }
    differing = [name for name,outcomes in paired.items() if len(set(outcomes.values())) > 1]
    example_id = next((name for name in differing if paired[name]["low"] != paired[name]["synapse"]),
                      differing[0] if differing else next(iter(paired)))
    example = {
        "game_id":example_id,"outcomes":paired[example_id],
        "last_actions":{mode:rows[example_id] for mode,rows in evidence.items()},
    }
    return {"train_attempts":len(train),"train_successes":len(successes),
            "train_success_ids":successes,"train_success_families":themes,"results":results,"paired":paired,"example":example}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("output", type=Path)
    args=p.parse_args()
    summary=collect(args.run,args.manifest,args.train)
    args.output.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps({key:value for key,value in summary.items() if key!="paired"},indent=2))


if __name__=="__main__":
    main()
