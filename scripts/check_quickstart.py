"""Run the README workflow in fresh storage and verify the public outputs."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run(module, *args):
    return subprocess.check_output([sys.executable, "-m", module, *args], timeout=60)


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        args = ("--db", str(root / "results" / "packing.db"), "--thread-id", "demo-01")
        module = "replaymem.graph_agent"
        start = json.loads(run(module, "start", *args, "--task", "eval-01", "--backend", "fixture",
                               "--mode", "gated", "--review-dispatch"))
        saved = json.loads(run(module, "status", *args))
        assert start == saved and saved["next"] == ["review"]
        assert saved["environment"]["stage"] == 2 and not saved["environment"]["success"]
        assert saved["interrupts"][0]["action"] == "dispatch alternate"
        resumed = json.loads(run(module, "resume", *args, "--approve"))
        assert resumed["status"] == "succeeded" and resumed["environment"]["success"]
        assert resumed["steps"][:2] == saved["steps"] and resumed["calls"] == saved["calls"]
        assert [step["tool"] for step in resumed["steps"]] == ["read_card", "process_parcel", "dispatch_parcel"]

        output = root / "results" / "graph-fixture.jsonl"
        run("replaymem.bench", "--runner", "graph", "--backend", "fixture", "--limit", "6", "--output", str(output))
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert len(rows[1:-1]) == 24
        summary = rows[-1]["summary"]
        assert set(summary) == {"none", "static", "always", "gated"}
        for mode, expected in {"none": 3, "static": 3, "always": 6, "gated": 5}.items():
            result = summary[mode]
            assert result["n"] == result["successes"] == 6
            assert result["mean_calls"] == expected and result["mean_tokens_per_episode"] is None
    print("Verified start, status, resume, and all 24 fixture episodes.")


if __name__ == "__main__":
    main()
