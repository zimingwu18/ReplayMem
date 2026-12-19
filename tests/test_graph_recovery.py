"""Regression test for a crash between tool commit and graph checkpoint."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path


CRASH_AFTER_DISPATCH = """
import os
import sqlite3
import sys
from types import SimpleNamespace

from replaymem.bench import tasks, train_bank
from replaymem.graph_agent import ToolJournal, build_graph, graph_config, initial_state

class CrashAfterDispatch(ToolJournal):
    def apply(self, thread_id, operation_id, packing_tool, inputs):
        receipt = super().apply(thread_id, operation_id, packing_tool, inputs)
        if packing_tool.name == 'dispatch_parcel':
            os._exit(91)
        return receipt

db = sqlite3.connect(sys.argv[1], check_same_thread=False)
settings = SimpleNamespace(backend='fixture', url='', model='', temperature=0,
                           top_k=1, max_steps=6, refresh_budget=2)
graph = build_graph(db, train_bank(), journal=CrashAfterDispatch(db))
state = initial_state(tasks('eval')[1], 'gated', settings, 42)
graph.invoke(state, graph_config('crash'), durability='sync')
"""


class GraphRecoveryTest(unittest.TestCase):
    def test_committed_dispatch_is_reused_after_process_dies(self):
        with tempfile.TemporaryDirectory() as temp:
            db = str(Path(temp) / "packing.db")
            child = subprocess.run([sys.executable, "-c", CRASH_AFTER_DISPATCH, db], timeout=25)
            self.assertEqual(child.returncode, 91)
            command = [sys.executable, "-m", "replaymem.graph_agent", "resume", "--db", db, "--thread-id", "crash"]
            recovered = json.loads(subprocess.check_output(command, timeout=25))
            after_repeat = json.loads(subprocess.check_output(command, timeout=25))
            self.assertEqual(recovered, after_repeat)
            self.assertEqual(recovered["status"], "succeeded")
            self.assertEqual(len(recovered["steps"]), 3)
            self.assertEqual(len(recovered["calls"]), 5)
            self.assertTrue(recovered["steps"][-1]["replayed"])
            with closing(sqlite3.connect(db)) as connection:
                count = connection.execute(
                    "SELECT COUNT(*) FROM packing_operations WHERE json_extract(request, '$.tool') = 'dispatch_parcel'"
                ).fetchone()[0]
                self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
