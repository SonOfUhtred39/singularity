"""Runs inside the container. Loads the system's files and relays its model calls.

This source is passed to `python -c` in a container with no network, no mounts and no
credentials. The only way out is one JSON message per line to the controller, which
enforces every limit. Code in here is not trusted to police itself.
"""

import importlib
import json
import os
import sys
import traceback

link_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
link_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)  # print() in the system's code goes to the log, not into the protocol
sys.stdin = open(os.devnull)


def send(message):
    link_out.write(json.dumps(message) + "\n")
    link_out.flush()


class Api:
    """What the system's code can use: a fixed number of model calls and, for the improver, of
    practice puzzles on which to try drafts."""

    def __init__(self, calls, trials):
        self.calls_left, self.trials_left = calls, trials

    def ask(self, prompt):
        return self.ask_many([prompt])[0]

    def ask_many(self, prompts):
        """Replies in order, answered in parallel. None for calls past the budget."""
        send({"op": "ask", "prompts": [str(p) for p in prompts]})
        message = json.loads(link_in.readline())
        self.calls_left = message["calls_left"]
        return message["replies"]

    def try_out(self, files, ids):
        """Run a draft system on these practice puzzles. Puzzles past the budget are left out."""
        send({"op": "try", "files": files, "ids": [str(i) for i in ids]})
        message = json.loads(link_in.readline())
        self.trials_left = message["trials_left"]
        return message["report"]


job = json.loads(link_in.readline())
home = "/tmp/system"
os.makedirs(home)
for name, text in job["files"].items():
    with open(os.path.join(home, name), "w", encoding="utf-8") as handle:
        handle.write(text)
os.chdir(home)
sys.path.insert(0, home)
try:
    entry = getattr(importlib.import_module(job["module"]), job["function"])
    result = entry(*job["arguments"], Api(job["calls"], job["trials"]))
    send({"op": "done", "result": result})
except BaseException:
    send({"op": "crash", "error": traceback.format_exc()[-3000:]})
