"""Shared by improve() and rewrite(): running scripts, and reading, showing and checking files."""

import os
import re
import signal
import subprocess
import sys
import tempfile

try:
    import resource
except ImportError:
    resource = None

END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so these files can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


def run_script(files, main, seconds, kept=None):
    """Runs a script in a new directory with these files. Returns its output and exit code, None if it was stopped.

    kept: a dict whose keys are file names; the values are set to what these files hold afterwards.
    """
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            for name, text in files.items():
                with open(os.path.join(home, name), "w", encoding="utf-8") as f:
                    f.write(text)
            path = os.path.join(home, "output.txt")
            with open(path, "wb") as out:
                process = subprocess.Popen([sys.executable, "-u", main], cwd=home, stdin=subprocess.DEVNULL, stdout=out,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                limit(process.pid)
                try:
                    code = process.wait(seconds)
                except subprocess.TimeoutExpired:
                    code = None
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()
            for name in kept or ():
                try:
                    with open(os.path.join(home, name), encoding="utf-8", errors="replace") as f:
                        kept[name] = f.read()
                except OSError:
                    pass
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(), code
    except Exception as exc:
        return f"could not run {main}: {exc!r}", -1


def limit(pid):
    """Limits a child from outside, as code between fork and exec is not safe while threads are running."""
    try:
        resource.prlimit(pid, resource.RLIMIT_AS, (700 * 2**20, 700 * 2**20))
        resource.prlimit(pid, resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))
    except Exception:
        pass


def clip(text, size):
    if len(text) <= size:
        return text
    return f"{text[:size // 2]} ...[{len(text) - size} characters left out]... {text[-(size // 2):]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    """The files in a reply. A last file without its end line is taken as it is; check() and the tests judge it."""
    reply = (reply or "").replace("\r\n", "\n")
    found = dict(re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply, flags=re.S | re.M))
    for name, text in found.items():
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
        if fenced:
            found[name] = fenced.group(1) + "\n"
    return found


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
