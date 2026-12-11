"""The airgap stack asks an Ollama daemon whether the local model is already
in its volume: a one-shot container in docker-compose.airgap.yml does, and
scripts/airgap/preload-models.sh pulls ahead of time. Both speak to a daemon
whose container has only just been started, and a started container is not
yet a listening daemon. In December 2026 the one-shot ran 20 ms before the
daemon listened, took the failed `ollama list` for a missing model and tried
to pull: on a network with no way out the stack never came up, with the model
sitting in the volume. Online the same race hid behind a pull that worked.

Run here against an ollama, and a docker, that only keep notes."""

import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "docker-compose.airgap.yml"
PRELOAD = ROOT / "scripts" / "airgap" / "preload-models.sh"
DEFAULT_MODEL = "granite3.3:8b"
NEVER = 10**6

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

# An ollama client whose daemon refuses the first calls, as one that is not
# listening yet does, then lists what the volume holds and pulls what it is
# asked to, unless there is no network.
OLLAMA = r'''#!__PYTHON__
import json, sys
from pathlib import Path

path = Path(__file__).with_name("state.json")
state = json.loads(path.read_text())
args = sys.argv[1:]


def done(note, code=0, said=""):
    state["notes"].append(note)
    path.write_text(json.dumps(state))
    if said:
        (sys.stderr if code else sys.stdout).write(said + "\n")
    sys.exit(code)


if state["refusals"] > 0:
    state["refusals"] -= 1
    done(args[0] + " refused", 1, "Error: could not connect to ollama server, run 'ollama serve' to start it")
if args[:1] == ["list"]:
    rows = "".join(f"\n{name}    07bd1f170855    1.5 GB    2 hours ago" for name in state["models"])
    done("list", 0, "NAME    ID    SIZE    MODIFIED" + rows)
if args[:1] == ["pull"]:
    if state["offline"]:
        done("pull failed " + args[1], 1, "Error: pull model manifest: dial tcp: lookup registry.ollama.ai: no such host")
    state["models"].append(args[1])
    done("pull " + args[1])
done("other " + " ".join(args))
'''

# A docker that hands `compose exec ollama ollama ...` to the client above and
# writes down the rest.
DOCKER = r'''#!__PYTHON__
import json, subprocess, sys
from pathlib import Path

here = Path(__file__).parent
args = sys.argv[1:]
if "exec" in args:
    rest = [a for a in args[args.index("exec") + 1:] if not a.startswith("-")]
    sys.exit(subprocess.run([str(here / "ollama"), *rest[2:]]).returncode)
path = here / "state.json"
state = json.loads(path.read_text())
words = [a for a in args if a in ("up", "stop", "run")]
state["notes"].append("docker " + (words[0] if words else " ".join(args)))
path.write_text(json.dumps(state))
'''

SLEEP = "#!/bin/sh\nexit 0\n"       # the waits are not what is tested


def _tools(tmp_path, *, refusals: int, models=(), offline: bool = False) -> Path:
    for name, text in (("ollama", OLLAMA), ("docker", DOCKER), ("sleep", SLEEP)):
        tool = tmp_path / name
        tool.write_text(text.replace("__PYTHON__", sys.executable))
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "state.json").write_text(json.dumps(
        {"refusals": refusals, "models": list(models), "offline": offline, "notes": []}))
    return tmp_path


def _notes(tools: Path) -> list[str]:
    return json.loads((tools / "state.json").read_text())["notes"]


def _env(tools: Path, model: str | None) -> dict:
    env = {"PATH": f"{tools}:/usr/bin:/bin"}
    if model:
        env["OLLAMA_MODEL"] = model
    return env


def _one_shot(tools: Path, model: str | None = None) -> subprocess.CompletedProcess:
    """The compose file's one-shot, as the container runs it. Compose writes
    `$$` for the shell's `$` and fills in `${OLLAMA_MODEL:-...}` the way the
    shell does, so the shell is given the same text and the same variable."""
    service = yaml.safe_load(COMPOSE_FILE.read_text())["services"]["ollama-init"]
    assert service["entrypoint"] == ["/bin/sh", "-c"]
    script = service["command"][0].replace("$$", "$")
    return subprocess.run(["/bin/sh", "-c", script], env=_env(tools, model), capture_output=True, text=True, timeout=120)


def _preload(tools: Path, model: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(PRELOAD)], env=_env(tools, model), capture_output=True, text=True, timeout=120)


def test_a_cached_model_is_found_when_the_daemon_is_not_listening_yet(tmp_path):
    tools = _tools(tmp_path, refusals=2, models=[DEFAULT_MODEL], offline=True)
    ran = _one_shot(tools)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "already cached" in ran.stdout
    assert not [n for n in _notes(tools) if n.startswith("pull")]


def test_a_missing_model_is_pulled_once_the_daemon_has_answered(tmp_path):
    tools = _tools(tmp_path, refusals=3, models=["llama3.2:3b"])
    ran = _one_shot(tools, model="granite3.3:2b")
    notes = _notes(tools)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert notes.count("pull granite3.3:2b") == 1
    assert "list" in notes[: notes.index("pull granite3.3:2b")], notes
    assert "pull refused" not in notes


def test_offline_without_the_model_the_one_shot_fails(tmp_path):
    tools = _tools(tmp_path, refusals=1, offline=True)
    ran = _one_shot(tools)
    assert ran.returncode != 0
    assert f"pull failed {DEFAULT_MODEL}" in _notes(tools)


def test_a_daemon_that_never_answers_is_said_so_and_nothing_is_pulled(tmp_path):
    tools = _tools(tmp_path, refusals=NEVER, models=[DEFAULT_MODEL])
    ran = _one_shot(tools)
    notes = _notes(tools)
    assert ran.returncode != 0
    assert "did not answer" in ran.stdout + ran.stderr
    assert 1 < len(notes) <= 120 and set(notes) == {"list refused"}, notes[:5]


def test_preload_pulls_once_the_daemon_has_answered(tmp_path):
    tools = _tools(tmp_path, refusals=2)
    ran = _preload(tools, model="granite3.3:2b")
    notes = _notes(tools)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert notes.count("pull granite3.3:2b") == 1 and "pull refused" not in notes, notes
    assert "list" in notes[: notes.index("pull granite3.3:2b")], notes
    # the daemon it started is stopped again, and the embedding model is warmed after it
    assert notes[notes.index("pull granite3.3:2b") + 1:] == ["docker stop", "docker run"], notes


def test_preload_says_when_the_daemon_never_answers(tmp_path):
    tools = _tools(tmp_path, refusals=NEVER)
    ran = _preload(tools)
    notes = _notes(tools)
    assert ran.returncode != 0
    assert "did not answer" in ran.stdout + ran.stderr
    assert not [n for n in notes if n.startswith("pull")] and "docker run" not in notes, notes[:5]
