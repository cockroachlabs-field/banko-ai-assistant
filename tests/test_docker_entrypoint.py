"""The image's entrypoint, run with stand-ins for the programs it calls."""

import os
import stat
import subprocess
from pathlib import Path

ENTRYPOINT = Path(__file__).resolve().parent.parent / "docker-entrypoint.sh"
DEFAULT_COMMAND = ["sh", "-c", "exec gunicorn --bind 0.0.0.0:5000 'banko_ai.web.app:create_app()'"]


def _run(tmp_path: Path, command: list[str], *, settings_ok: bool) -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    programs = {
        # What `banko-ai config` does with a setting missing: one line on stderr, exit 1.
        "banko-ai": ('echo "asked: $*" >> "$NOTES"\n'
                     + ("exit 0\n" if settings_ok else
                        'echo "banko-ai: GOOGLE_PROJECT_ID is required for Gemini service" >&2\nexit 1\n')),
        "gunicorn": 'echo "gunicorn started" >> "$NOTES"\n',
    }
    for name, body in programs.items():
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    notes = tmp_path / "notes"
    notes.write_text("")
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "SECRET_KEY": "set", "NOTES": str(notes), "HOME": str(tmp_path)}
    done = subprocess.run(["bash", str(ENTRYPOINT), *command], env=env, capture_output=True, text=True, timeout=30)
    done.notes = notes.read_text()  # type: ignore[attr-defined]
    return done


def test_a_missing_setting_is_said_in_one_line_before_gunicorn_starts(tmp_path):
    """Left to gunicorn, a setting the app cannot start without came as a
    worker's traceback of thirty lines with the reason at its end."""
    done = _run(tmp_path, DEFAULT_COMMAND, settings_ok=False)
    assert done.returncode == 1
    assert "banko-ai: GOOGLE_PROJECT_ID is required for Gemini service" in done.stderr
    assert "Traceback" not in done.stdout + done.stderr
    assert "gunicorn started" not in done.notes
    assert done.notes.strip() == "asked: config", "the settings are read once, by the command that only reads them"


def test_with_its_settings_the_app_starts_as_before(tmp_path):
    done = _run(tmp_path, DEFAULT_COMMAND, settings_ok=True)
    assert done.returncode == 0, done.stderr
    assert "gunicorn started" in done.notes


def test_any_other_command_is_run_without_the_settings_being_asked_for(tmp_path):
    """A shell in the image, or the CLI, which says what is missing itself."""
    done = _run(tmp_path, ["echo", "a shell"], settings_ok=False)
    assert done.returncode == 0 and "a shell" in done.stdout
    assert done.notes == ""


def test_the_entrypoint_is_what_the_image_runs():
    dockerfile = (ENTRYPOINT.parent / "Dockerfile").read_text()
    assert 'ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]' in dockerfile
    assert "exec gunicorn" in dockerfile, "the default command the entrypoint looks for"
    assert os.access(ENTRYPOINT, os.R_OK)
