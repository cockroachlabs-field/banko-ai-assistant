"""The v2 CLI: reset, seed, migrate and search run on the same services the
app uses; help is short; status points to doctor."""

import os
from datetime import date
from decimal import Decimal

import pytest
from click.testing import CliRunner

from banko_ai import cli
from banko_ai.config.catalog import get_catalog

DB = os.getenv("DATABASE_URL")
needs_db = pytest.mark.skipif(not DB, reason="DATABASE_URL not set")


def _invoke(*args, input=None):
    return CliRunner().invoke(cli.cli, list(args), input=input)


@pytest.fixture
def personas():
    from banko_ai.services.seeding import ensure_personas
    ensure_personas(DB)
    return {p.username: p.user_id for p in get_catalog().personas}


@needs_db
def test_user_ids_by_name_finds_users_and_leaves_out_strangers(personas):
    from banko_ai.services.users import user_ids_by_name
    found = user_ids_by_name(["maya", "nobody-xyz"], url=DB)
    assert found == {"maya": personas["maya"]}


@needs_db
def test_reset_defaults_to_the_personas_and_asks_first(personas, monkeypatch):
    reset = []
    monkeypatch.setattr("banko_ai.services.seeding.reset_user", lambda uid, **kw: reset.append(uid) or 10)
    declined = _invoke("reset", input="n\n")
    assert "Aborted" in declined.output and reset == []
    accepted = _invoke("reset", input="y\n")
    assert accepted.exit_code == 0, accepted.output
    assert sorted(reset) == sorted(personas.values())


@needs_db
def test_reset_names_users_it_cannot_find_and_resets_nobody(personas, monkeypatch):
    reset = []
    monkeypatch.setattr("banko_ai.services.seeding.reset_user", lambda uid, **kw: reset.append(uid) or 10)
    result = _invoke("reset", "maya", "nobody-xyz", "--yes")
    assert result.exit_code == 1 and "nobody-xyz" in result.output and reset == []


def test_seed_writes_the_personas_by_default_and_new_users_on_request(monkeypatch):
    calls = []
    monkeypatch.setattr("banko_ai.services.seeding.seed_personas",
                        lambda url=None, on_progress=None: calls.append("personas") or {"maya": 5})
    monkeypatch.setattr("banko_ai.services.seeding.seed_generated_users",
                        lambda count, months=None, url=None, on_progress=None:
                        calls.append(("users", count, months)) or ["a", "b", "c"])
    assert _invoke("seed").exit_code == 0
    result = _invoke("seed", "--users", "3", "--months", "2")
    assert result.exit_code == 0, result.output
    assert calls == ["personas", ("users", 3, 2)]
    assert "3" in result.output


def test_migrate_applies_the_registry_and_reports_what_ran(monkeypatch):
    from banko_ai.db.schema import SchemaResult
    seen = {}

    def ensure(url=None, *, force=False, primary_region=None, on_progress=None):
        seen["force"] = force
        return SchemaResult(changed=True, fingerprint="abc", statements=7, seconds=1.25)

    monkeypatch.setattr("banko_ai.db.schema.ensure_schema", ensure)
    monkeypatch.setattr("banko_ai.db.schema.run_pending_conversions", lambda url=None: ["expenses"])
    result = _invoke("migrate")
    assert result.exit_code == 0, result.output
    assert seen["force"] is True
    assert "7 statements" in result.output and "1 locality conversion" in result.output


@needs_db
def test_search_runs_the_users_own_vector_search(personas, monkeypatch):
    asked = {}

    def search(user_id, q, *, limit=20, **kw):
        asked.update(user_id=user_id, q=q, limit=limit)
        return {"items": [{"merchant": "Blue Bottle", "amount": Decimal("-4.50"), "posted_at": date(2026, 10, 1),
                           "category": "Coffee"}], "next_cursor": None}

    monkeypatch.setattr("banko_ai.services.transactions.semantic_search", search)
    result = _invoke("search", "coffee", "--user", "maya", "--limit", "5")
    assert result.exit_code == 0, result.output
    assert asked == {"user_id": personas["maya"], "q": "coffee", "limit": 5}
    assert "Blue Bottle" in result.output and "4.50" in result.output


def test_help_is_a_short_pointer():
    result = _invoke("help")
    assert result.exit_code == 0
    assert len(result.output.strip().splitlines()) <= 15
    assert "README" in result.output and "banko-ai config --docs" in result.output


def test_status_points_to_doctor():
    result = _invoke("status")
    assert result.exit_code == 2 and "banko-ai doctor" in result.output


def test_the_command_list_is_the_v2_set():
    listed = _invoke("--help").output
    for name in ("doctor", "reset", "seed", "migrate", "search", "config", "load", "run", "clear-demo-users"):
        assert f"  {name} " in listed, name
    for gone in ("status", "generate-data", "clear-data"):
        assert f"  {gone} " not in listed, gone


@needs_db
def test_reset_without_names_resets_the_personas_by_id_not_by_username(personas, monkeypatch):
    """An ordinary user who signed up as "maya" before the persona existed is
    never the one a bare reset wipes."""
    reset = []
    monkeypatch.setattr("banko_ai.services.users.user_ids_by_name", lambda names, url=None: {n: "someone-else" for n in names})
    monkeypatch.setattr("banko_ai.services.seeding.reset_user", lambda uid, **kw: reset.append(uid) or 10)
    assert _invoke("reset", "--yes").exit_code == 0
    assert sorted(reset) == sorted(personas.values())


@needs_db
def test_reset_exits_1_when_a_user_was_busy_seeding(personas, monkeypatch):
    monkeypatch.setattr("banko_ai.services.seeding.reset_user", lambda uid, **kw: 0)
    result = _invoke("reset", "maya", "--yes")
    assert result.exit_code == 1 and "busy" in result.output


def test_seed_months_needs_users():
    result = _invoke("seed", "--months", "2")
    assert result.exit_code == 2 and "--users" in result.output


def test_nothing_points_at_the_removed_status_command():
    import inspect
    assert "banko-ai status" not in inspect.getsource(cli)


# --- settings the chosen provider cannot run without -----------------------
# AI_SERVICE=gemini with no GOOGLE_PROJECT_ID, or aws with no credentials,
# ended every command in a traceback from the settings loader, doctor
# included, whose whole job is to say what is missing in one line.

def _run_cli(tmp_path, *args, **env):
    import subprocess
    import sys
    clean = {"PATH": os.environ["PATH"], "HOME": str(tmp_path),
             "DATABASE_URL": "postgresql://root@127.0.0.1:1/nothing?sslmode=disable", **env}
    return subprocess.run([sys.executable, "-m", "banko_ai.cli", *args], env=clean, cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("command", [("doctor",), ("config",), ("run", "--port", "1"), ("migrate",)])
@pytest.mark.parametrize("env, says", [
    ({"AI_SERVICE": "gemini"}, "GOOGLE_PROJECT_ID is required for Gemini service"),
    ({"AI_SERVICE": "aws"}, "AWS requires either (AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY) or AWS_PROFILE"),
])
def test_a_missing_setting_is_said_in_one_line(tmp_path, command, env, says):
    done = _run_cli(tmp_path, *command, **env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "Traceback" not in done.stdout + done.stderr
    assert done.stderr.strip().splitlines()[-1] == f"banko-ai: {says}"


def test_a_secret_key_missing_in_production_is_said_in_one_line(tmp_path):
    done = _run_cli(tmp_path, "config", AI_SERVICE="ollama", FLASK_ENV="production")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "Traceback" not in done.stdout + done.stderr
    assert done.stderr.strip().splitlines()[-1].startswith("banko-ai: SECRET_KEY must be set in production.")


def test_the_module_entry_point_says_it_the_same_way(tmp_path):
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-m", "banko_ai"], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                          env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "AI_SERVICE": "gemini",
                               "DATABASE_URL": "postgresql://root@127.0.0.1:1/nothing?sslmode=disable"})
    assert done.returncode == 1
    assert "Traceback" not in done.stdout + done.stderr
    assert "banko-ai: GOOGLE_PROJECT_ID is required for Gemini service" in done.stderr
