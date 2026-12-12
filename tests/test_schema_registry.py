"""The schema registry: inline DDL, a fingerprint so normal boots run no
DDL, a safe upgrade path, and one applier when processes race."""

import json
import os
import threading
import time

import pytest
from sqlalchemy import event, text
from sqlalchemy.engine import make_url

from banko_ai.db import schema as S
from banko_ai.db.engine import get_engine
from banko_ai.utils.db_retry import normalize_db_url

REGIONAL = S.Topology(regional=True, regions=("eu-de", "us-east", "us-south"))
PLAIN = S.Topology(regional=False)
URL = os.getenv("DATABASE_URL")
MR_URL = os.getenv("BANKO_TEST_MR_URL")


def _sql(topo):
    return {t.name: t.create_sql(topo) for t in S.tables()}


def test_fingerprint_is_stable_and_topology_aware():
    assert S.fingerprint(PLAIN) == S.fingerprint(PLAIN)
    assert S.fingerprint(PLAIN) != S.fingerprint(REGIONAL)


def test_fingerprint_changes_with_rls():
    assert S.fingerprint(PLAIN, rls=True) != S.fingerprint(PLAIN, rls=False)


def test_regional_tables_are_born_with_their_locality():
    sql = _sql(REGIONAL)
    assert sql["expenses"].endswith("LOCALITY REGIONAL BY ROW")
    assert sql["spending_signals"].endswith("LOCALITY REGIONAL BY ROW")
    assert sql["users"].endswith("LOCALITY GLOBAL")
    assert "LOCALITY" not in _sql(PLAIN)["expenses"]


def test_indexes_are_declared_inline():
    sql = _sql(PLAIN)["expenses"]
    assert "VECTOR INDEX idx_expenses_user_embedding (user_id, embedding vector_cosine_ops)" in sql
    assert "INDEX idx_expenses_user_date (user_id ASC, expense_date DESC)" in sql


def test_every_table_has_a_primary_key_and_vector_indexes_use_cosine():
    for table in S.tables():
        assert table.primary_key, table.name
        for index in table.indexes:
            if index.vector:
                assert "vector_cosine_ops" in index.columns, index.name


def test_ttl_comes_from_settings(monkeypatch):
    monkeypatch.setenv("COACH_SIGNAL_TTL_DAYS", "14")
    assert "ttl_expire_after = '14 days'" in _sql(PLAIN)["spending_signals"]


def test_locality_plan_leaves_converted_tables_alone():
    current = {"banko_meta": "GLOBAL", "expenses": "REGIONAL BY ROW", "users": "GLOBAL",
               "spending_signals": "REGIONAL BY ROW", "coach_nudges": "REGIONAL BY ROW"}
    assert S.plan_locality_conversions(current, REGIONAL) == []


def test_locality_plan_converts_only_what_differs():
    current = {"banko_meta": "GLOBAL", "expenses": "REGIONAL BY TABLE IN PRIMARY REGION",
               "users": "REGIONAL BY TABLE IN PRIMARY REGION",
               "spending_signals": "REGIONAL BY ROW", "coach_nudges": "REGIONAL BY ROW"}
    assert S.plan_locality_conversions(current, REGIONAL) == [
        "ALTER TABLE expenses SET LOCALITY REGIONAL BY ROW",
        "ALTER TABLE users SET LOCALITY GLOBAL",
    ]


def test_single_region_never_plans_locality_changes():
    assert S.plan_locality_conversions({"expenses": "anything"}, PLAIN) == []


def test_refresh_lease_raises_when_another_owner_holds_it():
    """_refresh_lease raises RuntimeError when another process holds the lease."""
    if not URL:
        pytest.skip("DATABASE_URL not set")
    url = _scratch(URL, "banko_lease_test")
    try:
        # Create banko_meta and insert a lease held by another owner
        with get_engine(url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            conn.execute(text("""
                CREATE TABLE banko_meta (
                    key STRING NOT NULL PRIMARY KEY,
                    value STRING NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """))
            conn.execute(text("""
                INSERT INTO banko_meta (key, value, updated_at)
                VALUES ('schema_lock', 'other-owner', now())
            """))

        # Trying to refresh with our owner should raise
        from banko_ai.db.schema import _refresh_lease
        with get_engine(url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            with pytest.raises(RuntimeError, match="lease was taken over"):
                _refresh_lease(conn, "our-owner")

        # Refreshing with the correct owner should succeed
        with get_engine(url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            _refresh_lease(conn, "other-owner")  # should not raise
    finally:
        _drop(URL, "banko_lease_test")


def _scratch(base: str, name: str) -> str:
    admin = get_engine(base)
    with admin.connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f"DROP DATABASE IF EXISTS {name} CASCADE"))
        conn.execute(text(f"CREATE DATABASE {name}"))
    return make_url(normalize_db_url(base)).set(database=name).render_as_string(hide_password=False)


def _drop(base: str, name: str) -> None:
    with get_engine(base).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f"DROP DATABASE IF EXISTS {name} CASCADE"))


@pytest.fixture
def scratch_url():
    if not URL:
        pytest.skip("DATABASE_URL not set")
    url = _scratch(URL, "banko_schema_test")
    yield url
    _drop(URL, "banko_schema_test")


def _tables(url):
    with get_engine(url).connect() as conn:
        return {r[0] for r in conn.execute(text("SELECT table_name FROM [SHOW TABLES] WHERE schema_name = 'public'"))}


def test_fresh_database_gets_every_table_and_a_fingerprint(scratch_url):
    result = S.ensure_schema(scratch_url)
    assert result.changed
    assert {t.name for t in S.tables()} <= _tables(scratch_url)
    with get_engine(scratch_url).connect() as conn:
        stored = conn.execute(text("SELECT value FROM banko_meta WHERE key = 'schema_fingerprint'")).scalar()
        if S.supports_rls(conn) and S.get_config().rls_mode != "off":
            # The fresh path batches the role and grants with the tables
            # and runs the policy DDL per table; every money table ends up
            # with RLS on and the policy, and the app role can read.
            from banko_ai.db import rls
            assert S.policy_tables(conn) == set(rls.RLS_TABLES)
            flagged = {r[0] for r in conn.execute(text(
                "SELECT relname FROM pg_class WHERE relrowsecurity AND relname = ANY(:t)"),
                {"t": list(rls.RLS_TABLES)})}
            assert flagged == set(rls.RLS_TABLES)
            grants = conn.execute(text(
                "SELECT count(*) FROM [SHOW GRANTS ON TABLE accounts] WHERE grantee = :r"),
                {"r": rls.APP_ROLE}).scalar()
            assert grants
    assert result.fingerprint in stored


def test_second_boot_runs_no_ddl(scratch_url):
    S.ensure_schema(scratch_url)
    seen = []
    engine = get_engine(scratch_url)

    def record(conn, cursor, statement, params, context, executemany):
        seen.append(statement.strip().split()[0].upper())

    event.listen(engine, "before_cursor_execute", record)
    try:
        result = S.ensure_schema(scratch_url)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert not result.changed
    assert not [s for s in seen if s in ("CREATE", "ALTER", "DROP", "SET")]
    # The fingerprint read, plus at most one statement the driver issues on
    # a fresh pooled connection.
    assert len(seen) <= 2, seen


def test_missing_index_is_restored(scratch_url):
    S.ensure_schema(scratch_url)
    with get_engine(scratch_url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("DROP INDEX expenses@idx_expenses_user_date"))
        conn.execute(text("DELETE FROM banko_meta WHERE key = 'schema_fingerprint'"))
    S.ensure_schema(scratch_url)
    assert "idx_expenses_user_date" in _index_names(scratch_url, "expenses")


def _index_names(url: str, table: str) -> set[str]:
    with get_engine(url).connect() as conn:
        return {str(r[0]) for r in conn.execute(text(f"SELECT index_name FROM [SHOW INDEXES FROM {table}]"))}


# Three indexes on purchases held every user's rows: by merchant, by
# category, and the vector index with no user in front of it. Nothing reads
# purchases across users by any of them. For a user CockroachDB had no
# statistics on it read one user's category or merchant through the first
# two: everyone's rows, to answer for one. The third no statement searched,
# and every purchase was written into it.
EVERY_USERS = {"idx_expenses_merchant", "idx_expenses_shopping_type", "idx_expenses_embedding"}


def test_no_index_on_purchases_holds_every_users_rows():
    """Purchases are kept apart by user: every index on them leads with the
    user, the plain one and the vector index, whose prefix column it is."""
    expenses = next(t for t in S.tables() if t.name == "expenses")
    assert not EVERY_USERS & {i.name for i in expenses.indexes}
    assert expenses.indexes and all(i.columns.split(",")[0].split()[0] == "user_id" for i in expenses.indexes)
    assert [i.name for i in expenses.indexes if i.vector] == ["idx_expenses_user_embedding"]
    for topo in (PLAIN, REGIONAL):
        assert not [name for name in EVERY_USERS if name in expenses.create_sql(topo)]


def test_a_new_database_is_made_without_them(scratch_url):
    S.ensure_schema(scratch_url)
    names = _index_names(scratch_url, "expenses")
    assert not EVERY_USERS & names
    assert {"idx_expenses_user_date", "idx_expenses_user_embedding"} <= names


def _as_the_release_before_left_it(url: str) -> None:
    """A database an earlier release set up: the three indexes are there, a
    purchase is in them, and the fingerprint is that release's."""
    S.ensure_schema(url)
    with get_engine(url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("CREATE INDEX idx_expenses_merchant ON expenses (merchant ASC)"))
        conn.execute(text("CREATE INDEX idx_expenses_shopping_type ON expenses (shopping_type ASC)"))
        conn.execute(text("CREATE VECTOR INDEX IF NOT EXISTS idx_expenses_embedding ON expenses "
                          "(embedding vector_cosine_ops)"))
        conn.execute(text("INSERT INTO expenses (user_id, expense_date, expense_amount, shopping_type, merchant, "
                          "payment_method, embedding) VALUES (:u, current_date, 9.99, 'Coffee', 'Blue Bottle', "
                          "'Credit Card', :v)"), {"u": _USER, "v": _VECTOR})
        stored = json.loads(conn.execute(text("SELECT value FROM banko_meta WHERE key = 'schema_fingerprint'")).scalar())
        stored["fingerprint"] = "the-release-before"
        conn.execute(text("UPDATE banko_meta SET value = :v WHERE key = 'schema_fingerprint'"), {"v": json.dumps(stored)})


def test_a_database_that_has_them_loses_them_on_its_next_boot(scratch_url):
    """The registry only ever added what was missing, so taking an index out
    of it left the index in every database that already had it. An upgrade
    drops the three, once: the purchases stay, the indexes that lead with
    the user stay and still find them, and the boot after that runs nothing."""
    from banko_ai.services._vector import nearest
    from banko_ai.services.transactions import _EXPENSE_SEARCH
    _as_the_release_before_left_it(scratch_url)
    assert EVERY_USERS <= _index_names(scratch_url, "expenses")
    assert S.schema_state(scratch_url) == "outdated"
    result = S.ensure_schema(scratch_url)
    assert result.changed
    names = _index_names(scratch_url, "expenses")
    assert not EVERY_USERS & names
    assert {"idx_expenses_user_date", "idx_expenses_user_embedding"} <= names
    with get_engine(scratch_url).connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM expenses WHERE merchant = 'Blue Bottle'")).scalar() == 1
        assert len(nearest(conn, user_id=_USER, qvec=_VECTOR, k=3, **_EXPENSE_SEARCH)) == 1    # by the per-user index
        assert S._dropped_index_upgrade(conn, PLAIN) == []         # nothing left for the next upgrade to do
    assert not S.ensure_schema(scratch_url).changed


@pytest.mark.skipif(not MR_URL, reason="BANKO_TEST_MR_URL not set")
def test_a_multi_region_database_that_has_them_loses_them_too():
    """On a REGIONAL BY ROW table each index is one partition per region."""
    name = "banko_dropped_index_mr_test"
    url = _scratch(MR_URL, name)
    try:
        _as_the_release_before_left_it(url)
        with get_engine(url).connect() as conn:
            assert conn.execute(text("SELECT locality FROM [SHOW TABLES] WHERE table_name = 'expenses'")
                                ).scalar() == "REGIONAL BY ROW"
        assert EVERY_USERS <= _index_names(url, "expenses")
        started = time.monotonic()
        assert S.ensure_schema(url).changed
        print(f"registry applied again on a multi-region database in {time.monotonic() - started:.1f}s")
        assert not EVERY_USERS & _index_names(url, "expenses")
        assert {"idx_expenses_user_date", "idx_expenses_user_embedding"} <= _index_names(url, "expenses")
        assert not S.ensure_schema(url).changed
    finally:
        _drop(MR_URL, name)


def test_upgrade_from_v13_schema(scratch_url):
    """Tables as banko 1.3.x left them: indexes created separately, no banko_meta."""
    with get_engine(scratch_url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("""
            CREATE TABLE expenses (
                expense_id UUID PRIMARY KEY DEFAULT gen_random_uuid(), user_id UUID NOT NULL,
                expense_date DATE NOT NULL, expense_amount DECIMAL(10,2) NOT NULL,
                shopping_type STRING NOT NULL, description STRING, merchant STRING,
                payment_method STRING NOT NULL, recurring BOOL DEFAULT false, tags STRING[],
                embedding VECTOR(384), created_at TIMESTAMP DEFAULT now())"""))
        conn.execute(text("""
            CREATE TABLE users (
                user_id UUID PRIMARY KEY DEFAULT gen_random_uuid(), username STRING NOT NULL UNIQUE,
                spending_style STRING NOT NULL, home_region STRING,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(), demo_user BOOL NOT NULL DEFAULT true)
            WITH (ttl_expire_after = '30 days')"""))
        conn.execute(text("INSERT INTO expenses (user_id, expense_date, expense_amount, shopping_type, payment_method) "
                          "VALUES (gen_random_uuid(), current_date, 9.99, 'Coffee', 'Credit Card')"))
    result = S.ensure_schema(scratch_url)
    assert result.changed
    assert {t.name for t in S.tables()} <= _tables(scratch_url)
    with get_engine(scratch_url).connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM expenses")).scalar() == 1
        kinds = {r[0]: r[1] for r in conn.execute(text(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'expenses'"))}
        users_ddl = conn.execute(text("SHOW CREATE TABLE users")).fetchone()[1]
    assert kinds["created_at"] == "timestamp with time zone"
    assert "ttl_expire_after" not in users_ddl


_USER, _VECTOR = "11111111-1111-1111-1111-111111111111", "[" + ",".join(["0.05"] * 384) + "]"


def _pre_cosine_expenses(url: str, locality: str = "") -> None:
    """expenses as a release before 1.0.36 created it, with three of one user's rows."""
    with get_engine(url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("""
            CREATE TABLE expenses (
                expense_id UUID PRIMARY KEY DEFAULT gen_random_uuid(), user_id UUID NOT NULL,
                expense_date DATE NOT NULL, expense_amount DECIMAL(10,2) NOT NULL,
                shopping_type STRING NOT NULL, description STRING, merchant STRING,
                payment_method STRING NOT NULL, recurring BOOL DEFAULT false, tags STRING[],
                embedding VECTOR(384), created_at TIMESTAMP DEFAULT now(),
                VECTOR INDEX idx_expenses_embedding (embedding vector_l2_ops),
                VECTOR INDEX idx_expenses_user_embedding (user_id, embedding vector_l2_ops),
                INDEX idx_expenses_user_date (user_id ASC, expense_date DESC))""" + (f" LOCALITY {locality}" if locality else "")))
        for _ in range(3):
            conn.execute(text("INSERT INTO expenses (user_id, expense_date, expense_amount, shopping_type, payment_method, "
                              "embedding) VALUES (:u, current_date, 9.99, 'Coffee', 'Credit Card', :v)"),
                         {"u": _USER, "v": _VECTOR})


def _expense_vector_indexes(url: str) -> dict[str, str]:
    with get_engine(url).connect() as conn:
        return {str(name): str(definition).split(" USING ")[1] for name, definition in conn.execute(text(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'expenses' AND indexdef LIKE '%cspann%'"))}


_L2 = {"idx_expenses_embedding": "cspann (embedding vector_l2_ops)",
       "idx_expenses_user_embedding": "cspann (user_id, embedding vector_l2_ops)"}
# The per-user index is built again with cosine. The one with no user in front is not: it is dropped.
_COSINE = {"idx_expenses_user_embedding": "cspann (user_id, embedding vector_cosine_ops)"}


def test_vector_indexes_from_before_the_cosine_change_are_rebuilt(scratch_url):
    """A database first created before 1.0.36 holds L2 vector indexes under
    the names the registry gives its cosine ones, and every 1.x release since
    created them IF NOT EXISTS, so they were never replaced. A cosine search
    pinned to such an index is an error, so the upgrade builds the per-user
    one again. The one that held every user's rows goes instead."""
    from banko_ai.services._vector import nearest
    from banko_ai.services.transactions import _EXPENSE_SEARCH
    _pre_cosine_expenses(scratch_url)
    assert S.ensure_schema(scratch_url).changed
    assert _expense_vector_indexes(scratch_url) == _COSINE
    with get_engine(scratch_url).connect() as conn:
        found = nearest(conn, user_id=_USER, qvec=_VECTOR, k=3, **_EXPENSE_SEARCH)
        assert len(found) == 3  # the rows 1.x left, through the index 2.0 pins
        # With the indexes current there is nothing left for the next upgrade to do.
        assert S._vector_ops_upgrade(conn, PLAIN) == []


def test_a_database_an_earlier_build_of_2_0_stamped_is_repaired_on_its_next_boot(scratch_url, monkeypatch):
    """A 2.0 build from before that upgrade left the L2 indexes and a
    fingerprint that says current, and a boot that finds the schema current
    runs nothing. The registry version moved with the upgrade, so the next
    boot applies the registry once more, and a boot that dies halfway is
    picked up by the one after."""
    _pre_cosine_expenses(scratch_url)
    with monkeypatch.context() as earlier:
        earlier.setattr(S, "REGISTRY_VERSION", 2)
        earlier.setattr(S, "UPGRADES", tuple(u for u in S.UPGRADES
                                             if u not in (S._vector_ops_upgrade, S._dropped_index_upgrade)))
        assert S.ensure_schema(scratch_url).changed
        assert not S.ensure_schema(scratch_url).changed  # that build's own next boot: current
    assert _expense_vector_indexes(scratch_url) == _L2
    assert S.ensure_schema(scratch_url).changed
    assert _expense_vector_indexes(scratch_url) == _COSINE
    assert not S.ensure_schema(scratch_url).changed


def test_concurrent_boots_apply_schema_once(scratch_url):
    results, errors = [], []

    def boot():
        try:
            results.append(S.ensure_schema(scratch_url))
        except Exception as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=boot) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not errors, errors
    assert sum(r.changed for r in results) == 1
    assert {t.name for t in S.tables()} <= _tables(scratch_url)


def test_stale_lease_takeover(scratch_url):
    """A stale lease row is taken over instead of timing out."""
    # Create banko_meta and insert a stale lease
    with get_engine(scratch_url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS banko_meta (
                key STRING NOT NULL PRIMARY KEY,
                value STRING NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """))
        # Insert a lease that expired 10 minutes ago
        conn.execute(text("""
            INSERT INTO banko_meta (key, value, updated_at)
            VALUES ('schema_lock', 'dead-owner', now() - INTERVAL '10 minutes')
        """))

    # ensure_schema should take over the stale lease and apply promptly
    started = time.monotonic()
    result = S.ensure_schema(scratch_url)
    elapsed = time.monotonic() - started

    assert result.changed
    assert elapsed < 30  # well under the lease TTL
    assert {t.name for t in S.tables()} <= _tables(scratch_url)


@pytest.mark.skipif(not MR_URL, reason="BANKO_TEST_MR_URL not set")
def test_fresh_multi_region_database_is_born_regional():
    url = _scratch(MR_URL, "banko_schema_mr_test")
    try:
        started = time.monotonic()
        result = S.ensure_schema(url)
        elapsed = time.monotonic() - started
        with get_engine(url).connect() as conn:
            localities = {r[0]: r[1] for r in conn.execute(text(
                "SELECT table_name, locality FROM [SHOW TABLES] WHERE schema_name = 'public'"))}
        assert result.changed and not result.pending_conversions
        assert localities["expenses"] == "REGIONAL BY ROW"
        assert localities["users"] == "GLOBAL"
        with get_engine(url).connect() as conn:
            expenses_ddl = conn.execute(text("SELECT create_statement FROM [SHOW CREATE TABLE expenses]")).scalar()
            transfer_keys = _unique_indexes(conn, "transfers")
        # Region-scoped keys: an insert checks uniqueness in its own region only.
        assert "PRIMARY KEY (crdb_region ASC, expense_id ASC)" in expenses_ddl
        assert transfer_keys.get("transfers_pkey") == ["crdb_region", "transfer_id"]
        assert ["crdb_region", "user_id", "idempotency_key"] in transfer_keys.values()
        assert ["user_id", "idempotency_key"] not in transfer_keys.values()
        print(f"fresh multi-region schema in {elapsed:.1f}s")
        # 26 tables, six of them with row-level security, measured 105 to 125 s
        # on a 6-node, 3-region cluster with realistic latency (October 2026).
        # The per-table CREATE INDEX plus SET LOCALITY this replaced took 82 s
        # for a single empty table.
        assert elapsed < 180
    finally:
        _drop(MR_URL, "banko_schema_mr_test")


@pytest.mark.skipif(not MR_URL, reason="BANKO_TEST_MR_URL not set")
@pytest.mark.parametrize("locality", ["REGIONAL BY ROW", "REGIONAL BY TABLE IN PRIMARY REGION"])
def test_pre_cosine_vector_indexes_are_rebuilt_on_a_multi_region_database(locality):
    """The two shapes an old database has on a multi-region cluster: the
    table 1.3 already made REGIONAL BY ROW, rebuilt in place, and the one
    still REGIONAL BY TABLE, rebuilt and then converted by the locality step."""
    from banko_ai.services._vector import nearest
    from banko_ai.services.transactions import _EXPENSE_SEARCH
    name = "banko_pre_cosine_mr_test"
    url = _scratch(MR_URL, name)
    try:
        with get_engine(url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            regions = [str(r[0]) for r in conn.execute(text("SELECT region FROM [SHOW REGIONS FROM CLUSTER]"))]
            conn.execute(text(f'ALTER DATABASE {name} SET PRIMARY REGION "{regions[0]}"'))
            for region in regions[1:]:
                conn.execute(text(f'ALTER DATABASE {name} ADD REGION "{region}"'))
        _pre_cosine_expenses(url, locality)
        assert S.ensure_schema(url).changed
        assert _expense_vector_indexes(url) == _COSINE
        S.run_pending_conversions(url)
        assert _expense_vector_indexes(url) == _COSINE
        with get_engine(url).connect() as conn:
            where = conn.execute(text("SELECT locality FROM [SHOW TABLES] WHERE table_name = 'expenses'")).scalar()
            found = nearest(conn, user_id=_USER, qvec=_VECTOR, k=3, **_EXPENSE_SEARCH)
        assert where == "REGIONAL BY ROW" and len(found) == 3
    finally:
        _drop(MR_URL, name)


def _unique_indexes(conn, table: str) -> dict[str, list[str]]:
    """Unique indexes and their explicit key columns (implicit ones left out)."""
    out: dict[str, list[str]] = {}
    for name, column, implicit in conn.execute(text(
            f"SELECT index_name, column_name, implicit FROM [SHOW INDEXES FROM {table}] "
            "WHERE NOT non_unique AND NOT storing ORDER BY index_name, seq_in_index")):
        if not implicit:
            out.setdefault(str(name), []).append(str(column))
    return out


def test_regional_money_keys_lead_with_the_region():
    """On a multi-region database a key without the region is checked in
    every region on each insert, so the expense id and the transfer
    idempotency key lead with crdb_region there."""
    sql = _sql(REGIONAL)
    assert "crdb_region crdb_internal_region NOT VISIBLE NOT NULL" in sql["expenses"]
    assert "PRIMARY KEY (crdb_region, expense_id)" in sql["expenses"]
    assert "UNIQUE (crdb_region, user_id, idempotency_key)" in sql["transfers"]
    assert "UNIQUE (user_id, idempotency_key)" not in sql["transfers"]
    # INSERT ... ON CONFLICT checks a global primary key in every region even
    # when the database generates it, so the transfer id leads with the region too.
    assert "PRIMARY KEY (crdb_region, transfer_id)" in sql["transfers"]


def test_single_region_keys_are_unchanged():
    sql = _sql(PLAIN)
    assert "PRIMARY KEY (expense_id)" in sql["expenses"] and "crdb_region" not in sql["expenses"]
    assert "UNIQUE (user_id, idempotency_key)" in sql["transfers"] and "crdb_region" not in sql["transfers"]


@pytest.mark.skipif(not URL, reason="DATABASE_URL not set")
def test_the_transfer_key_upgrade_leaves_single_region_databases_alone():
    with get_engine(URL).connect() as conn:
        assert S._scoped_transfer_key_upgrade(conn, PLAIN) == []
        assert S._scoped_transfer_key_upgrade(conn, REGIONAL) == []  # no crdb_region on this cluster


@pytest.mark.skipif(not MR_URL, reason="BANKO_TEST_MR_URL not set")
def test_an_existing_regional_transfers_table_gets_the_region_scoped_key():
    """Databases made multi-region by an older release keep a global
    idempotency key; the upgrade swaps it for the region-scoped one in place
    (the expenses primary key cannot be rebuilt in place on CockroachDB 26.3)."""
    url = _scratch(MR_URL, "banko_scoped_key_test")
    try:
        with get_engine(url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            regions = [str(r[0]) for r in conn.execute(text("SELECT region FROM [SHOW REGIONS FROM CLUSTER]"))]
            conn.execute(text(f'ALTER DATABASE banko_scoped_key_test SET PRIMARY REGION "{regions[0]}"'))
            conn.execute(text("CREATE TABLE transfers (transfer_id UUID NOT NULL DEFAULT gen_random_uuid(), "
                              "user_id UUID NOT NULL, idempotency_key STRING NOT NULL, PRIMARY KEY (transfer_id), "
                              "UNIQUE (user_id, idempotency_key)) LOCALITY REGIONAL BY ROW"))
            statements = S._scoped_transfer_key_upgrade(conn, S.Topology(regional=True))
            assert statements
            for sql in statements:
                conn.execute(text(sql))
            keys = _unique_indexes(conn, "transfers")
            assert S._scoped_transfer_key_upgrade(conn, S.Topology(regional=True)) == []
        assert ["crdb_region", "user_id", "idempotency_key"] in keys.values()
        assert ["user_id", "idempotency_key"] not in keys.values()
    finally:
        _drop(MR_URL, "banko_scoped_key_test")


MONEY = ("categories", "accounts", "transfers", "ledger_entries", "goals", "user_data_versions")


def test_money_tables_are_registered_with_their_locality():
    sql = _sql(REGIONAL)
    assert "LOCALITY GLOBAL" in sql["categories"]
    for name in ("accounts", "transfers", "ledger_entries", "goals", "user_data_versions", "user_budgets"):
        assert sql[name].endswith("LOCALITY REGIONAL BY ROW"), name
    plain = _sql(PLAIN)
    assert all("LOCALITY" not in plain[name] for name in MONEY)


def test_money_columns_follow_the_spec():
    sql = _sql(PLAIN)
    assert "balance DECIMAL(14,2) NOT NULL DEFAULT 0" in sql["accounts"]
    assert "CHECK (kind IN ('checking', 'savings', 'credit'))" in sql["accounts"]
    assert "UNIQUE (user_id, idempotency_key)" in sql["transfers"]
    assert "CHECK (amount > 0)" in sql["transfers"]
    assert ("INDEX ledger_user_idx (user_id, posted_at DESC) "
            "STORING (account_id, amount, kind, description, expense_id)") in sql["ledger_entries"]
    assert "INDEX ledger_expense_idx (expense_id)" in sql["ledger_entries"]
    assert "display_name STRING" in sql["users"]
    assert "avatar_color STRING" in sql["users"]


def test_storing_renders_inline_and_standalone():
    idx = S.Index("t_user_idx", "user_id", storing="a, b")
    assert idx.inline() == "INDEX t_user_idx (user_id) STORING (a, b)"
    assert idx.create("t") == "CREATE INDEX IF NOT EXISTS t_user_idx ON t (user_id) STORING (a, b)"


@pytest.mark.skipif(not URL, reason="DATABASE_URL not set")
def test_foundation_database_gains_money_tables_without_losing_data(scratch_url):
    S.ensure_schema(scratch_url)
    eng = get_engine(scratch_url)
    with eng.begin() as c:
        c.execute(text("INSERT INTO users (user_id, username, spending_style) "
                       "VALUES ('00000000-0000-0000-0000-00000000f001', 'keeper', 'saver')"))
        for name in MONEY:
            c.execute(text(f"DROP TABLE {name}"))
        c.execute(text("ALTER TABLE users DROP COLUMN display_name"))
        c.execute(text("ALTER TABLE users DROP COLUMN avatar_color"))
        c.execute(text("DELETE FROM banko_meta WHERE key = 'schema_fingerprint'"))
    result = S.ensure_schema(scratch_url)
    assert result.changed
    assert set(MONEY) <= _tables(scratch_url)
    with eng.connect() as c:
        assert c.execute(text("SELECT username, display_name FROM users "
                              "WHERE user_id = '00000000-0000-0000-0000-00000000f001'")).fetchone() == ("keeper", None)
        from banko_ai.db.regions import has_region_column
        assert has_region_column(c, "accounts") is False  # single node: no crdb_region


def test_region_columns():
    from banko_ai.db.regions import region_columns
    assert region_columns(None) == ("", "")
    assert region_columns("eu-de") == ("crdb_region, ", "CAST(:crdb_region AS crdb_internal_region), ")


def test_has_region_column_cache_never_stores_password():
    from unittest.mock import Mock

    from banko_ai.db import regions

    # Create a stub connection with a URL containing "secret"
    stub_conn = Mock()
    stub_conn.engine.url = make_url("cockroachdb+psycopg://u:secret@h:26257/db")
    stub_conn.execute.return_value.fetchone.return_value = (1,)

    # Call has_region_column, which should cache the result
    result = regions.has_region_column(stub_conn, "test_table")
    assert result is True

    # Verify "secret" doesn't appear in any cache keys
    for url_str, table_name in regions._region_columns_seen:
        assert "secret" not in url_str, f"Password leaked in cache key: {url_str}"


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="DATABASE_URL not set")
def test_money_region_waits_until_every_money_table_has_crdb_region(monkeypatch):
    """Mid conversion, expenses may carry crdb_region while a money table
    does not yet; pinning the region then would fail the insert."""
    from banko_ai.db import regions
    from tests._money import drop_user, make_user

    monkeypatch.setattr(regions, "regional_tables_ready", lambda url: True)
    uid = make_user(home_region="us-east1")
    try:
        with get_engine().connect() as c:
            assert regions.money_region(c, uid) is None  # single node: no money table has crdb_region
    finally:
        drop_user(uid)


def _meta_with_lease(url: str, owner: str, age_seconds: int) -> None:
    with get_engine(url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS banko_meta (
                key STRING NOT NULL PRIMARY KEY,
                value STRING NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """))
        conn.execute(text("UPSERT INTO banko_meta (key, value, updated_at) "
                          "VALUES ('schema_lock', :o, now() - :age * INTERVAL '1 second')"),
                     {"o": owner, "age": age_seconds})


def _lease_age_seconds(url: str) -> float:
    with get_engine(url).connect() as conn:
        return float(conn.execute(text(
            "SELECT extract(epoch FROM now() - updated_at) FROM banko_meta WHERE key = 'schema_lock'")).scalar())


def test_a_lease_a_dead_process_left_is_taken_over_within_a_minute(scratch_url):
    """A boot killed mid-apply leaves its lease behind. The next boot waits
    for it to go stale, so that wait is what a dead process costs."""
    _meta_with_lease(scratch_url, "dead-owner", age_seconds=90)
    with get_engine(scratch_url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        assert S._acquire_lock(conn, "me") is True
        assert conn.execute(text("SELECT value FROM banko_meta WHERE key = 'schema_lock'")).scalar() == "me"


def test_the_lease_stays_fresh_while_one_statement_runs_long(scratch_url, monkeypatch):
    """An index backfill on a populated database can run for minutes inside
    one statement. The lease is kept fresh beside it, so a short TTL never
    hands the schema to a second process mid-apply."""
    monkeypatch.setattr(S, "LEASE_HEARTBEAT_SECONDS", 0.2)
    _meta_with_lease(scratch_url, "me", age_seconds=50)
    heartbeat = S.LeaseHeartbeat(get_engine(scratch_url), "me")
    heartbeat.start()
    try:
        time.sleep(1.0)
        assert _lease_age_seconds(scratch_url) < 5
        assert not heartbeat.lost.is_set()
        with get_engine(scratch_url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            conn.execute(text("UPDATE banko_meta SET value = 'other' WHERE key = 'schema_lock'"))
        assert heartbeat.lost.wait(5), "the heartbeat never noticed the takeover"
    finally:
        heartbeat.stop()


def test_a_boot_waits_for_a_live_apply_longer_than_the_lease_ttl(scratch_url, monkeypatch):
    """A live apply can outlast the lease TTL many times over (six minutes on
    a three-region cluster). The waiter keeps waiting while the lease is
    fresh, and takes the finished schema when the fingerprint lands."""
    monkeypatch.setattr(S, "LOCK_TTL_SECONDS", 2)
    monkeypatch.setattr(S, "LEASE_HEARTBEAT_SECONDS", 0.5)
    monkeypatch.setattr(S, "APPLY_WAIT_SECONDS", 30)
    _meta_with_lease(scratch_url, "holder", age_seconds=0)
    heartbeat = S.LeaseHeartbeat(get_engine(scratch_url), "holder")
    heartbeat.start()

    def finish():
        time.sleep(5)  # longer than the TTL: only the heartbeat keeps the lease alive
        with get_engine(scratch_url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            conn.execute(text("UPSERT INTO banko_meta (key, value, updated_at) VALUES ('schema_fingerprint', :v, now())"),
                         {"v": json.dumps({"fingerprint": "fp-1"})})
        heartbeat.stop()

    threading.Thread(target=finish, daemon=True).start()
    try:
        with get_engine(scratch_url).connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            took_over = S._wait_for(conn, "fp-1", "me")
            assert took_over is False
            assert conn.execute(text("SELECT value FROM banko_meta WHERE key = 'schema_lock'")).scalar() == "holder"
    finally:
        heartbeat.stop()


@pytest.mark.skipif(not URL, reason="DATABASE_URL not set")
def test_a_single_region_database_has_no_region_scoped_keys():
    from banko_ai.db.regions import scoped_key

    with get_engine(URL).connect() as conn:
        assert scoped_key(conn, "expenses") is False and scoped_key(conn, "transfers") is False


def test_reads_name_the_home_region_only_when_that_is_safe_and_useful(monkeypatch):
    """A read may name the user's region when the connection has no
    row-level security (CockroachDB keeps the filter out of an RLS scan),
    the money tables are REGIONAL BY ROW, and all the user's money rows are
    in their home region; otherwise reads stay as they are."""
    from banko_ai.db import regions as R
    from banko_ai.db import rls

    monkeypatch.setattr(R, "is_regional_deployment", lambda url: True)
    monkeypatch.setattr(R, "money_tables_regional", lambda url: True)
    monkeypatch.setattr(R, "user_home_region", lambda user_id, url=None: {"u1": "eu-west-1", "u2": "us-east-1"}.get(user_id))
    monkeypatch.setattr(R, "rows_home", lambda user_id, region, url=None: user_id == "u1")
    monkeypatch.setattr(rls, "app_url", lambda: "postgresql://banko_app@db:26257/defaultdb")
    assert R.read_region("u1", None) == "eu-west-1"
    assert R.read_region("u1", "postgresql://root@db:26257/defaultdb?application_name=banko-load") == "eu-west-1"
    assert R.read_region("u1", "postgresql://banko_app@db:26257/defaultdb") is None  # the RLS path
    assert R.read_region("u2", None) is None    # some rows live elsewhere
    assert R.read_region("u3", None) is None    # no home region
    monkeypatch.setattr(R, "money_tables_regional", lambda url: False)
    assert R.read_region("u1", None) is None


# --- a signal goes while its nudge is still kept ---------------------------
# Signals are kept 30 days and nudges 90, and a nudge points at its signal.
# The reference used to forbid deleting a signal that had a nudge, which is
# what row-level TTL does on day 30: the job failed on the first such row,
# every run, and no signal with a nudge ever expired. Seen on a real
# database: "delete on table spending_signals violates foreign key
# constraint coach_nudges_signal_id_fkey".

_NUDGE_FK = "coach_nudges_signal_id_fkey"
_SIGNAL_USER = "00000000-0000-0000-0000-00000000051a"


def _nudge_rule(url: str) -> list[tuple[str, str]]:
    """Every reference from coach_nudges to spending_signals: its name and
    what a delete does ('a' forbids it, 'n' sets the reference to null)."""
    with get_engine(url).connect() as conn:
        return [(str(name), str(action)) for name, action in conn.execute(text(
            "SELECT c.conname, c.confdeltype FROM pg_constraint AS c "
            "JOIN pg_class AS child ON child.oid = c.conrelid JOIN pg_class AS parent ON parent.oid = c.confrelid "
            "WHERE c.contype = 'f' AND child.relname = 'coach_nudges' AND parent.relname = 'spending_signals'"))]


def _a_signal_with_its_nudge(url: str, key: str = "expiry-1") -> tuple[str, str]:
    with get_engine(url).begin() as conn:
        signal = conn.execute(text(
            "INSERT INTO spending_signals (user_id, signal_type, severity, payload, idempotency_key, consumed_at) "
            "VALUES (:u, 'budget_threshold', 'warn', '{}', :k, now()) RETURNING signal_id"),
            {"u": _SIGNAL_USER, "k": key}).scalar()
        nudge = conn.execute(text(
            "INSERT INTO coach_nudges (signal_id, user_id, message) VALUES (:s, :u, 'a nudge') RETURNING nudge_id"),
            {"s": signal, "u": _SIGNAL_USER}).scalar()
    return str(signal), str(nudge)


def _delete_signal(url: str, signal: str) -> None:
    with get_engine(url).begin() as conn:
        conn.execute(text("DELETE FROM spending_signals WHERE signal_id = :s"), {"s": signal})


def _signal_of(url: str, nudge: str):
    with get_engine(url).connect() as conn:
        return conn.execute(text("SELECT signal_id, message FROM coach_nudges WHERE nudge_id = :n"),
                            {"n": nudge}).fetchone()


def test_the_registry_lets_a_signal_go_before_its_nudge():
    for topo in (PLAIN, REGIONAL):
        assert "signal_id UUID REFERENCES spending_signals(signal_id) ON DELETE SET NULL" in _sql(topo)["coach_nudges"]


def test_a_signal_can_be_deleted_while_its_nudge_stays(scratch_url):
    S.ensure_schema(scratch_url)
    assert _nudge_rule(scratch_url) == [(_NUDGE_FK, "n")]
    signal, nudge = _a_signal_with_its_nudge(scratch_url)
    _delete_signal(scratch_url, signal)             # what row-level TTL does on day 30
    row = _signal_of(scratch_url, nudge)
    assert row is not None and row[0] is None and row[1] == "a nudge"


def test_a_nudge_still_cannot_be_written_for_a_signal_that_is_gone(scratch_url):
    """The Kafka consumer leans on this: a signal deleted while its nudge was
    being written must not leave a nudge behind for a deleted account."""
    from sqlalchemy.exc import IntegrityError
    S.ensure_schema(scratch_url)
    with pytest.raises(IntegrityError), get_engine(scratch_url).begin() as conn:
        conn.execute(text("INSERT INTO coach_nudges (signal_id, user_id, message) "
                          "VALUES (gen_random_uuid(), :u, 'orphan')"), {"u": _SIGNAL_USER})


def _as_2_0_1_left_the_reference(url: str) -> tuple[str, str]:
    """A database 2.0.1 set up: the reference forbids the delete, a signal
    with its nudge is in it, and the fingerprint is that release's."""
    S.ensure_schema(url)
    with get_engine(url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f"ALTER TABLE coach_nudges DROP CONSTRAINT {_NUDGE_FK}"))
        conn.execute(text(f"ALTER TABLE coach_nudges ADD CONSTRAINT {_NUDGE_FK} FOREIGN KEY (signal_id) "
                          "REFERENCES spending_signals (signal_id)"))
        stored = json.loads(conn.execute(text("SELECT value FROM banko_meta WHERE key = 'schema_fingerprint'")).scalar())
        stored["fingerprint"] = "the-release-before"
        conn.execute(text("UPDATE banko_meta SET value = :v WHERE key = 'schema_fingerprint'"), {"v": json.dumps(stored)})
    return _a_signal_with_its_nudge(url)


def test_a_user_is_removed_whole_from_a_database_that_has_not_had_its_next_boot(scratch_url):
    """`banko-ai clear-demo-users` runs no schema step, and neither does a
    boot whose schema step failed. With a user's signals deleted before
    their nudges, the reference 2.0.1 left refused the delete for anyone who
    has a nudge, and everyone who signed up has one: by then their accounts
    and conversations were gone, their purchases and the account itself
    still there."""
    from banko_ai.services.users import delete_users
    _as_2_0_1_left_the_reference(scratch_url)
    assert _nudge_rule(scratch_url) == [(_NUDGE_FK, "a")]
    delete_users([_SIGNAL_USER], url=scratch_url)
    with get_engine(scratch_url).connect() as conn:
        left = conn.execute(text(
            "SELECT (SELECT count(*) FROM spending_signals WHERE user_id = :u), "
            "(SELECT count(*) FROM coach_nudges WHERE user_id = :u)"), {"u": _SIGNAL_USER}).fetchone()
    assert tuple(left) == (0, 0)


def test_a_database_from_before_lets_signals_go_after_its_next_boot(scratch_url):
    from sqlalchemy.exc import IntegrityError
    signal, nudge = _as_2_0_1_left_the_reference(scratch_url)
    assert _nudge_rule(scratch_url) == [(_NUDGE_FK, "a")]
    with pytest.raises(IntegrityError):
        _delete_signal(scratch_url, signal)         # as 2.0.1 had it: this is the failing TTL job
    assert S.schema_state(scratch_url) == "outdated"
    assert S.ensure_schema(scratch_url).changed
    assert _nudge_rule(scratch_url) == [(_NUDGE_FK, "n")]
    assert str(_signal_of(scratch_url, nudge)[0]) == signal, "the upgrade keeps every nudge with its signal"
    _delete_signal(scratch_url, signal)
    assert _signal_of(scratch_url, nudge)[0] is None
    with get_engine(scratch_url).connect() as conn:
        assert S._nudge_signal_upgrade(conn, PLAIN) == []    # nothing left for the next upgrade to do
    assert not S.ensure_schema(scratch_url).changed


def test_an_upgrade_that_stopped_between_its_two_statements_is_finished(scratch_url):
    """The old reference is dropped and the new one added. A boot that died
    in between leaves none, and the next one has to add it."""
    _as_2_0_1_left_the_reference(scratch_url)
    with get_engine(scratch_url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f"ALTER TABLE coach_nudges DROP CONSTRAINT {_NUDGE_FK}"))
    assert _nudge_rule(scratch_url) == []
    assert S.ensure_schema(scratch_url).changed
    assert _nudge_rule(scratch_url) == [(_NUDGE_FK, "n")]


def test_a_nudge_whose_signal_went_while_nothing_held_it_does_not_stop_the_boot(scratch_url):
    """Between the two statements nothing holds a nudge to its signal. A
    signal deleted then (a removed user, a day back on the release before)
    leaves a nudge that points nowhere. The reference cannot be added over
    such a row, and the schema step would fail on every boot from then on."""
    signal, nudge = _as_2_0_1_left_the_reference(scratch_url)
    kept_signal, kept_nudge = _a_signal_with_its_nudge(scratch_url, key="expiry-kept")
    with get_engine(scratch_url).connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f"ALTER TABLE coach_nudges DROP CONSTRAINT {_NUDGE_FK}"))
    _delete_signal(scratch_url, signal)
    assert str(_signal_of(scratch_url, nudge)[0]) == signal, "the nudge points at a signal that is gone"
    assert S.ensure_schema(scratch_url).changed
    assert _nudge_rule(scratch_url) == [(_NUDGE_FK, "n")]
    assert _signal_of(scratch_url, nudge)[0] is None
    assert str(_signal_of(scratch_url, kept_nudge)[0]) == kept_signal, "a nudge whose signal is there keeps it"
    assert not S.ensure_schema(scratch_url).changed


@pytest.mark.skipif(not MR_URL, reason="BANKO_TEST_MR_URL not set")
def test_a_multi_region_database_from_before_lets_signals_go_too():
    name = "banko_nudge_rule_mr_test"
    url = _scratch(MR_URL, name)
    try:
        signal, nudge = _as_2_0_1_left_the_reference(url)
        with get_engine(url).connect() as conn:
            assert conn.execute(text("SELECT locality FROM [SHOW TABLES] WHERE table_name = 'coach_nudges'")
                                ).scalar() == "REGIONAL BY ROW"
        assert _nudge_rule(url) == [(_NUDGE_FK, "a")]
        started = time.monotonic()
        assert S.ensure_schema(url).changed
        print(f"registry applied again on a multi-region database in {time.monotonic() - started:.1f}s")
        assert _nudge_rule(url) == [(_NUDGE_FK, "n")]
        _delete_signal(url, signal)
        assert _signal_of(url, nudge)[0] is None
        assert not S.ensure_schema(url).changed
    finally:
        _drop(MR_URL, name)
