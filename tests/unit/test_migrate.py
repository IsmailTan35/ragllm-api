"""Discovery and ordering of migration files and the placeholder; needs no database."""

import re

import pytest

from app import migrate
from app.migrate import MigrationError, discover, pending, render


def _write(directory, *names):
    for name in names:
        (directory / name).write_text(f"-- {name}\nSELECT 1;\n", encoding="utf-8")


def test_discover_sorts_by_number_not_by_creation(tmp_path):
    _write(tmp_path, "0010_search.sql", "0002_traces.sql", "0001_initial.sql", "0040_chat.sql")
    found = discover(tmp_path)
    assert [m.version for m in found] == [1, 2, 10, 40]
    assert [m.name for m in found] == ["initial", "traces", "search", "chat"]
    assert found[0].filename == "0001_initial.sql"


def test_discover_ignores_non_sql_files(tmp_path):
    _write(tmp_path, "0001_initial.sql")
    (tmp_path / "README.md").write_text("not", encoding="utf-8")
    (tmp_path / "__init__.py").write_text("", encoding="utf-8")
    assert [m.version for m in discover(tmp_path)] == [1]


BAD_NAMES = ["1_initial.sql", "0001-initial.sql", "0001_Initial.sql", "initial.sql", "00001_x.sql"]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_discover_rejects_bad_names(tmp_path, name):
    _write(tmp_path, name)
    with pytest.raises(MigrationError, match="Invalid migration file name"):
        discover(tmp_path)


def test_discover_rejects_duplicate_numbers(tmp_path):
    _write(tmp_path, "0010_reranker.sql", "0010_qdrant.sql")
    with pytest.raises(MigrationError, match="The same migration number"):
        discover(tmp_path)


def test_pending_returns_unapplied_in_order_including_gaps(tmp_path):
    _write(tmp_path, "0001_a.sql", "0002_b.sql", "0012_c.sql", "0020_d.sql", "0041_e.sql")
    found = discover(tmp_path)
    # With 0020 applied, a 0012 added later is applied too (parallel sessions use different ranges).
    assert [m.version for m in pending(found, {1, 20})] == [2, 12, 41]
    assert pending(found, {1, 2, 12, 20, 41}) == []
    assert [m.version for m in pending(found, set())] == [1, 2, 12, 20, 41]


def test_render_replaces_embed_dim_everywhere():
    sql = "CREATE TABLE a (e vector(__EMBED_DIM__)); CREATE TABLE b (e vector(__EMBED_DIM__));"
    assert render(sql, 768) == "CREATE TABLE a (e vector(768)); CREATE TABLE b (e vector(768));"


def test_migration_sql_and_checksum(tmp_path):
    path = tmp_path / "0001_initial.sql"
    path.write_bytes(b"CREATE TABLE c (e vector(__EMBED_DIM__));\r\n")
    [migration] = discover(tmp_path)
    assert "vector(1024)" in migration.sql(1024)
    crlf = migration.checksum()
    path.write_bytes(b"CREATE TABLE c (e vector(__EMBED_DIM__));\n")
    # A line-ending difference (checkout on Windows) does not change the checksum; a content change does.
    assert migration.checksum() == crlf
    path.write_bytes(b"CREATE TABLE c (e vector(__EMBED_DIM__), x int);\n")
    assert migration.checksum() != crlf


def test_real_migrations_are_valid():
    found = discover()
    assert found, "app/migrations cannot be empty"
    assert found[0].filename == "0001_initial.sql"
    assert [m.version for m in found] == sorted({m.version for m in found})
    for migration in found:
        sql = migration.sql(1024)
        assert "__EMBED_DIM__" not in sql
        # Each file runs inside a transaction; CONCURRENTLY cannot be used there.
        assert "CONCURRENTLY" not in sql.upper()


def test_initial_migration_is_safe_on_existing_database():
    """0001 must also pass on a database where the tables already exist: every CREATE uses `IF NOT EXISTS`."""
    sql = (migrate.MIGRATIONS_DIR / "0001_initial.sql").read_text(encoding="utf-8")
    creates = re.findall(r"^CREATE\s+.*$", sql, flags=re.MULTILINE)
    assert len(creates) >= 8
    assert all("IF NOT EXISTS" in line for line in creates)
    assert not re.search(r"\b(DROP\s|TRUNCATE\s|DELETE\s+FROM)", sql, flags=re.IGNORECASE)
    assert "vector(__EMBED_DIM__)" in sql
