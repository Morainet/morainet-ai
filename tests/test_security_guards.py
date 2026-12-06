"""Security guards: SQL identifiers and queue payloads.

Two places in the framework accept a value that ends up *executed* rather than
merely passed: table names interpolated into SQL, and callables deserialised from
a task payload. Both are legitimate features, so the defence is validation and a
restricted unpickler, not prohibition — these tests pin the boundary.
"""

from __future__ import annotations

import base64
import pickle

import pytest

from morainet.distributed.serialization import (
    UnsafePayloadError,
    decode_callable,
    encode_callable,
    strict_mode,
)
from morainet.identifiers import (
    sql_with_identifier,
    validate_qualified_identifier,
    validate_sql_identifier,
)


# ---------------------------------------------------------------------------
# SQL identifiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name",
    [
        "morainet_vectors",
        "_internal",
        "t1",
        "a" * 63,
    ],
)
def test_accepts_plain_identifiers(name: str) -> None:
    assert validate_sql_identifier(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "users; DROP TABLE users",
        "users --",
        "users'",
        'users"',
        "schema.users",
        "has space",
        "1_starts_with_digit",
        "",
        "a" * 64,
        "users\nWHERE 1=1",
    ],
)
def test_rejects_injection_attempts(name: str) -> None:
    with pytest.raises(ValueError):
        validate_sql_identifier(name)


def test_non_string_is_rejected() -> None:
    with pytest.raises(ValueError):
        validate_sql_identifier(None)  # type: ignore[arg-type]


def test_qualified_identifier_allows_one_dot() -> None:
    assert validate_qualified_identifier("public.morainet_checkpoints")
    with pytest.raises(ValueError):
        validate_qualified_identifier("a.b.c")
    with pytest.raises(ValueError):
        validate_qualified_identifier("public.users; DROP TABLE x")


def test_sql_template_revalidates_identifiers() -> None:
    assert sql_with_identifier("SELECT * FROM {table}", table="t") == "SELECT * FROM t"
    with pytest.raises(ValueError):
        sql_with_identifier("SELECT * FROM {table}", table="t; DROP TABLE users")


def test_sql_template_keeps_placeholders_for_values() -> None:
    sql = sql_with_identifier(
        "SELECT * FROM {table} WHERE id = %s", table="public.events"
    )
    assert sql == "SELECT * FROM public.events WHERE id = %s"


# ---------------------------------------------------------------------------
# Store constructors refuse to hold an unvalidated identifier
# ---------------------------------------------------------------------------

def test_pgvector_store_rejects_bad_table_name() -> None:
    pytest.importorskip("psycopg2", reason="pip install morainet-ai[pgvector]")
    pytest.importorskip("pgvector", reason="pip install morainet-ai[pgvector]")
    from morainet.exceptions import MemoryStoreError
    from morainet.memory.vector_stores_extended import PgVectorStore

    with pytest.raises(MemoryStoreError, match="table name"):
        PgVectorStore(connection_string="postgresql://localhost/none", table_name="v; DROP")


def test_postgres_checkpoint_rejects_bad_schema() -> None:
    from morainet.persistence.postgres_checkpoint import PostgresCheckpointStore

    with pytest.raises(ValueError, match="schema name"):
        PostgresCheckpointStore(schema="public; DROP TABLE checkpoints")


# ---------------------------------------------------------------------------
# Queue payloads
# ---------------------------------------------------------------------------

def test_callable_round_trip() -> None:
    func = lambda x: x + 1  # noqa: E731 - lambdas are exactly what needs shipping
    restored = decode_callable(encode_callable(func))
    assert restored(41) == 42


def test_dangerous_global_is_refused() -> None:
    """`pickle.dumps(eval)` is what an attacker-controlled queue would send."""
    payload = base64.b64encode(pickle.dumps(eval)).decode()
    with pytest.raises(UnsafePayloadError, match="builtins.eval"):
        decode_callable(payload)


def test_dangerous_module_is_refused() -> None:
    import subprocess

    payload = base64.b64encode(pickle.dumps(subprocess.Popen)).decode()
    with pytest.raises(UnsafePayloadError, match="subprocess"):
        decode_callable(payload)


def test_invalid_base64_is_refused() -> None:
    with pytest.raises(UnsafePayloadError, match="base64"):
        decode_callable("not-base64!!")


def test_strict_mode_refuses_code_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MORAINET_DISTRIBUTED_STRICT", "1")
    assert strict_mode()
    with pytest.raises(UnsafePayloadError, match="STRICT"):
        decode_callable(encode_callable(lambda: 1))


def test_strict_mode_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MORAINET_DISTRIBUTED_STRICT", raising=False)
    assert not strict_mode()
