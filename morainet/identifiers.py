"""Validation for values that end up as SQL identifiers.

Table and schema names cannot be passed as query parameters, so they are
interpolated into the statement — which makes an unvalidated name an injection
vector with the same power as a raw query. The stores accept them from
configuration, which is exactly the kind of value that gets wired to a CLI flag
or an environment variable.

Validation is deliberately strict (ASCII letters, digits, underscore) because a
legitimate table name never needs more, and quoting rules differ per driver.
"""

from __future__ import annotations

import re

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def validate_sql_identifier(value: str, *, what: str = "identifier") -> str:
    """Return ``value`` if it is a safe SQL identifier, else raise ``ValueError``."""
    if not isinstance(value, str) or not _IDENTIFIER.match(value):
        raise ValueError(
            f"{what} {value!r} is not a valid SQL identifier "
            f"(expected a letter or underscore followed by letters, digits or '_', "
            f"at most 63 characters)"
        )
    return value


def validate_qualified_identifier(value: str, *, what: str = "identifier") -> str:
    """Like :func:`validate_sql_identifier` but allows one ``schema.table`` dot."""
    parts = value.split(".") if isinstance(value, str) else []
    if not 1 <= len(parts) <= 2:
        raise ValueError(f"{what} {value!r} must be 'name' or 'schema.name'")
    for part in parts:
        validate_sql_identifier(part, what=what)
    return value


def sql_with_identifier(template: str, **identifiers: str) -> str:
    """Interpolate validated identifiers into a SQL template.

    Table and schema names cannot be bound as parameters, so they have to be
    formatted in. Funnelling every such interpolation through one function keeps
    the rule in a single reviewable place: each name is re-validated here even
    though the store validated it at construction. Values must still be passed as
    parameters — this helper is for identifiers only.
    """
    for name, value in identifiers.items():
        validate_qualified_identifier(value, what=name)
    # Identifiers are validated immediately above; no caller data reaches this.
    return template.format(**identifiers)  # nosec B608
