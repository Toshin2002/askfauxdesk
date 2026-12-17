"""User roles and which document roles each one may see.

Rules (Context-folder/README.md and metadata.json "roles"):
- public: anonymous customer or prospect; only documents with allowed_roles ["*"]
- employee: public + documents that list "employee"
- every other role: employee access + documents that list that role

A chunk is visible when its allowed_roles overlaps the user's expanded set
(SQL: chunks.allowed_roles && <set>).
"""

from __future__ import annotations

PUBLIC = "*"  # the allowed_roles value of public documents
DEFAULT_ROLE = "public"  # least privilege when no role is given
SPECIALIST_ROLES = (
    "sales",
    "customer_success",
    "support",
    "engineering",
    "support_lead",
    "executive",
    "hr",
)
ROLES = ("public", "employee", *SPECIALIST_ROLES)


class UnknownRoleError(ValueError):
    """A role that is not one of ROLES."""


def expand_role(role: str) -> list[str]:
    """The allowed_roles values a user with `role` may see, sorted.

    public -> ["*"]; employee -> ["*", "employee"]; hr -> ["*", "employee", "hr"].
    """
    name = role.strip().lower()
    if name not in ROLES:
        raise UnknownRoleError(f"unknown role {role!r}; use one of: {', '.join(ROLES)}")
    allowed = {PUBLIC}
    if name != "public":
        allowed.add("employee")
    if name in SPECIALIST_ROLES:
        allowed.add(name)
    return sorted(allowed)


def can_see(allowed_roles: list[str], user_roles: list[str]) -> bool:
    """The same overlap test as the SQL filter, for data that is not in the database."""
    return bool(set(allowed_roles) & set(user_roles))
