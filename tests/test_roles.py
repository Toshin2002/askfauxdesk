"""Tests for role expansion (rules in Context-folder/README.md)."""

import pytest

from askfauxdesk.roles import ROLES, UnknownRoleError, can_see, expand_role


@pytest.mark.parametrize(
    ("role", "allowed"),
    [
        ("public", ["*"]),
        ("employee", ["*", "employee"]),
        ("hr", ["*", "employee", "hr"]),
        ("support_lead", ["*", "employee", "support_lead"]),
        (" Sales ", ["*", "employee", "sales"]),
    ],
)
def test_expand_role(role: str, allowed: list[str]) -> None:
    assert expand_role(role) == allowed


def test_all_nine_roles_expand() -> None:
    assert len(ROLES) == 9
    assert all("*" in expand_role(role) for role in ROLES)


@pytest.mark.parametrize("role", ["admin", "", "*", "employees"])
def test_unknown_roles_are_rejected(role: str) -> None:
    with pytest.raises(UnknownRoleError, match="unknown role"):
        expand_role(role)


@pytest.mark.parametrize(
    ("doc_roles", "role", "visible"),
    [
        (["*"], "public", True),
        (["employee"], "public", False),
        (["employee"], "hr", True),  # specialists are employees too
        (["hr"], "employee", False),
        (["hr"], "hr", True),
        (["engineering", "support_lead", "executive"], "support", False),
        (["support", "engineering"], "engineering", True),
    ],
)
def test_can_see_matches_the_readme_rules(doc_roles: list[str], role: str, visible: bool) -> None:
    assert can_see(doc_roles, expand_role(role)) is visible
