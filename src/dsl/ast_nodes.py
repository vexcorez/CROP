"""AST node definitions and exceptions for the CROP prefix-tree DSL."""

from __future__ import annotations

from dataclasses import dataclass


class DSLParseError(ValueError):
    """Raised when a DSL token sequence or AST violates grammar or arity rules."""


@dataclass(frozen=True)
class ExprNode:
    """Immutable node in a mathematical expression AST."""

    token: str
    children: tuple[ExprNode, ...] = ()


@dataclass(frozen=True)
class ConjectureSpec:
    """Canonical specification of a graph-theoretic conjecture or relation."""

    graph_class: str
    relation: str
    lhs: ExprNode
    rhs: ExprNode
