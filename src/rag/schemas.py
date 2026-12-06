"""Strict schema definitions for the Task 4.2A RAG Knowledge Base."""

from __future__ import annotations

import re
from dataclasses import dataclass

VALID_KB_DOMAINS: list[str] = [
    "Billing",
    "Technical",
    "Account",
    "Service",
    "General",
]

REQUIRED_KB_FIELDS: list[str] = [
    "document_id",
    "domain",
    "title",
    "summary",
    "content",
    "keywords",
    "source",
    "version",
]

KB_ID_PATTERN = re.compile(r"^KB-(BILL|TECH|ACCT|SERV|GEN)-\d{3}$")


@dataclass(frozen=True)
class KBDocument:
    """Immutable representation of a single internal support knowledge-base article."""

    document_id: str
    domain: str
    title: str
    summary: str
    content: str
    keywords: list[str]
    source: str
    version: str
    department: str = ""
    last_updated: str = ""
