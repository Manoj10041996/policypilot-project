"""Explicit lineage and regulation links, built from canonical text by code (Task 18).

No LLM extracts these edges: they come from metadata rows (``Replaces``/``Supersedes``) and
regulation citations found in the already-parsed canonical text, checked against the version
catalog and the supplied regulation index. They are history evidence only and never establish
document or rule eligibility (CLAUDE.md section 4; ``app.lifecycle``).
"""
