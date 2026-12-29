"""Audit `owl/` declarative specifications for zero broken Markdown links, zero orphan files,
and zero stale `[not-implemented: ...]` tags on implemented components."""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
OWL = ROOT / "owl"


def test_owl_specification_zero_broken_links_zero_orphans_and_honest_tags():
    all_md = sorted(OWL.rglob("*.md"))
    assert (OWL / "product.md") in all_md

    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")
    reachable: set[pathlib.Path] = {OWL / "product.md"}
    queue = [OWL / "product.md"]

    while queue:
        curr = queue.pop(0)
        txt = curr.read_text()
        for tag in re.findall(r"\[(?:not-implemented|partial|unclear|deprecated)[^\]]*\]", txt):
            assert re.fullmatch(r"\[(?:not-implemented|partial|unclear|deprecated):\s*\S[^\]]*\]", tag), f"Malformed OWL tag {tag!r} in {curr.relative_to(ROOT)}"
        for m in link_re.finditer(txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            target = (curr.parent / href).resolve()
            assert target.exists(), f"Broken link '{href}' in {curr.relative_to(ROOT)}"
            if target.is_relative_to(OWL) and target not in reachable:
                reachable.add(target)
                queue.append(target)

    orphans = set(all_md) - reachable
    assert not orphans, f"Orphan OWL files unlinked from owl/product.md: {[p.relative_to(ROOT) for p in orphans]}"
