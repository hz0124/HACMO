"""Plot labels for the attention profile used in a latency breakdown."""

import re
from collections.abc import Iterable, Mapping


def attention_profile(rows: Iterable[Mapping[str, object]]) -> str | None:
    """Read the common TP1 profile from provenance, independent of context_len."""
    profiles = set()
    for row in rows:
        source = str(row.get("attn_source", ""))
        if not source.startswith(("tp1_audited_astra_ramulator_trace_driven:", "tp1_measured_h200_flashmla:")):
            return None  # Legacy packs can lack an audited profile.
        match = re.search(r";context=(\d+[kK])(?:;|\||$)", source)
        if not match:
            return None
        profiles.add(match.group(1).upper())
    return profiles.pop() if len(profiles) == 1 else None
