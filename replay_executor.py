"""
replay_executor.py

Rebuild earlier paper versions from accepted final paper using replay fields
in review_analysis_3.json.

Key behavior:
- Automatically detects the highest version (vN) from analysis JSON.
- Does NOT assume final is v2.
- Replays in chain mode: vN -> v(N-1) -> ... -> v0 (or lowest observed).
- Applies only replayable PaperChange records with concrete operations.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_VERSION_RE = re.compile(r"^v(\d+)$")


@dataclass
class ReplayChange:
    point_id: str
    change_id: str
    from_version: str
    to_version: str
    replay_operation: str
    replay_block_ids: list[str]
    replay_position: str
    replay_base_version: str
    replay_text: str | None
    replayable_from_final: bool
    replay_rationale: str


def parse_version_num(version: str) -> int | None:
    m = _VERSION_RE.match(version.strip())
    if not m:
        return None
    return int(m.group(1))


def version_name(num: int) -> str:
    return f"v{num}"


def flatten_pages(pages: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for page_idx, page in enumerate(pages):
        for block in page:
            b = copy.deepcopy(block)
            b["_page_idx"] = page_idx
            flat.append(b)
    return flat


def rebuild_pages(flat: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    pages: dict[int, list[dict[str, Any]]] = {}
    for block in flat:
        page_idx = int(block.get("_page_idx", 0))
        out = {k: v for k, v in block.items() if k != "_page_idx"}
        pages.setdefault(page_idx, []).append(out)
    return [pages[k] for k in sorted(pages.keys())]


def collect_versions(analysis: dict[str, Any]) -> list[int]:
    nums: set[int] = set()
    for rp in analysis.get("review_points", []):
        v = rp.get("version")
        if isinstance(v, str):
            n = parse_version_num(v)
            if n is not None:
                nums.add(n)
        for vt in rp.get("version_transitions", []):
            fv = vt.get("from_version")
            tv = vt.get("to_version")
            if isinstance(fv, str):
                n = parse_version_num(fv)
                if n is not None:
                    nums.add(n)
            if isinstance(tv, str):
                n = parse_version_num(tv)
                if n is not None:
                    nums.add(n)
    return sorted(nums)


def collect_replay_changes(analysis: dict[str, Any]) -> dict[tuple[str, str], list[ReplayChange]]:
    out: dict[tuple[str, str], list[ReplayChange]] = {}
    seen: set[tuple[Any, ...]] = set()

    for rp in analysis.get("review_points", []):
        point_id = str(rp.get("point_id", ""))
        for vt in rp.get("version_transitions", []):
            from_v = str(vt.get("from_version", ""))
            to_v = str(vt.get("to_version", ""))
            key_pair = (from_v, to_v)
            for ch in vt.get("paper_changes", []):
                rc = ReplayChange(
                    point_id=point_id,
                    change_id=str(ch.get("change_id", "")),
                    from_version=str(ch.get("from_version", from_v)),
                    to_version=str(ch.get("to_version", to_v)),
                    replay_operation=str(ch.get("replay_operation", "non_replayable")),
                    replay_block_ids=[str(x) for x in ch.get("replay_block_ids", []) if isinstance(x, str)],
                    replay_position=str(ch.get("replay_position", "not_applicable")),
                    replay_base_version=str(ch.get("replay_base_version", "unknown")),
                    replay_text=ch.get("replay_text"),
                    replayable_from_final=bool(ch.get("replayable_from_final", False)),
                    replay_rationale=str(ch.get("replay_rationale", "")),
                )

                dedupe_key = (
                    key_pair,
                    rc.point_id,
                    rc.change_id,
                    rc.replay_operation,
                    tuple(rc.replay_block_ids),
                    rc.replay_position,
                    rc.replay_base_version,
                    rc.replay_text,
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                out.setdefault(key_pair, []).append(rc)
    return out


def find_block_indices(flat: list[dict[str, Any]], block_id: str) -> list[int]:
    return [i for i, b in enumerate(flat) if b.get("id") == block_id]


def snapshot_block_payload(block: dict[str, Any]) -> dict[str, Any]:
    """JSON-friendly snapshot of a block (id, type, content)."""
    return {
        "id": block.get("id"),
        "type": block.get("type"),
        "content": copy.deepcopy(block.get("content")),
    }


def ordered_block_ids_from_pages(pages: list[list[dict[str, Any]]]) -> list[str]:
    """Document-order block ids for tracing a version snapshot."""
    out: list[str] = []
    for page in pages:
        for b in page:
            bid = b.get("id")
            if bid:
                out.append(str(bid))
    return out


def _op_rank(op: str) -> int:
    """Rollback order within one pair: touch existing blocks before deleting them."""
    if op == "replace":
        return 0
    if op == "add":
        return 1
    if op == "remove":
        return 2
    return 99


def sort_changes_for_pair(changes: list[ReplayChange]) -> list[ReplayChange]:
    """Stable sort: operation kind first, then point_id / change_id."""
    return sorted(
        changes,
        key=lambda c: (_op_rank(c.replay_operation), c.point_id, c.change_id),
    )


def collect_block_conflict_hints(changes: list[ReplayChange]) -> list[str]:
    """
    Detect same block_id targeted by multiple executable ops in one pair.
    Does not resolve; only explains likely ordering issues.
    """
    by_block: dict[str, list[tuple[str, str, str]]] = {}
    for ch in changes:
        if ch.replay_operation == "non_replayable" or not ch.replayable_from_final:
            continue
        for bid in ch.replay_block_ids:
            by_block.setdefault(bid, []).append(
                (ch.point_id, ch.change_id, ch.replay_operation)
            )
    hints: list[str] = []
    for bid, entries in sorted(by_block.items()):
        if len(entries) < 2:
            continue
        ops = {e[2] for e in entries}
        if len(ops) <= 1:
            continue
        detail = "; ".join(f"{p}/{cid}:{op}" for p, cid, op in entries)
        hints.append(f"block {bid}: {detail}")
    return hints


def apply_one_change(
    flat: list[dict[str, Any]],
    change: ReplayChange,
    current_state_version: str,
    final_version: str,
    paper_id: str,
    insert_counter: list[int],
    rollback_step: str,
    history_pair: str,
) -> tuple[bool, str, dict[str, Any]]:
    """Apply one replay change; returns (ok, message, detail_record with effects)."""
    effects: list[dict[str, Any]] = []
    op = change.replay_operation

    detail: dict[str, Any] = {
        "point_id": change.point_id,
        "change_id": change.change_id,
        "history_pair": history_pair,
        "rollback_step": rollback_step,
        "document_state_before_step": current_state_version,
        "replay_operation": op,
        "replay_block_ids": list(change.replay_block_ids),
        "replay_position": change.replay_position,
        "replay_base_version": change.replay_base_version,
        "replay_text": change.replay_text,
        "replay_rationale": change.replay_rationale,
        "success": False,
        "message": "",
        "effects": effects,
    }

    if not change.replayable_from_final or op == "non_replayable":
        msg = "skip: non-replayable"
        detail["message"] = msg
        return False, msg, detail

    base = change.replay_base_version
    base_note = ""
    if base == "final" and current_state_version != final_version:
        base_note = " (note: base=final on non-final state)"
    if base not in {"final", "to_version"}:
        msg = "skip: invalid replay_base_version for executable op"
        detail["message"] = msg
        return False, msg, detail

    ids = change.replay_block_ids
    if op in {"replace", "remove"} and not ids:
        msg = "skip: missing replay_block_ids"
        detail["message"] = msg
        return False, msg, detail
    if op == "add" and (not ids or change.replay_position not in {"before", "after"}):
        msg = "skip: add requires anchor ids and before/after"
        detail["message"] = msg
        return False, msg, detail

    if op == "replace":
        if change.replay_position != "replace_exact":
            msg = "skip: replace requires replace_exact"
            detail["message"] = msg
            return False, msg, detail
        if change.replay_text is None:
            msg = "skip: replace requires replay_text"
            detail["message"] = msg
            return False, msg, detail
        changed = 0
        for bid in ids:
            idxs = find_block_indices(flat, bid)
            if not idxs:
                continue
            for i in idxs:
                before_snap = snapshot_block_payload(flat[i])
                flat[i]["content"] = change.replay_text
                changed += 1
                effects.append(
                    {
                        "kind": "replace_content",
                        "block_id": bid,
                        "block_type_before": before_snap["type"],
                        "content_before": before_snap["content"],
                        "content_after": change.replay_text,
                    }
                )
        ok = changed > 0
        msg = f"replace: {changed} blocks{base_note}"
        detail["success"] = ok
        detail["message"] = msg
        return ok, msg, detail

    if op == "remove":
        if change.replay_position != "remove_exact":
            msg = "skip: remove requires remove_exact"
            detail["message"] = msg
            return False, msg, detail
        remove_set = set(ids)
        removed_payloads: list[dict[str, Any]] = []
        for b in flat:
            bid = b.get("id")
            if bid in remove_set:
                removed_payloads.append(snapshot_block_payload(b))
        before = len(flat)
        flat[:] = [b for b in flat if b.get("id") not in remove_set]
        removed = before - len(flat)
        for snap in removed_payloads:
            effects.append(
                {
                    "kind": "remove_block",
                    "block_id": snap["id"],
                    "block_type": snap["type"],
                    "removed_content": snap["content"],
                }
            )
        ok = removed > 0
        msg = f"remove: {removed} blocks{base_note}"
        detail["success"] = ok
        detail["message"] = msg
        return ok, msg, detail

    if op == "add":
        if change.replay_text is None:
            msg = "skip: add requires replay_text"
            detail["message"] = msg
            return False, msg, detail
        anchors = ids
        inserts: list[tuple[int, dict[str, Any]]] = []
        for bid in anchors:
            idxs = find_block_indices(flat, bid)
            if not idxs:
                continue
            anchor_i = idxs[0]
            anchor = flat[anchor_i]
            insert_counter[0] += 1
            new_block = {
                "id": f"{paper_id}_replay_{insert_counter[0]:05d}",
                "type": "paragraph",
                "content": change.replay_text,
                "_page_idx": int(anchor.get("_page_idx", 0)),
            }
            pos = anchor_i if change.replay_position == "before" else anchor_i + 1
            inserts.append((pos, new_block, bid))
        if not inserts:
            msg = "skip: no anchor ids found"
            detail["message"] = msg
            return False, msg, detail
        inserts.sort(key=lambda x: x[0], reverse=True)
        for pos, block, anchor_bid in inserts:
            flat.insert(pos, block)
            effects.append(
                {
                    "kind": "insert_block",
                    "anchor_block_id": anchor_bid,
                    "position_relative_to_anchor": change.replay_position,
                    "new_block_id": block["id"],
                    "new_block_type": block["type"],
                    "inserted_content": change.replay_text,
                }
            )
        msg = f"add: {len(inserts)} blocks{base_note}"
        detail["success"] = True
        detail["message"] = msg
        return True, msg, detail

    msg = f"skip: unknown operation {op}"
    detail["message"] = msg
    return False, msg, detail


def execute_chain_replay(
    paper_id: str,
    analysis: dict[str, Any],
    final_pages: list[list[dict[str, Any]]],
) -> tuple[
    dict[str, list[list[dict[str, Any]]]],
    list[str],
    str,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[str]],
]:
    versions = collect_versions(analysis)
    if not versions:
        raise ValueError("No version labels (vN) found in analysis.")
    final_num = max(versions)
    final_v = version_name(final_num)

    changes_by_pair = collect_replay_changes(analysis)
    flat = flatten_pages(final_pages)
    snapshots: dict[str, list[list[dict[str, Any]]]] = {final_v: rebuild_pages(flat)}
    logs: list[str] = []
    pair_reports: list[dict[str, Any]] = []
    all_operations: list[dict[str, Any]] = []
    insert_counter = [0]
    op_sequence = [0]

    sorted_nums = sorted(versions, reverse=True)
    for i in range(len(sorted_nums) - 1):
        to_num = sorted_nums[i]
        from_num = sorted_nums[i + 1]
        to_v = version_name(to_num)
        from_v = version_name(from_num)
        pair = (from_v, to_v)
        history_pair = f"{from_v} -> {to_v}"
        rollback_step = f"{to_v} -> {from_v}"
        changes = changes_by_pair.get(pair, [])
        n_raw = len(changes)
        logs.append(f"[{to_v} -> {from_v}] pair changes: {n_raw}")

        conflict_hints = collect_block_conflict_hints(changes)
        if conflict_hints:
            logs.append("  multi-op block hints (same id, different operations):")
            for h in conflict_hints[:50]:
                logs.append(f"    ! {h}")
            if len(conflict_hints) > 50:
                logs.append(f"    ... and {len(conflict_hints) - 50} more")

        changes = sort_changes_for_pair(changes)

        applied = 0
        skip_reason_counter: Counter[str] = Counter()
        step_operations: list[dict[str, Any]] = []
        for ch in changes:
            op_sequence[0] += 1
            seq = op_sequence[0]
            ok, msg, detail = apply_one_change(
                flat=flat,
                change=ch,
                current_state_version=to_v,
                final_version=final_v,
                paper_id=paper_id,
                insert_counter=insert_counter,
                rollback_step=rollback_step,
                history_pair=history_pair,
            )
            detail["sequence"] = seq
            all_operations.append(detail)
            step_operations.append(detail)
            if ok:
                applied += 1
            else:
                skip_reason_counter[msg] += 1
            logs.append(f"  - {ch.point_id}/{ch.change_id}: {msg}")

        logs.append(f"  applied changes: {applied}/{len(changes)}")
        if skip_reason_counter:
            logs.append("  skip reasons summary:")
            for reason, cnt in skip_reason_counter.most_common():
                logs.append(f"    * {reason}: {cnt}")
        snapshots[from_v] = rebuild_pages(flat)
        pair_reports.append(
            {
                "rollback_step": rollback_step,
                "history_pair": history_pair,
                "change_count": n_raw,
                "sort_order": "replace_then_add_then_remove_then_point_id",
                "multi_op_block_hints": conflict_hints,
                "applied": applied,
                "executable_attempted": len(changes),
                "operations": step_operations,
            }
        )

    version_block_order = {
        v: ordered_block_ids_from_pages(snapshots[v]) for v in snapshots
    }

    return snapshots, logs, final_v, pair_reports, all_operations, version_block_order


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay manuscript versions from final paper using review_analysis_3 replay fields."
    )
    parser.add_argument(
        "--paper",
        required=True,
        help="Paper ID directory under data/, e.g. s41467-025-56200-6",
    )
    parser.add_argument(
        "--analysis",
        default="review_analysis_3.json",
        help="Analysis filename inside paper directory (default: review_analysis_3.json).",
    )
    parser.add_argument(
        "--paper-json",
        default="content_list_v3.json",
        help="Final paper content-list filename (default: content_list_v3.json).",
    )
    parser.add_argument(
        "--outdir",
        default="replay_versions",
        help="Output directory inside paper directory (default: replay_versions).",
    )
    args = parser.parse_args()

    root = Path(__file__).parent / "data" / args.paper
    analysis_path = root / args.analysis
    paper_path = root / args.paper_json
    outdir = root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    if not analysis_path.exists():
        raise FileNotFoundError(f"Analysis file not found: {analysis_path}")
    if not paper_path.exists():
        raise FileNotFoundError(f"Final paper file not found: {paper_path}")

    with open(analysis_path, encoding="utf-8") as f:
        analysis = json.load(f)
    with open(paper_path, encoding="utf-8") as f:
        final_pages = json.load(f)

    if not isinstance(final_pages, list):
        raise ValueError("Final paper JSON must be a list of pages.")

    snapshots, logs, final_v, pair_reports, all_operations, version_block_order = (
        execute_chain_replay(
            paper_id=args.paper,
            analysis=analysis,
            final_pages=final_pages,
        )
    )

    # Write snapshots
    for v, pages in snapshots.items():
        out_path = outdir / f"{v}.content_list_v3.replayed.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)

    report = {
        "paper_id": args.paper,
        "detected_final_version": final_v,
        "generated_versions": sorted(snapshots.keys(), key=lambda x: parse_version_num(x) or -1, reverse=True),
        "version_block_order": version_block_order,
        "operations": all_operations,
        "pair_reports": pair_reports,
        "logs": logs,
    }
    report_path = outdir / "replay_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Detected final version: {final_v}")
    print(f"Generated versions: {', '.join(report['generated_versions'])}")
    print(f"Output directory: {outdir}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

