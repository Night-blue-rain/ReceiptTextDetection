# -*- coding: utf-8 -*-
"""Shared selectors for annotations submitted through the online web UI."""
import json
import os


def collect_annotated_tasks(queue_dir, samples, locked_ids):
    """Return the newest eligible annotation per sample and exclusion counts."""
    latest = {}
    excluded_uploads = set()
    excluded_locked = set()
    excluded_unknown = set()

    for name in os.listdir(queue_dir):
        if not name.endswith(".json"):
            continue
        path = os.path.join(queue_dir, name)
        with open(path, encoding="utf-8") as stream:
            item = json.load(stream)
        if item.get("status") != "annotated":
            continue

        sample_id = item.get("sample_id")
        if not sample_id:
            continue
        if item.get("upload_id"):
            excluded_uploads.add(sample_id)
            continue
        if sample_id in locked_ids:
            excluded_locked.add(sample_id)
            continue
        if sample_id not in samples:
            excluded_unknown.add(sample_id)
            continue
        current = latest.get(sample_id)
        if current is None or (
            item.get("annotated_at", ""), item.get("task_id", "")
        ) > (
            current.get("annotated_at", ""), current.get("task_id", "")
        ):
            latest[sample_id] = item

    return {
        "latest_by_sample": latest,
        "excluded_uploads": len(excluded_uploads),
        "excluded_locked": len(excluded_locked),
        "excluded_unknown": len(excluded_unknown),
    }


def merge_annotation_tasks(parent_ids, parent_by_id, correction_by_id):
    """Keep the parent snapshot intact while replacing corrected sample labels."""
    ids = list(parent_ids)
    merged = dict(parent_by_id)
    for sample_id, task in correction_by_id.items():
        if sample_id not in merged:
            ids.append(sample_id)
        merged[sample_id] = task
    return ids, [merged[sample_id] for sample_id in ids]


def select_candidate_samples(candidate_ids, queued_ids, used_ids, uncertainty, budget):
    """Prioritize queued feedback, then choose the least-confident unused samples."""
    used = set(used_ids)
    pool = list(dict.fromkeys(
        sample_id for sample_id in candidate_ids if sample_id not in used
    ))
    pool_set = set(pool)
    queued = list(dict.fromkeys(
        sample_id for sample_id in queued_ids
        if sample_id in pool_set
    ))
    chosen = queued[:budget]
    chosen_set = set(chosen)
    scored = []
    for sample_id in pool:
        if sample_id in chosen_set:
            continue
        score = uncertainty.get(sample_id, {}).get("uncertainty", 1.0)
        scored.append((float(score), sample_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen.extend(
        sample_id for _, sample_id in scored[:max(0, budget - len(chosen))]
    )
    return chosen, set(queued[:budget])
