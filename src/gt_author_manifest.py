"""Loader for the GT views listed in the passive GT renderer's root manifest.

The root manifest lists each question's views in trajectory order; only
baseline-selected, materialized views are used in the QA prompt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


AVAILABLE_VIEW_STATUSES = {
    "already_present",
    "already_present_warning",
    "copied_existing",
    "copied_existing_warning",
    "rendered_pose",
    "rendered_pose_warning",
}


class AuthorGTManifestError(RuntimeError):
    """The root manifest or a listed view is missing or invalid."""


def source_key(value: str | Path, dataset_root: Path) -> str:
    """Dataset-relative question path, the key of the root manifest.

    Accepts a path relative to ``dataset_root``, a path relative to the ESI-Bench root
    (``dataset/json_clean/...``, as in the release manifests), an absolute path under
    ``dataset_root``, or an absolute path that contains a ``dataset/json_clean`` component.
    """
    path = Path(value)
    if not path.is_absolute() and path.parts[:2] == ("dataset", "json_clean"):
        path = Path(*path.parts[2:])
    elif path.is_absolute():
        try:
            path = path.resolve().relative_to(dataset_root.resolve())
        except ValueError:
            parts = path.parts
            try:
                marker = next(
                    index
                    for index in range(len(parts) - 1)
                    if parts[index] == "dataset" and parts[index + 1] == "json_clean"
                )
            except StopIteration as exc:
                raise AuthorGTManifestError(
                    f"source_json is outside dataset_root and has no dataset/json_clean marker: {value}"
                ) from exc
            path = Path(*parts[marker + 2 :])
    return path.as_posix().lstrip("./")


def endpoint_uniform_indices(total: int, keep: int) -> list[int]:
    """Uniform trajectory-order sample that retains both endpoints."""
    if total < 0 or keep < 0:
        raise ValueError("total and keep must be non-negative")
    if keep >= total:
        return list(range(total))
    if keep == 0:
        return []
    if keep == 1:
        return [0]
    return [round(index * (total - 1) / (keep - 1)) for index in range(keep)]


def _load_root_records(manifest_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuthorGTManifestError(
                    f"invalid JSON in {manifest_path}:{line_number}: {exc}"
                ) from exc
            key = str(record.get("source_json") or "").lstrip("./")
            if not key:
                raise AuthorGTManifestError(
                    f"missing source_json in {manifest_path}:{line_number}"
                )
            if key in records:
                raise AuthorGTManifestError(f"duplicate source_json in root manifest: {key}")
            records[key] = record
    return records


def select_author_views(
    author_root: Path,
    source_json: str | Path,
    dataset_root: Path,
    *,
    reference_count: int = 0,
    max_prompt_images: int = 28,
) -> list[Path]:
    """Resolve one question's QA images from the root manifest.

    Reference images take priority: the remaining image budget is assigned to
    GT views.  When truncation is needed, views are sampled uniformly in
    manifest trajectory order and the first and final eligible views are
    retained.
    """
    author_root = Path(author_root).resolve()
    dataset_root = Path(dataset_root).resolve()
    manifest_path = author_root / "manifest.jsonl"
    if not manifest_path.is_file():
        raise AuthorGTManifestError(f"author root manifest not found: {manifest_path}")
    if reference_count < 0 or max_prompt_images < 1:
        raise AuthorGTManifestError("invalid reference/image budget")
    if reference_count > max_prompt_images:
        raise AuthorGTManifestError(
            f"reference images exceed prompt cap: {reference_count}>{max_prompt_images}"
        )

    records = _load_root_records(manifest_path)
    key = source_key(source_json, dataset_root)
    record = records.get(key)
    if record is None:
        raise AuthorGTManifestError(f"source_json absent from author manifest: {key}")

    eligible: list[Path] = []
    for trajectory_index, raw in enumerate(record.get("views") or []):
        if not isinstance(raw, dict):
            raise AuthorGTManifestError(
                f"non-object view at trajectory index {trajectory_index}: {key}"
            )
        view_id = str(raw.get("view_id") or "")
        if not view_id:
            raise AuthorGTManifestError(
                f"missing view_id at trajectory index {trajectory_index}: {key}"
            )
        if not raw.get("baseline_selected", True):
            continue
        status = str(raw.get("status") or "")
        if status not in AVAILABLE_VIEW_STATUSES:
            raise AuthorGTManifestError(
                f"author view is not materialized: source={key} view={view_id} status={status}"
            )
        output_path = str(raw.get("output_path") or "")
        if not output_path:
            raise AuthorGTManifestError(
                f"materialized author view has no output_path: {key} {view_id}"
            )
        image_path = (author_root / output_path).resolve()
        try:
            image_path.relative_to(author_root)
        except ValueError as exc:
            raise AuthorGTManifestError(
                f"view output escapes author root: {key} {output_path}"
            ) from exc
        if not image_path.is_file():
            raise AuthorGTManifestError(
                f"materialized author image is missing: {key} {image_path}"
            )
        eligible.append(image_path)

    view_budget = max_prompt_images - reference_count
    return [eligible[index] for index in endpoint_uniform_indices(len(eligible), view_budget)]
