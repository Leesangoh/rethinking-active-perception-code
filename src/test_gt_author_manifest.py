from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from gt_author_manifest import (
    AuthorGTManifestError,
    endpoint_uniform_indices,
    select_author_views,
    source_key,
)


def _package(tmp_path: Path, *, count: int = 5, bad_status: int | None = None) -> tuple[Path, Path, Path]:
    dataset = tmp_path / "repo" / "dataset" / "json_clean"
    source = dataset / "Big" / "Small" / "scene" / "room" / "q.json"
    source.parent.mkdir(parents=True)
    source.write_text("{}")
    root = tmp_path / "author"
    views = []
    for index in range(count):
        # Deliberately non-lexical names: manifest order, not basename order, is authoritative.
        name = ["10.png", "2.png", "1.png", "20.png", "3.png"][index]
        path = root / "sample" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"image-{index}".encode())
        views.append(
            {
                "view_id": name,
                "group": "trajectory",
                "role": "gt_trajectory",
                "phase": f"phase-{index}",
                "state_key": f"state:{index}",
                "render_mode": "action_snapshot",
                "fov_deg": 100.0,
                "baseline_selected": index != 1,
                "status": "planned" if bad_status == index else "rendered_pose",
                "output_path": f"sample/{name}",
            }
        )
    record = {
        "schema_version": 2,
        "source_json": "Big/Small/scene/room/q.json",
        "sample_directory": "sample",
        "status": "complete",
        "views": views,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.jsonl").write_text(json.dumps(record) + "\n")
    return root, dataset, source


class AuthorManifestTests(unittest.TestCase):
    def test_endpoint_uniform_indices_keeps_both_ends(self) -> None:
        self.assertEqual(endpoint_uniform_indices(120, 28)[0], 0)
        self.assertEqual(endpoint_uniform_indices(120, 28)[-1], 119)
        self.assertEqual(len(endpoint_uniform_indices(120, 28)), 28)
        self.assertEqual(endpoint_uniform_indices(3, 3), [0, 1, 2])
        self.assertEqual(endpoint_uniform_indices(3, 0), [])

    def test_manifest_order_baseline_filter_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, dataset, source = _package(Path(directory))
            selected = select_author_views(
                root, source, dataset, reference_count=1, max_prompt_images=4
            )
            # Eligible manifest order is 10, 1, 20, 3 after excluding non-baseline 2;
            # the cap of 3 views keeps both ends and drops 1.
            self.assertEqual([path.name for path in selected], ["10.png", "20.png", "3.png"])

    def test_foreign_absolute_source_path_normalizes_to_manifest_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, dataset, _source = _package(Path(directory))
            selected = select_author_views(
                root,
                "/data/ESI-Bench/dataset/json_clean/Big/Small/scene/room/q.json",
                dataset,
            )
            self.assertEqual([path.name for path in selected], ["10.png", "1.png", "20.png", "3.png"])

    def test_source_key_accepts_relative_and_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _root, dataset, source = _package(Path(directory))
            self.assertEqual(source_key(source, dataset), "Big/Small/scene/room/q.json")
            self.assertEqual(source_key("Big/Small/scene/room/q.json", dataset), "Big/Small/scene/room/q.json")

    def test_unmaterialized_baseline_view_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, dataset, source = _package(Path(directory), bad_status=2)
            with self.assertRaisesRegex(AuthorGTManifestError, "not materialized"):
                select_author_views(root, source, dataset)

    def test_nonbaseline_unmaterialized_view_is_not_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, dataset, source = _package(Path(directory), bad_status=1)
            selected = select_author_views(root, source, dataset)
            self.assertEqual(len(selected), 4)

    def test_reference_budget_cannot_exceed_total_cap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, dataset, source = _package(Path(directory))
            with self.assertRaisesRegex(AuthorGTManifestError, "reference images exceed"):
                select_author_views(root, source, dataset, reference_count=29, max_prompt_images=28)


if __name__ == "__main__":
    unittest.main()
