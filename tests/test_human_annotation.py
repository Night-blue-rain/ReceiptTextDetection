import importlib
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch
import json


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import config as C
import pipeline as P
from web_feedback import (
    collect_annotated_tasks,
    merge_annotation_tasks,
    select_candidate_samples,
)


class HumanAnnotationTests(unittest.TestCase):
    def test_web_project_sample_limit_is_ten(self):
        web_app = importlib.import_module("web.app")

        self.assertEqual(web_app.PROJECT_SAMPLE_LIMIT, 10)

    def test_web_sample_endpoint_scores_candidates_and_reuses_version_cache(self):
        web_app = importlib.import_module("web.app")
        tiling = importlib.import_module("tiling")
        image_names = {
            "high-confidence": "high.png",
            "low-confidence": "low.png",
            "queued": "queued.png",
        }
        confidence_by_name = {
            "high.png": 0.9,
            "low.png": 0.2,
            "queued.png": 0.5,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            versions_dir = os.path.join(temp_dir, "versions")
            results_dir = os.path.join(temp_dir, "results")
            queue_dir = os.path.join(temp_dir, "queue")
            parent_dir = os.path.join(versions_dir, "DS-parent")
            os.makedirs(parent_dir)
            os.makedirs(results_dir)
            os.makedirs(queue_dir)
            with open(
                os.path.join(parent_dir, C.MANIFEST_NAME),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump({"items": [{"id": "already-used"}]}, stream)
            with open(
                os.path.join(queue_dir, "pending.json"),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump({
                    "sample_id": "queued",
                    "status": "pending",
                }, stream)

            samples = {
                sample_id: {
                    "image": f"images/{image_name}",
                    "source": "test-source",
                }
                for sample_id, image_name in image_names.items()
            }
            samples["already-used"] = {
                "image": "images/used.png",
                "source": "test-source",
            }
            samples["locked"] = {
                "image": "images/locked.png",
                "source": "test-source",
            }
            splits = {
                "candidate_pool": [
                    "already-used", "high-confidence", "low-confidence",
                    "queued", "locked",
                ],
                "locked_test": ["locked"],
            }

            def predict_tiled(_model, image_path, conf):
                self.assertEqual(conf, 0.01)
                return [{"score": confidence_by_name[os.path.basename(image_path)]}]

            with ExitStack() as stack:
                stack.enter_context(patch.object(web_app.P, "load_splits", return_value=splits))
                stack.enter_context(patch.object(web_app.P, "sample_map", return_value=samples))
                stack.enter_context(patch.object(
                    web_app, "deploy_state",
                    return_value={"active": {
                        "model_version": "M-current",
                        "dataset_version": "DS-parent",
                    }},
                ))
                stack.enter_context(patch.object(web_app.C, "VERSIONS", versions_dir))
                stack.enter_context(patch.object(web_app.C, "RESULTS", results_dir))
                stack.enter_context(patch.object(web_app, "QUEUE", queue_dir))
                stack.enter_context(patch.object(
                    web_app, "TRAINING_STATE_PATH",
                    os.path.join(temp_dir, "missing-training-state.json"),
                ))
                stack.enter_context(patch.object(web_app, "PROJECT_SAMPLE_LIMIT", 3))
                stack.enter_context(patch.object(web_app, "get_model", return_value=object()))
                score_mock = stack.enter_context(patch.object(
                    tiling, "predict_tiled", side_effect=predict_tiled
                ))
                client = web_app.app.test_client()

                response = client.get("/api/samples")
                self.assertEqual(response.status_code, 200)
                payload = response.get_json()
                self.assertEqual(
                    [item["id"] for item in payload],
                    ["queued", "low-confidence", "high-confidence"],
                )
                self.assertEqual(
                    [item["selection_reason"] for item in payload],
                    ["pending_feedback", "low_confidence", "low_confidence"],
                )
                self.assertEqual(score_mock.call_count, 3)

                response = client.get("/api/samples")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(score_mock.call_count, 3)

    def test_web_candidate_selector_prioritizes_feedback_then_uncertainty(self):
        selected, queued = select_candidate_samples(
            ["already-used", "high-confidence", "low-confidence", "queued"],
            ["queued", "already-used"],
            {"already-used"},
            {
                "high-confidence": {"uncertainty": 0.1},
                "low-confidence": {"uncertainty": 0.9},
                "queued": {"uncertainty": 0.2},
            },
            2,
        )

        self.assertEqual(selected, ["queued", "low-confidence"])
        self.assertEqual(queued, {"queued"})

    def test_web_candidate_selector_uses_stable_tiebreak_and_budget(self):
        selected, queued = select_candidate_samples(
            ["sample-b", "sample-a", "sample-c"],
            [],
            set(),
            {
                "sample-a": {"uncertainty": 0.5},
                "sample-b": {"uncertainty": 0.5},
                "sample-c": {"uncertainty": 0.1},
            },
            2,
        )

        self.assertEqual(selected, ["sample-a", "sample-b"])
        self.assertEqual(queued, set())

    def test_web_training_selector_uses_latest_standard_annotation_only(self):
        samples = {"sample-1": {}, "locked-sample": {}}
        records = [
            {
                "task_id": "older",
                "sample_id": "sample-1",
                "status": "annotated",
                "annotated_at": "2026-01-01 10:00:00",
            },
            {
                "task_id": "newer",
                "sample_id": "sample-1",
                "status": "annotated",
                "annotated_at": "2026-01-02 10:00:00",
            },
            {
                "task_id": "upload",
                "sample_id": "upload-1",
                "upload_id": "upload-1",
                "status": "annotated",
            },
            {
                "task_id": "locked",
                "sample_id": "locked-sample",
                "status": "annotated",
            },
            {
                "task_id": "unknown",
                "sample_id": "unknown-sample",
                "status": "annotated",
            },
        ]

        with tempfile.TemporaryDirectory() as queue_dir:
            for index, record in enumerate(records):
                with open(
                    os.path.join(queue_dir, f"{index}.json"),
                    "w",
                    encoding="utf-8",
                ) as stream:
                    json.dump(record, stream)

            result = collect_annotated_tasks(
                queue_dir, samples, {"locked-sample"}
            )

        self.assertEqual(
            result["latest_by_sample"]["sample-1"]["task_id"], "newer"
        )
        self.assertEqual(result["excluded_uploads"], 1)
        self.assertEqual(result["excluded_locked"], 1)
        self.assertEqual(result["excluded_unknown"], 1)

    def test_web_training_parent_requires_complete_unique_annotations(self):
        runner = importlib.import_module("13_web_feedback_round")
        with tempfile.TemporaryDirectory() as versions_dir:
            version_dir = os.path.join(versions_dir, "DS-test")
            os.makedirs(version_dir)
            with open(
                os.path.join(version_dir, C.MANIFEST_NAME),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump({"items": [{"id": "sample-1"}]}, stream)
            with open(
                os.path.join(version_dir, "annotations.json"),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump([
                    {"data": {"sample_id": "sample-1"}},
                ], stream)
            with patch.object(runner.C, "VERSIONS", versions_dir):
                ids, annotations = runner._load_parent_annotations("DS-test")

            self.assertEqual(ids, ["sample-1"])
            self.assertIn("sample-1", annotations)

            with open(
                os.path.join(version_dir, "annotations.json"),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump([], stream)
            with patch.object(runner.C, "VERSIONS", versions_dir):
                with self.assertRaisesRegex(RuntimeError, "缺少"):
                    runner._load_parent_annotations("DS-test")

    def test_web_training_merge_replaces_labels_and_keeps_parent_samples(self):
        parent = {
            "sample-1": {"data": {"sample_id": "sample-1"}, "label": "old-1"},
            "sample-2": {"data": {"sample_id": "sample-2"}, "label": "old-2"},
        }
        corrections = {
            "sample-2": {"data": {"sample_id": "sample-2"}, "label": "new-2"},
            "sample-3": {"data": {"sample_id": "sample-3"}, "label": "new-3"},
        }

        ids, merged = merge_annotation_tasks(
            ["sample-1", "sample-2"], parent, corrections
        )

        self.assertEqual(ids, ["sample-1", "sample-2", "sample-3"])
        self.assertEqual([task["label"] for task in merged], [
            "old-1", "new-2", "new-3",
        ])

    def test_web_correction_export_round_trips_through_training_parser(self):
        sample = {
            "id": "web-reflow-test",
            "features": {"width": 100, "height": 80},
            "image": "data/raw_public/imgs/training/web-reflow-test.jpg",
            "boxes": [{
                "x1": 10, "y1": 15, "x2": 70, "y2": 35,
                "text": "corrected text",
            }],
        }

        exported = P.gt_to_ls_annotation(
            sample, corrections={"source": "web_reflow"}
        )
        restored = P.ls_annotation_to_boxes(exported, sample)

        self.assertEqual(exported["data"]["sample_id"], "web-reflow-test")
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0]["text"], "corrected text")
        self.assertEqual(
            [restored[0][key] for key in ("x1", "y1", "x2", "y2")],
            [10, 15, 70, 35],
        )

    def test_prediction_text_region_suffix_is_restored(self):
        sample = {"features": {"width": 100, "height": 80}}
        task = {
            "annotations": [{
                "result": [
                    {
                        "id": "region_0",
                        "type": "rectanglelabels",
                        "value": {
                            "x": 10, "y": 20, "width": 30, "height": 10,
                        },
                    },
                    {
                        "id": "region_0_txt",
                        "type": "textarea",
                        "value": {"text": ["TOTAL 12.50"]},
                    },
                ],
            }],
        }

        boxes = P.ls_annotation_to_boxes(task, sample)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["text"], "TOTAL 12.50")
        self.assertEqual(boxes[0]["x2"], 40)

    def test_r1_is_split_evenly_for_manual_and_prelabel(self):
        human = importlib.import_module("12_human_rounds")
        splits = P.load_splits()
        modes = human._balanced_r1_modes(splits["cold_start"], P.sample_map())

        self.assertEqual(set(modes), set(splits["cold_start"]))
        self.assertEqual(list(modes.values()).count("manual"), 12)
        self.assertEqual(list(modes.values()).count("prelabel"), 12)

    def test_human_r1_uses_first_ten_existing_cold_start_tasks(self):
        human = importlib.import_module("12_human_rounds")
        cold_start = P.load_splits()["cold_start"]

        ids, modes = human._r1_batch(P.sample_map())

        self.assertEqual(ids, cold_start[:10])
        self.assertEqual(set(modes), set(ids))
        self.assertEqual(list(modes.values()).count("manual"), 4)
        self.assertEqual(list(modes.values()).count("prelabel"), 6)

    def test_human_round_selectors_share_ten_image_budget(self):
        human = importlib.import_module("12_human_rounds")
        candidates = P.load_splits()["candidate_pool"][:10]
        state = {
            "common_ids": P.load_splits()["cold_start"][:10],
            "main_rounds": {"1": {"new_ids": P.load_splits()["cold_start"][:10]}},
            "random_rounds": {},
        }

        with patch.object(
            human.SELECT, "feedback_select", return_value=(candidates, {})
        ) as feedback_select:
            ids, _, _ = human._next_ids("main", 2, state)
            self.assertEqual(len(ids), 10)
            self.assertEqual(
                feedback_select.call_args.kwargs["budget"],
                C.HUMAN_ROUND_BUDGET,
            )

        with patch.object(
            human.SELECT, "random_select", return_value=candidates
        ) as random_select:
            ids, _, _ = human._next_ids("random", 2, state)
            self.assertEqual(len(ids), 10)
            self.assertEqual(
                random_select.call_args.kwargs["budget"],
                C.HUMAN_ROUND_BUDGET,
            )

    def test_export_prediction_references_use_saved_prediction_snapshot(self):
        human = importlib.import_module("12_human_rounds")
        prediction = {"result": [{"id": "region_0"}], "model_version": "M-test"}
        task = {
            "data": {
                "task_key": "main:R1:sample",
                "annotation_mode": "prelabel",
            },
            "predictions": [1],
        }

        human._restore_prediction_snapshot(
            task, {"main:R1:sample": prediction}
        )

        self.assertEqual(task["predictions"], [prediction])

    def test_dataset_build_rejects_missing_human_exports(self):
        builder = importlib.import_module("05_build_version")
        sample_id = P.load_splits()["cold_start"][0]

        with self.assertRaisesRegex(ValueError, "缺少"):
            builder.build_version(
                "DS-human-test-missing",
                [sample_id],
                "unit-test",
                annotations=[],
            )

        self.assertFalse(
            os.path.exists(os.path.join(C.VERSIONS, "DS-human-test-missing"))
        )

    def test_dataset_build_accepts_human_box_count_different_from_source(self):
        builder = importlib.import_module("05_build_version")
        sample_id = "unit-test-sample"
        source_boxes = [{"x1": 0, "y1": 0, "x2": 1, "y2": 1, "text": "old"}]
        corrected_boxes = [
            {"x1": 0, "y1": 0, "x2": 1, "y2": 1, "text": "line one"},
            {"x1": 2, "y1": 0, "x2": 3, "y2": 1, "text": "line two"},
        ]
        sample = {
            "id": sample_id,
            "image": "test.png",
            "sha256": "test",
            "source": "unit-test",
            "difficulty": [],
            "boxes": source_boxes,
        }
        annotation = {"data": {"sample_id": sample_id}}
        manifest = {
            "n_images": 1,
            "n_boxes": 2,
            "source_composition": {},
            "difficulty_distribution": {},
            "sha256_manifest": "",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(builder.C, "VERSIONS", os.path.join(temp_dir, "versions")),
                patch.object(builder.P, "sample_map", return_value={sample_id: sample}),
                patch.object(builder.P, "load_splits", return_value={"locked_test": []}),
                patch.object(
                    builder.P, "ls_annotation_to_boxes", return_value=corrected_boxes
                ),
                patch.object(
                    builder.P, "export_yolo",
                    return_value=(os.path.join(temp_dir, "yolo"), []),
                ),
                patch.object(
                    builder.P, "export_paddleocr",
                    return_value=os.path.join(temp_dir, "paddleocr"),
                ),
                patch.object(builder.P, "build_manifest", return_value=manifest) as build_manifest,
                patch.object(builder, "append_ledger"),
            ):
                builder.build_version(
                    "DS-human-test-box-count",
                    [sample_id],
                    "unit-test",
                    annotations=[annotation],
                )

        built_samples = build_manifest.call_args.args[2]
        self.assertEqual(len(built_samples[sample_id]["boxes"]), 2)


if __name__ == "__main__":
    unittest.main()
