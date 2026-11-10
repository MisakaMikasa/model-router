"""Recovery must preserve completed updates and rerun infrastructure failures."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgetrl_training.recovery import baseline_recovery_plan, recovery_plan, validate_serving_response, validate_weights


def fixture(root, task_count=30):
    (root / "episode").mkdir()
    (root / "backend/logs").mkdir(parents=True)
    (root / "status.json").write_text(json.dumps({"phase": "failed", "training": True}))
    (root / "task_ids.json").write_text(json.dumps([f"task-{i}" for i in range(task_count)]))
    rows = [{"task_id": f"task-{i}", "success": i != 4,
             "edgetrl": {"ok": True, "delivery": "settled"}} for i in range(20)]
    rows.append({"task_id": "task-20", "success": False, "edgetrl": {"ok": False}})
    (root / "episode/results.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    for version in [0, 1]:
        path = root / f"backend/training/reinforce_pp/reinforce-pp-{version}"
        path.mkdir(parents=True)
        (path / "reinforce-pp_metrics.json").write_text(json.dumps({
            "method": "reinforce_pp", "policy_version": version,
            "collected_episodes": 10, "trained_episodes": 10, "rejected_episodes": []}))
    (root / "backend/logs/complexity_classifier.log").write_text(
        "Free memory on device is less than desired GPU memory utilization")
    checkpoint = root / "backend/training/reinforce_pp/merged-v2.failed"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (checkpoint / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    return checkpoint


def published_fixture(root):
    parent = root / "parent"
    parent.mkdir()
    checkpoint = fixture(parent, task_count=50)
    plan = recovery_plan(parent)
    run = root / "resumed"
    (run / "episode").mkdir(parents=True)
    (run / "backend/conf").mkdir(parents=True)
    (run / "backend/logs").mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({
        "training": True, "phase": "failed", "error": "driver exit 4; invalid trace"}))
    (run / "recovery.json").write_text(json.dumps(plan))
    (run / "task_ids.json").write_text(json.dumps(plan["remaining_task_ids"]))
    rows = [{"task_id": f"task-{i}", "success": True,
             "edgetrl": {"ok": True, "delivery": "settled", "session_id": f"session-{i}", "model_turns": 2}}
            for i in range(20, 33)]
    rows.append({"task_id": "task-33", "success": False, "edgetrl": {"ok": False}})
    (run / "episode/results.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    metrics = run / "backend/training/reinforce_pp/reinforce-pp-2"
    metrics.mkdir(parents=True)
    (metrics / "reinforce-pp_metrics.json").write_text(json.dumps({
        "method": "reinforce_pp", "policy_version": 2,
        "trained_episodes": 10, "collected_episodes": 10,
        "trained_samples": 20, "rejected_episodes": []}))
    archive = run / "backend/runtime/batch_archive"
    archive.mkdir(parents=True)
    samples = [{"episode_id": f"session-{i}", "task_id": f"task-{i}",
                "policy_version": 2, "valid": True, "turn_index": turn}
               for i in range(20, 30) for turn in range(2)]
    batch = archive / "router_reinforce_pp_batch_v2_test.jsonl"
    batch.write_text("\n".join(json.dumps(sample) for sample in samples))
    published = run / "backend/training/reinforce_pp/merged-v3"
    shutil.copytree(checkpoint, published)
    (run / "backend/conf/dynamic_config.json").write_text(json.dumps({"router": {"model_path": str(published)}}))
    (run / "backend/logs/proxy_server.log").write_text("update 1 published policy version 3 (batch kept at test)")
    return run, batch


class RecoveryTests(unittest.TestCase):
    def test_planned_key_rotation_resumes_only_audited_published_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = published_fixture(Path(directory))
            (run / 'status.json').write_text(json.dumps({
                'training': True, 'phase': 'paused', 'pause_reason': 'api_key_rotation'}))
            plan = recovery_plan(run)
            self.assertEqual(plan['policy_version'], 3)
            self.assertEqual(plan['remaining_task_ids'], [f'task-{i}' for i in range(30, 50)])
            (run / 'backend/logs/proxy_server.log').write_text('checkpoint not published')
            with self.assertRaisesRegex(ValueError, 'confirmed published'):
                recovery_plan(run)

    def test_fresh_reporting_stop_recovers_published_batches_and_recollects_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, _ = published_fixture(root)
            # Convert the resumed fixture into an initial run with one update.
            (run / "recovery.json").unlink()
            base = root / "parent/backend/training/reinforce_pp/merged-v2.failed"
            (run / "status.json").write_text(json.dumps({"training": True, "phase": "failed",
                "error": "driver exit 4; settlement timeout", "router_model": str(base)}))
            metrics = run / "backend/training/reinforce_pp/reinforce-pp-2/reinforce-pp_metrics.json"
            data = json.loads(metrics.read_text());data["policy_version"] = 0
            metrics.write_text(json.dumps(data))
            archive = run / "backend/runtime/batch_archive"
            old = next(archive.glob("*.jsonl"))
            samples = [json.loads(s) for s in old.read_text().splitlines()]
            for sample in samples: sample["policy_version"] = 0
            old.unlink()
            (archive / "router_reinforce_pp_batch_v0_test.jsonl").write_text(
                "\n".join(json.dumps(s) for s in samples))
            checkpoint = run / "backend/training/reinforce_pp/merged-v1"
            (run / "backend/training/reinforce_pp/merged-v3").rename(checkpoint)
            (run / "backend/conf/dynamic_config.json").write_text(json.dumps({"router":{"model_path":str(checkpoint)}}))
            (run / "backend/logs/proxy_server.log").write_text("published policy version 1 (batch kept at test)")
            plan = recovery_plan(run)
            self.assertEqual(plan["completed_task_ids"], [f"task-{i}" for i in range(20, 30)])
            self.assertEqual(plan["remaining_task_ids"], [f"task-{i}" for i in range(30, 50)])
            self.assertEqual(plan["recollect_untrained_task_ids"], ["task-30", "task-31", "task-32"])
            self.assertEqual(plan["policy_version"], 1)

    def test_published_recovery_recollects_partial_batch_and_skips_only_optimized_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = published_fixture(Path(directory))
            plan = recovery_plan(run)
            self.assertEqual(plan["policy_version"], 3)
            self.assertEqual(plan["completed_updates"], 3)
            self.assertEqual(plan["completed_task_ids"], [f"task-{i}" for i in range(30)])
            self.assertEqual(plan["remaining_task_ids"], [f"task-{i}" for i in range(30, 50)])
            self.assertEqual(plan["recollect_untrained_task_ids"], ["task-30", "task-31", "task-32"])
            self.assertEqual(plan["retry_invalid_task_ids"], ["task-33"])

    def test_published_recovery_rejects_missing_turns_and_unpublished_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            run, batch = published_fixture(Path(directory))
            original = batch.read_text()
            samples = [json.loads(line) for line in original.splitlines()]
            samples[1]["turn_index"] = 0
            batch.write_text("\n".join(json.dumps(sample) for sample in samples))
            with self.assertRaisesRegex(ValueError, "every attributed turn"):
                recovery_plan(run)
            batch.write_text(original)
            (run / "backend/logs/proxy_server.log").write_text("merge complete; serving failed")
            with self.assertRaisesRegex(ValueError, "confirmed published"):
                recovery_plan(run)

    def test_baseline_resume_preserves_grades_without_repeating_observer_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            (root / "status.json").write_text(json.dumps({"phase": "failed", "training": False}))
            plan = baseline_recovery_plan(root)
            self.assertEqual(len(plan["completed_task_ids"]), 21)
            self.assertEqual(plan["previous_passed"], 19)
            self.assertEqual(plan["previous_invalid_traces"], 1)
            self.assertEqual(plan["remaining_task_ids"], [f"task-{i}" for i in range(21, 30)])
            results = root / "episode/results.jsonl"
            results.write_text(results.read_text() + '\n' + json.dumps({"task_id": "task-0", "success": True}))
            with self.assertRaisesRegex(ValueError, "unique"):
                baseline_recovery_plan(root)

    def test_completed_updates_are_not_retrained_and_invalid_task_is_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = fixture(root)
            plan = recovery_plan(root)
            self.assertEqual(plan["checkpoint"], str(checkpoint))
            self.assertEqual(plan["policy_version"], 2)
            self.assertEqual(plan["completed_updates"], 2)
            self.assertEqual(len(plan["completed_task_ids"]), 20)
            self.assertEqual(plan["previous_passed"], 19)
            self.assertEqual(plan["remaining_task_ids"], [f"task-{i}" for i in range(20, 30)])
            self.assertTrue(checkpoint.is_dir())

    def test_driver_exit_four_can_still_recover_a_failed_serving_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = fixture(root)
            (root / "status.json").write_text(json.dumps({"phase":"failed", "training":True,
                "error":"driver exit 4; GPU memory collision"}))
            self.assertEqual(recovery_plan(root)["checkpoint"], str(checkpoint))

    def test_missing_training_update_or_truncated_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = fixture(root)
            shard = checkpoint / "model.safetensors"
            original = shard.read_bytes()
            shard.write_bytes(original[:-1])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validate_weights(checkpoint)
            shard.write_bytes(original)
            (root / "backend/training/reinforce_pp/reinforce-pp-1/reinforce-pp_metrics.json").unlink()
            with self.assertRaisesRegex(ValueError, "exactly cover"):
                recovery_plan(root)

    def test_publication_requires_valid_served_action_probabilities(self):
        validate_serving_response({"action_code": "A", "behavior_probabilities": [0.2] * 5})
        for probabilities in [[0.2] * 4, [0.2] * 4 + [float("nan")], [0.1] * 5]:
            with self.assertRaises(ValueError):
                validate_serving_response({"action_code": "A", "behavior_probabilities": probabilities})


if __name__ == "__main__":
    unittest.main()
