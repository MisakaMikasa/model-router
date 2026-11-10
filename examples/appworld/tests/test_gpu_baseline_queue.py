"""Safety and completion contracts for the deferred baseline launcher."""
import importlib.util
import json
import os
import socket
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/run_appworld_baseline_when_free.py"
spec = importlib.util.spec_from_file_location("baseline_queue", SCRIPT)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def gpu(index=0, **overrides):
    value = {"index": index, "uuid": f"GPU-{index}", "used_mib": 1960, "free_mib": 39000,
             "total_mib": 40960, "utilization": 0, "compute_pids": []}
    value.update(overrides)
    return value


class BaselineQueueTests(unittest.TestCase):
    def test_managed_task_failure_is_saved_once_and_resume_skips_its_rollout(self):
        import run_appworld
        from copy import deepcopy
        from itertools import product
        for reason, grade, legacy in product(
                ["incomplete_model_trace", "max_steps", "unverified_lifecycle"], [True, False], [True, False]):
            with self.subTest(reason=reason, official_success=grade, legacy=legacy), tempfile.TemporaryDirectory() as directory:
                args = ["--run-dir", directory, "--task-ids", "task-a,task-b", "--edgetrl",
                        "--edgetrl-trace-root", directory, "--recover-task-errors", "--resume-results",
                        "--rollouts-per-task", "4"]
                good = {"success": grade, "official_success": grade, "stop_reason": "completed", "steps": 1, "wall_s": 1,
                        "tool_calls": {}, "driver_lifecycle": {"protocol": 1, "verified": True},
                        "edgetrl": {"ok": True, "delivery": "recorded_only"}}
                bad = deepcopy(good)
                if reason == "incomplete_model_trace": bad["edgetrl"]["ok"] = False
                if reason == "max_steps": bad["stop_reason"] = "max_steps"
                if reason == "unverified_lifecycle":
                    bad["driver_lifecycle"]["verified"] = False
                    bad["edgetrl"]["delivery"] = "deferred"
                def episode(episode_args, bridge, task, nonce):
                    return {"task_id": task, **deepcopy(bad if episode_args.edgetrl_rollout_index == 0 and task == "task-a" else good)}
                with patch.dict("os.environ", {"JW_RUN_NONCE": "stable-group-nonce",
                                              "AW_OFFICIAL_TASK_GRADES": "0" if legacy else "1"}), \
                     patch.dict("sys.modules", {"appworld": SimpleNamespace(load_task_ids=lambda _: [])}), \
                     patch.object(run_appworld, "AppWorldBridge", return_value=SimpleNamespace(start=lambda: None, url="unused", stale_calls=0)), \
                     patch.object(run_appworld, "wait_for_gateway", return_value=True), \
                     patch.object(run_appworld, "preflight_gateway"), patch.object(run_appworld.time, "sleep"), \
                     patch.object(run_appworld, "run_task", side_effect=episode) as execute:
                    self.assertEqual(run_appworld.main(args), 7)
                    with self.assertRaises(SystemExit), patch("sys.stderr"):
                        run_appworld.main(args)
                    saved = Path(directory) / "results.jsonl"
                    record = json.loads(saved.read_text())
                    record["recovery_completed"] = True  # coordinator receipt after verified cleanup
                    saved.write_text(json.dumps(record) + "\n")
                    self.assertEqual(run_appworld.main(args), 0)
                rows = [json.loads(line) for line in (Path(directory) / "results.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 8)
                self.assertEqual(execute.call_count, 8)
                self.assertEqual(len({call.args[0].edgetrl_collection for call in execute.call_args_list}), 1)
                self.assertEqual(rows[0]["success"], grade and not legacy)
                self.assertEqual(rows[0]["official_success"], grade)
                self.assertEqual(rows[0]["failure_reason"], reason)

    def test_summary_uses_official_grades_without_hiding_trace_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            rows = [{"task_id": "a", "success": False, "official_success": True,
                     "edgetrl": {"ok": False}, "recovery_completed": True},
                    {"task_id": "b", "success": True, "official_success": False, "edgetrl": {"ok": True}},
                    {"task_id": "c", "success": False, "edgetrl": {"ok": True}}]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            summary = queue.results_summary(path, ["a", "b", "c"])
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(summary["invalid_traces"], 1)
            self.assertEqual(summary["recovered_task_failures"], 1)
            self.assertTrue(summary["complete"])

    def test_recovery_never_settles_or_continues_without_verified_cleanup_and_drain(self):
        import io
        from contextlib import ExitStack
        for blocked in ["cleanup", "drain", None]:
            with self.subTest(blocked=blocked), ExitStack() as stack:
                stop = stack.enter_context(patch.object(queue, "stop_task_processes",
                    side_effect=RuntimeError("cleanup failed") if blocked == "cleanup" else None))
                stack.enter_context(patch.object(queue, "urlopen", return_value=io.StringIO(
                    json.dumps({} if blocked == "drain" else {"requests_in_flight": 0}))))
                settle = stack.enter_context(patch.object(queue, "settle_task_failure"))
                if blocked:
                    with self.assertRaises(RuntimeError):
                        queue.recover_task_failure({}, {}, 123, (), backend_url="http://unused", training=True)
                    settle.assert_not_called()
                else:
                    queue.recover_task_failure({}, {}, 123, (), backend_url="http://unused", training=True)
                    stop.assert_called_once()
                    settle.assert_called_once()

    def test_failed_training_task_requires_an_explicit_discard_receipt(self):
        for discarded in [False, True]:
            record = {"edgetrl": {"delivery": "settled", "discarded": discarded}}
            if discarded:
                queue.settle_task_failure(record, backend_url="unused", training=True)
                self.assertTrue(record["recovery_completed"])
            else:
                with self.assertRaises(RuntimeError):
                    queue.settle_task_failure(record, backend_url="unused", training=True)
                self.assertNotIn("recovery_completed", record)

    def test_unverified_lifecycle_stops_even_with_valid_trace_or_permissive_evaluation(self):
        import run_appworld
        for mode in ["raw", "strict", "permissive"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                args = ["--run-dir", directory, "--task-ids", "task-a,task-b"]
                if mode != "raw":
                    args.extend(["--edgetrl", "--edgetrl-trace-root", directory])
                if mode == "permissive":
                    args.append("--allow-invalid-eval-traces")
                record = {"task_id": "task-a", "success": False, "stop_reason": "driver_error",
                          "steps": 1, "wall_s": 1, "tool_calls": {}, "edgetrl": {"ok": True},
                          "driver_lifecycle": {"protocol": 1, "verified": False}}
                bridge = SimpleNamespace(start=lambda: None, url="unused", stale_calls=0)
                with patch.dict("sys.modules", {"appworld": SimpleNamespace(load_task_ids=lambda _: [])}), \
                     patch.object(run_appworld, "AppWorldBridge", return_value=bridge), \
                     patch.object(run_appworld, "wait_for_gateway", return_value=True), \
                     patch.object(run_appworld, "preflight_gateway"), \
                     patch.object(run_appworld.time, "sleep"), \
                     patch.object(run_appworld, "run_task", return_value=record) as run_task:
                    self.assertEqual(run_appworld.main(args), 6)
                run_task.assert_called_once()
                self.assertEqual(len((Path(directory) / "results.jsonl").read_text().splitlines()), 1)

    def test_gateway_preflight_failure_opens_no_appworld_task(self):
        import run_appworld
        with tempfile.TemporaryDirectory() as directory:
            bridge = SimpleNamespace(start=lambda: None, url="unused", stale_calls=0)
            with patch.dict("sys.modules", {"appworld": SimpleNamespace(load_task_ids=lambda _: [])}), \
                 patch.object(run_appworld, "AppWorldBridge", return_value=bridge), \
                 patch.object(run_appworld, "wait_for_gateway", return_value=True), \
                 patch.object(run_appworld, "preflight_gateway", side_effect=run_appworld.LifecycleError("old gateway")), \
                 patch.object(run_appworld.time, "sleep"), \
                 patch.object(run_appworld, "run_task") as run_task:
                self.assertEqual(run_appworld.main(["--run-dir", directory, "--task-ids", "task-a"]), 6)
            run_task.assert_not_called()
            self.assertFalse((Path(directory) / "results.jsonl").exists())

    def test_observer_failure_continues_only_in_explicit_evaluation_mode(self):
        import run_appworld
        for allow in [False, True]:
            with self.subTest(allow=allow), tempfile.TemporaryDirectory() as directory:
                args = ["--run-dir", directory, "--task-ids", "task-a,task-b", "--edgetrl",
                        "--edgetrl-trace-root", directory]
                if allow:
                    args.append("--allow-invalid-eval-traces")
                records = [{"task_id": task, "success": index == 1, "stop_reason": "completed",
                            "steps": 1, "wall_s": 1, "tool_calls": {},
                            "driver_lifecycle": {"protocol": run_appworld.PROTOCOL, "verified": True},
                            "edgetrl": {"ok": index == 1, "errors": ["missing response"] if index == 0 else []}}
                           for index, task in enumerate(["task-a", "task-b"])]
                bridge = SimpleNamespace(start=lambda: None, url="http://unused", stale_calls=0)
                with patch.dict("sys.modules", {"appworld": SimpleNamespace(load_task_ids=lambda _: [])}), \
                     patch.object(run_appworld, "AppWorldBridge", return_value=bridge), \
                     patch.object(run_appworld, "wait_for_gateway", return_value=True), \
                     patch.object(run_appworld, "preflight_gateway"), \
                     patch.object(run_appworld.time, "sleep"), \
                     patch.object(run_appworld, "run_task", side_effect=records):
                    code = run_appworld.main(args)
                saved = [json.loads(line) for line in (Path(directory) / "results.jsonl").read_text().splitlines()]
                self.assertEqual(code, 0 if allow else 4)
                self.assertEqual(len(saved), 2 if allow else 1)
                self.assertFalse(saved[0]["success"])
                self.assertFalse(saved[0]["edgetrl"]["ok"])
        with self.assertRaises(SystemExit) as error, patch("sys.stderr"):
            run_appworld.main(["--run-dir", "/unused", "--edgetrl-report", "--allow-invalid-eval-traces"])
        self.assertEqual(error.exception.code, 2)
        for mode in ["reinforce_pp", "grpo"]:
            with self.subTest(mode=mode), self.assertRaises(SystemExit) as error, patch("sys.stderr"), \
                 patch("sys.argv", [str(SCRIPT), "--run-dir", "/unused", "--mode", mode,
                                    "--allow-invalid-eval-traces"]):
                queue.main()
            self.assertEqual(error.exception.code, 2)

    def test_local_evaluation_pins_model_and_gpu_and_rejects_cloud_routing(self):
        model = Path('/data/models/Qwen3.5-9B')
        source = {"router": {"enabled": True, "training_enabled": False,
                             "complexity_classifier": False, "fixed_capability_level": "SIMPLE",
                             "local_capability_level": "SIMPLE", "privacy_enforcement": False,
                             "experiment_fail_on_fallback": True},
                  "inference": {"training_enabled": False, "model_path": str(model)}, "runtime": {}}
        result = queue.local_model_config(source, Path('/old'), Path('/new'), 7, model=model)
        self.assertEqual(result['runtime']['cuda_visible_devices_inference'], '7')
        self.assertEqual(result['inference']['model_path'], str(model))
        for field, value in [('local_capability_level', 'NONE'), ('complexity_classifier', True),
                             ('training_enabled', True), ('privacy_enforcement', True)]:
            with self.subTest(field=field):
                altered = {**source, 'router': {**source['router'], field: value}}
                with self.assertRaises(ValueError):
                    queue.local_model_config(altered, Path('/old'), Path('/new'), 7, model=model)

    def test_shared_baseline_rechecks_memory_and_coexists_with_one_exclusive_job(self):
        available = gpu(2, used_mib=1332, utilization=100, compute_pids=[11])
        busy = gpu(2, used_mib=14000, free_mib=26000, utilization=100, compute_pids=[11, 22])
        self.assertFalse(queue.eligible(busy))
        self.assertTrue(queue.eligible(busy, shared_memory_fraction=0.30))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(queue, "gpu_snapshot", return_value=[available]):
                exclusive, _ = queue.reserve_gpu(root, available)
            try:
                with patch.object(queue, "gpu_snapshot", return_value=[busy]):
                    shared, _ = queue.reserve_gpu(root, busy, shared_memory_fraction=0.30)
                    try:
                        self.assertIsNone(queue.reserve_gpu(root, busy, shared_memory_fraction=0.30))
                    finally:
                        shared.close()
                with patch.object(queue, "gpu_snapshot", return_value=[{**busy, "free_mib": 14000}]):
                    self.assertIsNone(queue.reserve_gpu(root, busy, shared_memory_fraction=0.30))
            finally:
                exclusive.close()

    def test_gpu2_memory_exception_has_strict_threshold_and_keeps_other_gpus_strict(self):
        self.assertTrue(queue.eligible(gpu(2, used_mib=2047, utilization=100, compute_pids=[11, 22])))
        self.assertFalse(queue.eligible(gpu(2, used_mib=2048, utilization=0, compute_pids=[])))
        self.assertFalse(queue.eligible(gpu(2, used_mib=39050, free_mib=1392)))
        self.assertFalse(queue.eligible(gpu(0, used_mib=1332, utilization=100, compute_pids=[11, 22])))

    def test_gpu_reservation_excludes_another_job_and_rechecks_memory(self):
        available = gpu(2, used_mib=1332, utilization=100, compute_pids=[11, 22])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(queue, "gpu_snapshot", return_value=[available]):
                first, selected = queue.reserve_gpu(root, available)
                try:
                    self.assertEqual(selected["index"], 2)
                    self.assertIsNone(queue.reserve_gpu(root, available))
                finally:
                    first.close()
                second, _ = queue.reserve_gpu(root, available)
                second.close()
            with patch.object(queue, "gpu_snapshot", return_value=[{**available, "used_mib": 2048}]):
                self.assertIsNone(queue.reserve_gpu(root, available))

    def test_full_watcher_reaches_backend_start_after_gpu2_becomes_eligible(self):
        """Drive the real main loop; intercept service launch before any GPU/API work."""
        for mode in ["baseline", "evaluation", "fixed", "reinforce_pp", "grpo"]:
            with self.subTest(mode=mode):
                self._assert_watcher_reaches_backend_start(mode)

    def test_fixed_challenge_evaluation_uses_all_417_tasks_without_a_gpu(self):
        self._assert_watcher_reaches_backend_start("fixed", dataset="test_challenge")

    def test_fixed_reasoning_glm_evaluation_uses_all_tasks_without_gpu(self):
        self._assert_watcher_reaches_backend_start("fixed", fixed_tier="REASONING")

    def test_named_cost030_watcher_uses_separate_ports_and_effective_reward_setting(self):
        self._assert_watcher_reaches_backend_start("reinforce_pp", cost_ref=0.30,
                                                 port_offset=200, job_name="reinforce-pp-cost030-job")

    def test_shared_baseline_watcher_starts_on_busy_gpu_with_its_own_ports(self):
        self._assert_watcher_reaches_backend_start("baseline", port_offset=500,
                                                 job_name="shared-baseline-job", share_gpu=True)

    def test_shared_terminal_training_preserves_reward_and_gamma(self):
        self._assert_watcher_reaches_backend_start("reinforce_pp", cost_ref=0.15,
            port_offset=6000, job_name="shared-terminal-job", share_gpu=True,
            reward_mode="terminal", gamma=1.0)

    def test_shared_training_reserves_optimizer_headroom(self):
        candidate = gpu(2, free_mib=16000)
        self.assertTrue(queue.eligible(candidate, shared_memory_fraction=.20))
        self.assertFalse(queue.eligible(candidate, shared_memory_fraction=.20,
                                        shared_headroom_mib=8192))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(queue, "gpu_snapshot", return_value=[candidate]):
            self.assertIsNone(queue.reserve_gpu(Path(directory), candidate,
                shared_memory_fraction=.20, shared_headroom_mib=8192))

    def _assert_watcher_reaches_backend_start(self, mode, cost_ref=0.20, port_offset=None, job_name=None,
                                             share_gpu=False, dataset=None, reward_mode="hindsight", gamma=0.0,
                                             fixed_tier="MEDIUM"):
        available = gpu(2, used_mib=14000 if share_gpu else 1332,
                        free_mib=26000 if share_gpu else 39000, utilization=100, compute_pids=[11, 22])
        busy = {**available, "used_mib": 39050, "free_mib": 1392}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".e2e/aw-edgetrl").mkdir(parents=True)
            old = root / "old"
            (old / "conf").mkdir(parents=True)
            source = {"router": {"model_path": queue.BASE_MODEL, "training_enabled": False,
                                 "port": 37713, "nccl_port": 37735, "gpu_memory_utilization": 0.30},
                      "inference": {"training_enabled": False, "port": 37710, "nccl_port": 37733},
                      "judge": {"port": 37712, "nccl_port": 37734}, "proxy": {"port": 37711},
                      "runtime": {"nccl_port_inference": 37733, "nccl_port_judge": 37734}}
            filename = "config.yaml"
            count = 417 if dataset == "test_challenge" else 168
            checkpoint = root / "trained-policy-v9"
            if mode == "evaluation":
                source["router"]["model_path"] = str(checkpoint)
            if mode == "fixed":
                fixed_model = "z-ai/glm-5.3" if fixed_tier == "REASONING" else "openai/gpt-6-luna"
                source["router"].update(enabled=True, complexity_classifier=False,
                    local_capability_level="NONE", fixed_capability_level=fixed_tier,
                    cloud_models={fixed_tier: fixed_model})
            if mode in {"reinforce_pp", "grpo"}:
                filename = f"config.{mode}.yaml"
                count = 90
                source["router"]["training_enabled"] = True
                source["router"]["training"] = {"method": mode, "task_level_online": True,
                                                 "task_level_reward_mode": reward_mode,
                                                 "reinforce_pp": {"gamma": gamma}}
            (old / "conf" / filename).write_text(json.dumps(source))
            run = root / "run"
            commands = []
            def intercept(command, **kwargs):
                commands.append(command)
                if command[-1] == "start":
                    if mode == "fixed":
                        self.assertEqual(kwargs["env"]["CLOUD_API_KEY"], "new-test-key")
                    raise RuntimeError("TEST_BACKEND_START_REACHED")
                return SimpleNamespace(returncode=0)
            environment = {"EDGETRL_INSTANCE": str(old), "EDGETRL_REPO": str(root / "backend-code"),
                           "AW_VENV": str(root / "aw-venv"), "APPWORLD_ROOT": str(root),
                           "CLOUD_API_KEY": "test-only-no-network"}
            arguments = ["watcher", "--run-dir", str(run), "--mode", mode, "--cost-ref", str(cost_ref)]
            if dataset:
                arguments += ["--dataset", dataset]
            if mode == "evaluation":
                arguments += ["--eval-checkpoint", str(checkpoint), "--policy-label", "REINFORCE++ cost-ref-0.25 v9"]
            if mode == "fixed":
                key_file = root / "new-key.txt"
                key_file.write_text("new-test-key")
                arguments += ["--fixed-tier", fixed_tier, "--api-key-file", str(key_file)]
            if port_offset is not None:
                arguments += ["--port-offset", str(port_offset)]
            if job_name:
                arguments += ["--job-name", job_name]
            if share_gpu:
                arguments += ["--share-gpu", "--gpu", "2"]
            with (patch.object(queue, "REPO", root),
                  patch.object(queue, "JOB_TMP_ROOT", root / "tmp"),
                  patch.object(queue, "WRAPPER", root / "wrapper.sh"),
                  patch.object(queue, "validate_weights"),
                  patch.dict(os.environ, environment, clear=True),
                  patch.object(queue.sys, "argv", arguments),
                  patch.object(queue, "gpu_snapshot", side_effect=[[busy], [available], [available],
                                                               [available], [available]]) as snapshots,
                  patch.object(queue, "occupied_ports", return_value=[]),
                  patch.object(queue.time, "monotonic", side_effect=[0, 30, 60, 90]),
                  patch.object(queue.time, "sleep"),
                  patch.object(queue.subprocess, "check_output", return_value=json.dumps(
                      [f"task-{index}" for index in range(count)])),
                  patch.object(queue.subprocess, "run", side_effect=intercept)):
                self.assertEqual(queue.main(), 1)  # Controlled stop at backend launch.
            state = json.loads((run / "status.json").read_text())
            self.assertEqual(state["selected_gpu"]["index"], None if mode == "fixed" else 2)
            self.assertEqual(snapshots.call_count, 0 if mode == "fixed" else 5)
            self.assertIn("TEST_BACKEND_START_REACHED", state["error"])
            self.assertEqual(sum(command[-1] == "start" for command in commands), 1)
            self.assertEqual(state["expected_tasks"], count)
            if dataset:
                self.assertEqual(state["dataset"], dataset)
            effective = queue.YAML().load((run / "backend/conf/config.yaml").read_text())
            offset = port_offset if port_offset is not None else (800 if mode == "fixed" else 700 if mode == "evaluation" else 600 if mode == "grpo" else 100 if mode == "reinforce_pp" else 0)
            self.assertEqual(effective["proxy"]["port"], 37711 + offset)
            if share_gpu:
                self.assertTrue(state["gpu_requirement"]["shared_gpu"])
                self.assertEqual(state["gpu_requirement"]["headroom_mib"],
                                 8192 if mode in {"reinforce_pp", "grpo"} else 2048)
            if mode == "evaluation":
                self.assertEqual(effective["router"]["model_path"], str(checkpoint))
                self.assertFalse(effective["router"]["training_enabled"])
                self.assertFalse(state["training"])
                self.assertEqual(state["router_model"], str(checkpoint))
                self.assertEqual(state["policy_label"], "REINFORCE++ cost-ref-0.25 v9")
            if mode == "fixed":
                self.assertEqual(state["fixed_model"], fixed_model)
                self.assertFalse(state["gpu_requirement"]["required"])
                self.assertFalse(effective["router"]["complexity_classifier"])
                self.assertEqual(effective["runtime"]["cuda_visible_devices_router"], "")
                self.assertNotIn("new-test-key", (run / "job.env").read_text())
            if mode in {"reinforce_pp", "grpo"}:
                self.assertEqual(effective["router"]["training"]["task_level_reward_mode"], reward_mode)
                self.assertEqual(effective["router"]["training"]["reinforce_pp"]["gamma"], gamma)
                self.assertEqual(effective["router"]["training"]["task_level_cost_ref"], cost_ref)
                self.assertEqual(state["training_settings"]["task_level_cost_ref"], cost_ref)
                self.assertEqual(effective["router"]["training"]["method"], mode)
                self.assertEqual(state["expected_episodes"], 360 if mode == "grpo" else 90)
                self.assertEqual(state["training_settings"]["expected_updates"], 18 if mode == "grpo" else 9)

    def test_training_profile_is_fresh_and_preserves_requested_cost_settings(self):
        source = {"router": {"model_path": queue.BASE_MODEL, "training_enabled": True,
                             "training": {"method": "reinforce_pp", "task_level_online": True,
                                          "task_level_reward_mode": "hindsight",
                                          "task_level_cost_weight": 0.1, "task_level_cost_ref": 0.11,
                                          "output_model_path": "/old/training/reinforce_pp"}},
                  "inference": {"training_enabled": False}, "runtime": {}}
        copied = queue.training_config(source, "/old", "/new", 2)
        training = copied["router"]["training"]
        self.assertEqual(training["task_level_cost_weight"], 0.5)
        self.assertEqual(training["task_level_cost_ref"], 0.20)
        self.assertEqual(training["min_rounds_to_train"], 10)
        self.assertEqual(training["output_model_path"], "/new/training/reinforce_pp")
        self.assertEqual(copied["runtime"]["cuda_visible_devices_training"], "2")
        self.assertEqual(source["router"]["training"]["task_level_cost_ref"], 0.11)
        alternative = queue.training_config(source, "/old", "/alternative", 1, cost_ref=0.30)
        self.assertEqual(alternative["router"]["training"]["task_level_cost_ref"], 0.30)
        self.assertEqual(training["task_level_cost_ref"], 0.20)
        source["router"]["training"]["method"] = "grpo"
        grouped = queue.training_config(source, "/old", "/grpo", 7, method="grpo", cost_ref=0.30)
        self.assertEqual(grouped["router"]["training"]["min_rounds_to_train"], 5)
        self.assertEqual(grouped["router"]["training"]["task_level_cost_ref"], 0.30)
        with self.assertRaises(ValueError):
            queue.training_config(source, "/old", "/wrong", 7)

    def test_grpo_completion_requires_each_of_four_distinct_rollouts_per_task(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            rows = [{"task_id": task, "rollout_index": index, "success": True, "edgetrl": {"ok": True}}
                    for task in ["a", "b"] for index in range(4)]
            def save(values):
                path.write_text("".join(json.dumps(row) + "\n" for row in values))
                return queue.results_summary(path, ["a", "b"], 4)
            complete = save(rows)
            self.assertTrue(complete["complete"])
            self.assertEqual(complete["expected"], 8)
            self.assertFalse(save(rows[:-1])["complete"])
            self.assertFalse(save(rows[:-1] + [rows[0]])["complete"])
    def test_recovered_ports_shift_once_into_the_new_namespace(self):
        source = {section: {"port": port + 100, "nccl_port": port + 123}
                  for section, port in [("inference", 37710), ("judge", 37712),
                                        ("router", 37713), ("proxy", 37711)]}
        source["runtime"] = {"nccl_port_inference": 37833, "nccl_port_judge": 37834}
        queue.shift_ports(source, 200)
        self.assertEqual(source["proxy"]["port"], 37911)
        self.assertEqual(source["router"]["port"], 37913)
        self.assertEqual(source["runtime"]["nccl_port_judge"], 37934)
        previous = json.dumps(source, sort_keys=True)
        queue.shift_ports(source, 200)
        self.assertEqual(json.dumps(source, sort_keys=True), previous)

    def test_parallel_jobs_use_distinct_agent_state_and_ports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(queue, "REPO", root), patch.object(queue, "JOB_TMP_ROOT", root / "tmp"):
                baseline_run = root / ("baseline-test_normal-" + "x" * 64)
                training_run = root / ("reinforce-pp-train-" + "x" * 64)
                baseline = queue.isolated_environment({}, baseline_run, baseline_run / "backend", 0)
                training = queue.isolated_environment({}, training_run, training_run / "backend", 100)
            for env in [baseline, training]:
                self.assertLessEqual(len(env["TMPDIR"].encode()) + 1 + 36, 107)
                self.assertTrue(Path(env["TMPDIR"]).is_dir())
                # Real Unix bind, matching the UUID socket name vLLM creates.
                endpoint = Path(env["TMPDIR"]) / "00000000-0000-0000-0000-000000000000"
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.bind(str(endpoint))
                endpoint.unlink()
            for name in ["EDGETRL_INSTANCE", "JIUWENSWARM_HOME", "JW_WORKSPACE_ROOT",
                         "AW_EDGETRL_TRACE_ROOT", "TMPDIR", "AW_MCP_PORT", "JW_API_BASE",
                         "JW_AGENT_SERVER_PORT", "JW_GATEWAY_URL", "AW_EDGETRL_ENV_FILE"]:
                self.assertNotEqual(baseline[name], training[name], name)
            self.assertNotIn("CLOUD_API_KEY", Path(training["AW_EDGETRL_ENV_FILE"]).read_text())

    def test_busy_or_occupied_gpu_is_not_free(self):
        self.assertTrue(queue.eligible(gpu()))
        self.assertFalse(queue.eligible(gpu(utilization=100)))
        self.assertFalse(queue.eligible(gpu(compute_pids=[123])))
        self.assertFalse(queue.eligible(gpu(free_mib=9000)))

    def test_one_minute_stability_is_required_and_interruption_resets_it(self):
        seen = {}
        self.assertIsNone(queue.stable_candidate([gpu()], seen, 0, 60))
        self.assertIsNone(queue.stable_candidate([gpu()], seen, 30, 60))
        self.assertEqual(queue.stable_candidate([gpu()], seen, 60, 60)["index"], 0)
        self.assertIsNone(queue.stable_candidate([gpu(compute_pids=[123])], seen, 61, 60))
        self.assertIsNone(queue.stable_candidate([gpu()], seen, 90, 60))
        self.assertIsNone(queue.stable_candidate([gpu()], seen, 120, 60))
        self.assertIsNotNone(queue.stable_candidate([gpu()], seen, 150, 60))

    def test_largest_free_gpu_selected_only_after_stability(self):
        seen = {}
        snapshots = [gpu(0, free_mib=38000), gpu(2, free_mib=40000)]
        queue.stable_candidate(snapshots, seen, 0, 60)
        self.assertEqual(queue.stable_candidate(snapshots, seen, 60, 60)["index"], 2)

    def test_static_config_isolated_without_changing_models_or_source(self):
        source = {"router": {"model_path": queue.BASE_MODEL, "training_enabled": False,
                             "cloud_models": {"SIMPLE": "original-model"}},
                  "inference": {"training_enabled": False},
                  "runtime": {"cuda_visible_devices_router": "0", "log": "/old/runtime/log"}}
        copied = queue.baseline_config(source, "/old", "/new", 7)
        self.assertFalse(copied["router"]["training_enabled"])
        self.assertFalse(copied["inference"]["training_enabled"])
        self.assertEqual(copied["router"]["cloud_models"], source["router"]["cloud_models"])
        self.assertEqual(copied["runtime"]["cuda_visible_devices_router"], "7")
        self.assertEqual(copied["runtime"]["log"], "/new/runtime/log")
        self.assertEqual(source["runtime"]["cuda_visible_devices_router"], "0")
        source["router"]["training_enabled"] = True
        with self.assertRaisesRegex(ValueError, "training flags"):
            queue.baseline_config(source, "/old", "/new", 0)
        source["router"].update(training_enabled=False, model_path="/trained/merged-v1")
        with self.assertRaisesRegex(ValueError, "original"):
            queue.baseline_config(source, "/old", "/new", 0)

    def test_evaluation_requires_selected_checkpoint_and_disabled_training(self):
        checkpoint = Path("/old/trained-v9")
        source = {"router": {"model_path": str(checkpoint), "training_enabled": False},
                  "inference": {"training_enabled": False}, "runtime": {}}
        copied = queue.evaluation_config(source, "/old", "/new", 2, checkpoint=checkpoint)
        self.assertEqual(copied["router"]["model_path"], str(checkpoint))
        with self.assertRaisesRegex(ValueError, "selected checkpoint"):
            queue.evaluation_config(source, "/old", "/new", 2, checkpoint=Path("/other/v8"))
        for section in ["router", "inference"]:
            source[section]["training_enabled"] = True
            with self.assertRaisesRegex(ValueError, "training flags"):
                queue.evaluation_config(source, "/old", "/new", 2, checkpoint=checkpoint)
            source[section]["training_enabled"] = False
        with self.assertRaisesRegex(ValueError, "original"):
            queue.baseline_config(source, "/old", "/new", 2)

    def test_complete_baseline_requires_exactly_one_grade_per_task(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            rows = [{"task_id": "a", "success": True, "edgetrl": {"ok": True}},
                    {"task_id": "b", "success": False, "edgetrl": {"ok": True}}]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            result = queue.results_summary(path, ["a", "b"])
            self.assertTrue(result["complete"])
            self.assertEqual(result["passed"], 1)
            path.write_text("\n".join(json.dumps(row) for row in [rows[0], rows[0]]) + "\n")
            self.assertFalse(queue.results_summary(path, ["a", "b"])["complete"])
            path.write_text(json.dumps(rows[0]) + '\n{"task_id":')
            result = queue.results_summary(path, ["a", "b"])
            self.assertEqual(result["graded"], 1)
            self.assertFalse(result["complete"])


if __name__ == "__main__":
    unittest.main()
