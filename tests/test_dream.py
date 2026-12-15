"""Unit tests for Phase 2.9 systemd ordering and Hub ERROR_MESSAGE timeout diagnostics."""

from __future__ import annotations

import http.server
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error

from nrem.config import NremConfig, load_config, save_config
from nrem.dream import (
    DREAM_CONVERSATION_TAG,
    HubDaemonInfo,
    _build_runner_invocation,
    _create_hub_conversation,
    _get_hub_conversation_state,
    _inspect_hub_transcript_state,
    _update_hub_conversation_annotations,
    commit_corpus_git_snapshot,
    init_corpus_git_repo,
    poll_hub_conversation_completion,
    resolve_dream_prompt_path,
    run_dream,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, steps: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(s) + "\n" for s in steps), encoding="utf-8")
    return path


class TestDreamSystemdAndHubTimeoutDiagnosticsPhase29(unittest.TestCase):
    def test_systemd_dream_service_orders_after_antigravity_cli_daemon_and_matches_packaged_copy(self) -> None:
        top_service = REPO_ROOT / "systemd" / "nrem-dream.service"
        pkg_service = REPO_ROOT / "src" / "nrem" / "systemd" / "nrem-dream.service"
        self.assertTrue(top_service.is_file())
        self.assertTrue(pkg_service.is_file())

        top_text = top_service.read_text(encoding="utf-8")
        pkg_text = pkg_service.read_text(encoding="utf-8")
        self.assertEqual(top_service.read_bytes(), pkg_service.read_bytes())
        self.assertEqual(top_text, pkg_text)
        self.assertIn("\nAfter=antigravity-cli-daemon.service\n", top_text)
        self.assertNotIn("network.target", top_text)
        self.assertNotIn("network-online.target", top_text)
        self.assertNotIn("nrem-memory-mount.service", top_text)

    def test_poll_hub_timeout_surfaces_most_recent_trailing_error_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conv_id = "11111111-2222-3333-4444-555555555555"

            # 1. Trailing `ERROR_MESSAGE` (`error` field + trailing `GENERIC` telemetry step) is surfaced
            t_err = _write_jsonl(
                root / "err-field.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "ERROR_MESSAGE",
                        "error": "First transient 429 rate limit",
                    },
                    {
                        "step_index": 2,
                        "type": "ERROR_MESSAGE",
                        "error": "RESOURCE_EXHAUSTED: model capacity unavailable in region",
                    },
                    {"step_index": 3, "type": "GENERIC", "status": "DONE"},
                ],
            )
            with self.assertRaises(RuntimeError) as ctx_err:
                poll_hub_conversation_completion(
                    t_err,
                    conv_id=conv_id,
                    timeout_seconds=0.03,
                    poll_interval=0.01,
                )
            msg_err = str(ctx_err.exception)
            self.assertIn("Timed out after", msg_err)
            self.assertIn("Last Hub ERROR_MESSAGE: RESOURCE_EXHAUSTED: model capacity unavailable in region", msg_err)
            self.assertNotIn("First transient 429", msg_err)

            # 2. Trailing `ERROR_MESSAGE` using `content` or `message` field is also surfaced
            for field_name in ("content", "message"):
                with self.subTest(field=field_name):
                    t_alt = _write_jsonl(
                        root / f"alt-{field_name}.jsonl",
                        [
                            {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                            {
                                "step_index": 1,
                                "type": "ERROR_MESSAGE",
                                field_name: f"Upstream gateway failure via {field_name}",
                            },
                        ],
                    )
                    with self.assertRaises(RuntimeError) as ctx_alt:
                        poll_hub_conversation_completion(
                            t_alt,
                            conv_id=conv_id,
                            timeout_seconds=0.02,
                            poll_interval=0.005,
                        )
                    self.assertIn(
                        f"Last Hub ERROR_MESSAGE: Upstream gateway failure via {field_name}",
                        str(ctx_alt.exception),
                    )

            # 3. Earlier `ERROR_MESSAGE` followed by an in-progress `PLANNER_RESPONSE` tool call is NOT
            #    misreported as the active trailing failure when the tool call itself times out.
            t_recovered_midturn = _write_jsonl(
                root / "recovered-midturn.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {"step_index": 1, "type": "ERROR_MESSAGE", "error": "Old retried 503 error"},
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "tool_calls": [{"name": "run_command", "args": {"CommandLine": "nrem status"}}],
                    },
                ],
            )
            with self.assertRaises(RuntimeError) as ctx_mid:
                poll_hub_conversation_completion(
                    t_recovered_midturn,
                    conv_id=conv_id,
                    timeout_seconds=0.02,
                    poll_interval=0.005,
                )
            self.assertNotIn("Last Hub ERROR_MESSAGE:", str(ctx_mid.exception))
            self.assertNotIn("Old retried 503 error", str(ctx_mid.exception))

            # 4. Transient `ERROR_MESSAGE` that Hub retries and completes with `PLANNER_RESPONSE` `DONE`
            #    before the deadline still succeeds cleanly!
            t_retry_ok = _write_jsonl(
                root / "retry-success.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {"step_index": 1, "type": "ERROR_MESSAGE", "error": "Transient 503 retrying"},
                ],
            )

            def _append_final_done() -> None:
                time.sleep(0.025)
                with t_retry_ok.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 2,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-11-15T03:00:02Z",
                                "content": "Dream cycle complete.",
                            }
                        )
                        + "\n"
                    )

            writer = threading.Thread(target=_append_final_done, daemon=True)
            writer.start()
            done_res = poll_hub_conversation_completion(
                t_retry_ok,
                conv_id=conv_id,
                timeout_seconds=0.5,
                poll_interval=0.01,
            )
            writer.join(timeout=0.5)
            self.assertEqual(done_res["conversation_id"], conv_id)
            self.assertEqual(done_res["steps"], 3)


class TestPhase32DreamModelAndHubPollingHardening(unittest.TestCase):
    def test_dream_model_config_precedence_and_runner_invocations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            cfg_path = root / "config" / "config.json"
            mem_dir = root / "memory"
            state_dir = root / "state"

            # 1. Default NremConfig values & save_config/load_config round-trip
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and not k.startswith("XDG_")
            }
            clean_env["HOME"] = str(fake_home)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                default_cfg = load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)
                self.assertEqual(default_cfg.dream_model, "")
                self.assertEqual(default_cfg.stop_exclude_patterns, ())

                save_config(
                    {
                        "dream_model": "gemini-3.8-flash",
                        "stop_exclude_patterns": ("^Daily morning tech briefing", r"\[no-memory\]"),
                    },
                    config_path=cfg_path,
                )
                cfg_from_json = load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)
                self.assertEqual(cfg_from_json.dream_model, "gemini-3.8-flash")
                self.assertEqual(
                    cfg_from_json.stop_exclude_patterns,
                    ("^Daily morning tech briefing", r"\[no-memory\]"),
                )

            # 2. NREM_DREAM_MODEL overrides config.json dream_model; CLI/explicit model overrides both
            with mock.patch.dict(
                os.environ,
                {**clean_env, "NREM_DREAM_MODEL": "gemini-pro-orchestrator"},
                clear=True,
            ):
                cfg_env = load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)
                self.assertEqual(cfg_env.dream_model, "gemini-pro-orchestrator")

                prompt_path = resolve_dream_prompt_path()
                hub = HubDaemonInfo(pid=1234, csrf_token="tok_secret", hub_port="5387")

                # Hub antigravity picks env model (`--model=gemini-pro-orchestrator`)
                cmd_hub_env, env_hub = _build_runner_invocation(
                    cfg_from_json,
                    runner="antigravity",
                    prompt_path=prompt_path,
                    date_str="2026-11-21",
                    custom_cmd=None,
                    hub_info=hub,
                )
                self.assertIn("--model=gemini-pro-orchestrator", cmd_hub_env)
                self.assertEqual(env_hub["NREM_DREAM_MODEL"], "gemini-pro-orchestrator")

                # Explicit CLI model overrides NREM_DREAM_MODEL across all runners
                cmd_hub_cli, env_hub_cli = _build_runner_invocation(
                    cfg_env,
                    runner="antigravity",
                    prompt_path=prompt_path,
                    date_str="2026-11-21",
                    custom_cmd=None,
                    model="flash",
                    hub_info=hub,
                )
                self.assertIn("--model=flash", cmd_hub_cli)
                self.assertEqual(env_hub_cli["NREM_DREAM_MODEL"], "flash")

                cmd_standalone, _ = _build_runner_invocation(
                    cfg_env,
                    runner="antigravity",
                    prompt_path=prompt_path,
                    date_str="2026-11-21",
                    custom_cmd=None,
                    model="pro",
                    hub_info=None,
                )
                idx_m = cmd_standalone.index("--model")
                self.assertEqual(cmd_standalone[idx_m + 1], "pro")

                cmd_hermes, _ = _build_runner_invocation(
                    cfg_env,
                    runner="hermes",
                    prompt_path=prompt_path,
                    date_str="2026-11-21",
                    custom_cmd=None,
                    model="anthropic/claude-sonnet-4-5",
                )
                idx_hm = cmd_hermes.index("--model")
                self.assertEqual(cmd_hermes[idx_hm + 1], "anthropic/claude-sonnet-4-5")

                # run_dream dry-run surfaces resolved model and runner command
                dry_hermes = run_dream(
                    cfg_env,
                    runner="hermes",
                    model="openai/gpt-5",
                    dry_run=True,
                )
                self.assertEqual(dry_hermes["status"], "dry-run")
                self.assertEqual(dry_hermes["model"], "openai/gpt-5")
                self.assertIn("--model", dry_hermes["command"])
                self.assertIn("openai/gpt-5", dry_hermes["command"])

                dry_custom = run_dream(
                    cfg_env,
                    runner="custom",
                    custom_cmd="echo ok",
                    dry_run=True,
                )
                self.assertEqual(dry_custom["model"], "gemini-pro-orchestrator")
                self.assertEqual(dry_custom["env"]["NREM_DREAM_MODEL"], "gemini-pro-orchestrator")

            # 3. Invalid dream_model & stop_exclude_patterns rejected cleanly
            for bad_cfg_kwargs in (
                {"dream_model": "   "},
                {"stop_exclude_patterns": "not-a-sequence"},
                {"stop_exclude_patterns": ("",)},
                {"stop_exclude_patterns": ("   ",)},
                {"stop_exclude_patterns": (123,)},
            ):
                with self.subTest(bad_cfg_kwargs=bad_cfg_kwargs):
                    with self.assertRaises(ValueError):
                        NremConfig(
                            config_path=cfg_path,
                            memory_dir=mem_dir,
                            state_dir=state_dir,
                            **bad_cfg_kwargs,
                        )
            with self.assertRaises(ValueError):
                run_dream(default_cfg, runner="hermes", model="bad model", dry_run=True)
            with self.assertRaises(ValueError):
                run_dream(default_cfg, runner="hermes", model="--inject", dry_run=True)

    def test_hub_inspect_rejects_empty_content_planner_response_and_survives_retry_gap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conv_id = "22222222-3333-4444-5555-666666666666"

            # Empty-content PLANNER_RESPONSE (omitted content, "", and whitespace) MUST stay "pending"
            for label, extra_fields in (
                ("missing-content", {}),
                ("empty-string", {"content": ""}),
                ("whitespace-only", {"content": "   \n\t  "}),
            ):
                with self.subTest(case=label):
                    t_empty = _write_jsonl(
                        root / f"{label}.jsonl",
                        [
                            {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                            {
                                "step_index": 1,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-11-21T08:04:36Z",
                                **extra_fields,
                            },
                        ],
                    )
                    state, sig, _ = _inspect_hub_transcript_state(t_empty)
                    self.assertEqual(state, "pending")
                    self.assertIsNone(sig)

                    # Never resolves as false completion even past quiescence
                    with self.assertRaises(RuntimeError) as ctx:
                        poll_hub_conversation_completion(
                            t_empty,
                            conv_id=conv_id,
                            timeout_seconds=0.05,
                            poll_interval=0.01,
                        )
                    self.assertIn("Timed out after", str(ctx.exception))

            # Simulate real b3beac0b step 84->85->87 retry gap:
            # empty PLANNER_RESPONSE (DONE) -> gap > 1 poll_interval -> ERROR_MESSAGE -> final non-empty PLANNER_RESPONSE
            t_gap = _write_jsonl(
                root / "empty-retry-gap.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-11-21T08:04:36Z",
                    },
                ],
            )

            def _append_retry_after_gap() -> None:
                time.sleep(0.05)
                with t_gap.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 2,
                                "type": "ERROR_MESSAGE",
                                "status": "DONE",
                                "error": "model output must contain either output text or tool calls",
                            }
                        )
                        + "\n"
                    )
                time.sleep(0.02)
                with t_gap.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 3,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-11-21T08:04:41Z",
                                "content": "## Dream Consolidation Report\nClean.",
                            }
                        )
                        + "\n"
                    )

            t = threading.Thread(target=_append_retry_after_gap, daemon=True)
            t.start()
            res = poll_hub_conversation_completion(
                t_gap,
                conv_id=conv_id,
                timeout_seconds=1.0,
                poll_interval=0.015,
            )
            t.join(timeout=1.0)
            self.assertEqual(res["steps"], 4)

    def test_hub_quiescence_window_catches_plan_mode_and_stop_hook_continuations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conv_id = "33333333-4444-5555-6666-777777777777"
            t_race = _write_jsonl(
                root / "plan-stop-race.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-11-21T03:07:30Z",
                        "content": "Initial draft answer before plan review / Stop hook continuation.",
                    },
                ],
            )

            # With poll_interval=0.03, required quiesce is 0.09s (and >= 3 polls).
            # Appending [plan review] / Stop SYSTEM_MESSAGE at 0.045s (> 1 poll_interval)
            # MUST reset quiescence and wait for step 5!
            def _append_plan_continuation() -> None:
                time.sleep(0.045)
                with t_race.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 2,
                                "type": "SYSTEM_MESSAGE",
                                "status": "DONE",
                                "content": "[plan review] Plan mode is on: exit_plan_mode required.",
                            }
                        )
                        + "\n"
                        + json.dumps(
                            {
                                "step_index": 3,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "tool_calls": [{"name": "exit_plan_mode", "args": {}}],
                            }
                        )
                        + "\n"
                        + json.dumps(
                            {
                                "step_index": 4,
                                "type": "GENERIC",
                                "status": "DONE",
                                "content": "Plan mode is off.",
                            }
                        )
                        + "\n"
                    )
                time.sleep(0.03)
                with t_race.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 5,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-11-21T03:09:55Z",
                                "content": "## Dream Consolidation Report\nConsolidation complete.",
                            }
                        )
                        + "\n"
                    )

            writer = threading.Thread(target=_append_plan_continuation, daemon=True)
            writer.start()
            res = poll_hub_conversation_completion(
                t_race,
                conv_id=conv_id,
                timeout_seconds=1.5,
                poll_interval=0.03,
            )
            writer.join(timeout=1.0)
            self.assertEqual(res["steps"], 6)


class _FakeHttpResponse:
    """Minimal context-manager mock for `urllib.request.urlopen` responses."""

    def __init__(self, payload: dict | str | bytes, status: int = 200) -> None:
        if isinstance(payload, dict):
            raw = json.dumps(payload).encode("utf-8")
        elif isinstance(payload, str):
            raw = payload.encode("utf-8")
        else:
            raw = payload
        self._buf = io.BytesIO(raw)
        self.status = status

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._buf.close()
        return False


def _header_ci(req, name: str) -> str | None:
    target = name.lower()
    for k, v in req.header_items():
        if k.lower() == target:
            return v
    return None


class TestPhase34ConversationServicePolling(unittest.TestCase):
    def test_get_hub_conversation_state_headers_shapes_and_error_redaction(self) -> None:
        secret_csrf = "csrf-test-secret-00000001"
        hub = HubDaemonInfo(pid=10101, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000001"
        captured: list[tuple[object, float]] = []

        # 1. Top-level Conversation shape (live Hub response), wrapped shape, and snake_case fallback
        payloads = [
            {
                "id": conv_id,
                "metadata": {"createTime": "2026-12-03T03:00:00Z"},
                "annotations": {},
                "state": {"runState": "RUN_STATE_IDLE", "updateTime": "2026-12-03T03:05:00Z"},
            },
            {"conversation": {"id": conv_id, "state": {"runState": "RUN_STATE_RUNNING"}}},
            {"id": conv_id, "state": {"run_state": "RUN_STATE_CANCELLING"}},
        ]
        expected = ["RUN_STATE_IDLE", "RUN_STATE_RUNNING", "RUN_STATE_CANCELLING"]

        def _fake_open_ok(req, timeout=None):
            captured.append((req, timeout))
            return _FakeHttpResponse(payloads[len(captured) - 1])

        with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_fake_open_ok):
            for exp_state in expected:
                run_state, err = _get_hub_conversation_state(hub, conv_id, timeout=3.5)
                self.assertEqual(run_state, exp_state)
                self.assertIsNone(err)

        self.assertEqual(len(captured), 3)
        req0, timeout0 = captured[0]
        self.assertEqual(
            req0.full_url,
            "http://localhost:5387/product.v1.ConversationService/GetConversation",
        )
        self.assertEqual(req0.get_method(), "POST")
        self.assertEqual(timeout0, 3.5)
        self.assertEqual(json.loads(req0.data.decode("utf-8")), {"conversationId": conv_id})
        self.assertEqual(_header_ci(req0, "Content-Type"), "application/json")
        self.assertEqual(_header_ci(req0, "Connect-Protocol-Version"), "1")
        self.assertEqual(_header_ci(req0, "x-antigravity-csrf-token"), secret_csrf)

        # 2. Malformed / unspecified responses return clean error codes without crashing
        bad_payloads: list[tuple[dict | str, str]] = [
            ({"id": conv_id, "state": {"runState": "RUN_STATE_UNSPECIFIED"}}, "unspecified_run_state"),
            ({"id": conv_id, "state": {}}, "missing_run_state"),
            ({"id": conv_id}, "invalid_response"),
            ("not-json", "invalid_json"),
        ]
        for body, expected_code in bad_payloads:
            with self.subTest(expected_code=expected_code):
                with mock.patch(
                    "nrem.dream._HUB_LOOPBACK_OPENER.open",
                    return_value=_FakeHttpResponse(body),
                ):
                    run_state, err = _get_hub_conversation_state(hub, conv_id)
                self.assertIsNone(run_state)
                self.assertEqual(err, expected_code)

        # 3. HTTP / transport errors classify cleanly and NEVER leak CSRF token
        url = "http://localhost:5387/product.v1.ConversationService/GetConversation"
        error_cases: list[tuple[str, Exception, str]] = [
            (
                "http-404-plain",
                urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b"404 page not found\n")),
                "unimplemented",
            ),
            (
                "http-404-none-fp",
                urllib.error.HTTPError(url, 404, "Not Found", {}, None),
                "unimplemented",
            ),
            (
                "http-404-connect-not-found",
                urllib.error.HTTPError(
                    url,
                    404,
                    "Not Found",
                    {},
                    io.BytesIO(b'{"code":"not_found","message":"conversation not found"}'),
                ),
                "not_found",
            ),
            (
                "http-405",
                urllib.error.HTTPError(url, 405, "Method Not Allowed", {}, None),
                "unimplemented",
            ),
            (
                "http-501",
                urllib.error.HTTPError(url, 501, "Not Implemented", {}, None),
                "unimplemented",
            ),
            (
                "http-401-leaking-body",
                urllib.error.HTTPError(
                    url,
                    401,
                    "Unauthorized",
                    {},
                    io.BytesIO(
                        json.dumps(
                            {"code": "unauthenticated", "message": f"invalid token {secret_csrf}"}
                        ).encode("utf-8")
                    ),
                ),
                "unauthorized",
            ),
            (
                "url-error-leaking-reason",
                urllib.error.URLError(f"refused with {secret_csrf}"),
                "url_error",
            ),
            (
                "timeout-error",
                TimeoutError(f"timed out {secret_csrf}"),
                "timeout",
            ),
        ]
        for label, exc, expected_err in error_cases:
            with self.subTest(case=label):
                with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=exc):
                    run_state, err = _get_hub_conversation_state(hub, conv_id)
                self.assertIsNone(run_state)
                self.assertEqual(err, expected_err)
                self.assertNotIn(secret_csrf, str(err))

        # 4. Invalid hub info never invokes urlopen
        bad_hub = HubDaemonInfo(pid=1, csrf_token="", hub_port="5387")
        with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open") as m_open:
            run_state, err = _get_hub_conversation_state(bad_hub, conv_id)
        self.assertIsNone(run_state)
        self.assertEqual(err, "invalid_hub_info")
        m_open.assert_not_called()

    def test_poll_running_to_idle_finishes_fast_without_waiting_transcript_quiescence(self) -> None:
        secret_csrf = "csrf-test-secret-00000002"
        hub = HubDaemonInfo(pid=10102, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000002"

        with tempfile.TemporaryDirectory() as tmp:
            transcript = _write_jsonl(
                Path(tmp) / "transcript.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "tool_calls": [{"name": "run_command", "args": {"CommandLine": "nrem list"}}],
                    },
                ],
            )
            seen_tokens: list[str | None] = []
            call_num = 0

            def _fake_open(req, timeout=None):
                nonlocal call_num
                call_num += 1
                seen_tokens.append(_header_ci(req, "x-antigravity-csrf-token"))
                if call_num == 1:
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_RUNNING"}})
                with transcript.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 2,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-12-03T03:01:00Z",
                                "content": "## Dream Consolidation Report\nClean.",
                            }
                        )
                        + "\n"
                    )
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})

            started = time.monotonic()
            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_fake_open):
                res = poll_hub_conversation_completion(
                    transcript,
                    conv_id=conv_id,
                    timeout_seconds=1.5,
                    poll_interval=0.02,
                    quiesce_seconds=5.0,
                    hub_info=hub,
                )
            elapsed = time.monotonic() - started

            self.assertLess(elapsed, 0.8)
            self.assertEqual(res["conversation_id"], conv_id)
            self.assertEqual(res["completion_source"], "conversation_service")
            self.assertEqual(res["polls"], 2)
            self.assertEqual(res["steps"], 3)
            self.assertEqual(seen_tokens, [secret_csrf, secret_csrf])
            self.assertNotIn(secret_csrf, json.dumps(res))

    def test_poll_startup_race_idle_before_start_waits_for_running_then_idle(self) -> None:
        secret_csrf = "csrf-test-secret-00000003"
        hub = HubDaemonInfo(pid=10103, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000003"

        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "transcript.jsonl"
            call_num = 0

            def _fake_open(req, timeout=None):
                nonlocal call_num
                call_num += 1
                if call_num == 1:
                    # Transcript does not exist yet, server momentarily reports IDLE
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})
                if call_num == 2:
                    # Only USER_INPUT exists, still no post-user step
                    _write_jsonl(
                        transcript,
                        [{"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"}],
                    )
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})
                if call_num == 3:
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_RUNNING"}})
                with transcript.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 1,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-12-03T03:02:00Z",
                                "content": "Done.",
                            }
                        )
                        + "\n"
                    )
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})

            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_fake_open):
                res = poll_hub_conversation_completion(
                    transcript,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res["polls"], 4)
            self.assertEqual(res["steps"], 2)
            self.assertEqual(res["completion_source"], "conversation_service")

            # Conversation stuck in IDLE forever with only USER_INPUT MUST time out, never succeed
            stuck_transcript = _write_jsonl(
                Path(tmp) / "stuck.jsonl",
                [{"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"}],
            )
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    poll_hub_conversation_completion(
                        stuck_transcript,
                        conv_id=conv_id,
                        timeout_seconds=0.05,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("Timed out after", str(ctx.exception))
            self.assertNotIn(secret_csrf, str(ctx.exception))

    def test_poll_idle_with_terminal_error_raises_and_transient_error_while_running_recovers(self) -> None:
        secret_csrf = "csrf-test-secret-00000004"
        hub = HubDaemonInfo(pid=10104, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000004"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. RUNNING -> IDLE with trailing ERROR_MESSAGE (+ GENERIC) raises RuntimeError immediately
            t_err_msg = _write_jsonl(
                root / "err-msg.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "ERROR_MESSAGE",
                        "error": "RESOURCE_EXHAUSTED: model quota exceeded",
                    },
                    {"step_index": 2, "type": "GENERIC", "status": "DONE"},
                ],
            )
            states = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": next(states)}}
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx_err:
                    poll_hub_conversation_completion(
                        t_err_msg,
                        conv_id=conv_id,
                        timeout_seconds=1.0,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("RESOURCE_EXHAUSTED: model quota exceeded", str(ctx_err.exception))
            self.assertNotIn(secret_csrf, str(ctx_err.exception))

            # 2. Immediate IDLE on poll 1 with trailing ERROR_MESSAGE also raises RuntimeError
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx_imm:
                    poll_hub_conversation_completion(
                        t_err_msg,
                        conv_id=conv_id,
                        timeout_seconds=1.0,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("RESOURCE_EXHAUSTED: model quota exceeded", str(ctx_imm.exception))
            self.assertNotIn(secret_csrf, str(ctx_imm.exception))

            # 3. IDLE with status == "ERROR" raises RuntimeError with step detail
            t_status_err = _write_jsonl(
                root / "status-err.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "ERROR"},
                ],
            )
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx_status:
                    poll_hub_conversation_completion(
                        t_status_err,
                        conv_id=conv_id,
                        timeout_seconds=1.0,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("status=ERROR", str(ctx_status.exception))
            self.assertNotIn(secret_csrf, str(ctx_status.exception))

            # 4. Transient ERROR_MESSAGE while RUN_STATE_RUNNING recovers cleanly on retry
            t_recover = _write_jsonl(
                root / "recover.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {"step_index": 1, "type": "ERROR_MESSAGE", "error": "Transient 503 retrying"},
                ],
            )
            poll_idx = 0

            def _recover_open(req, timeout=None):
                nonlocal poll_idx
                poll_idx += 1
                if poll_idx == 1:
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_RUNNING"}})
                with t_recover.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_index": 2,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-12-03T03:03:00Z",
                                "content": "Recovered cleanly.",
                            }
                        )
                        + "\n"
                    )
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})

            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_recover_open):
                res = poll_hub_conversation_completion(
                    t_recover,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res["completion_source"], "conversation_service")
            self.assertEqual(res["steps"], 3)

    def test_poll_cancelling_waits_until_idle(self) -> None:
        secret_csrf = "csrf-test-secret-00000005"
        hub = HubDaemonInfo(pid=10105, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000005"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_done = _write_jsonl(
                root / "cancel-done.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:04:00Z",
                        "content": "Stopping cleanly.",
                    },
                ],
            )
            seq = iter(
                [
                    "RUN_STATE_RUNNING",
                    "RUN_STATE_CANCELLING",
                    "RUN_STATE_CANCELLING",
                    "RUN_STATE_IDLE",
                ]
            )
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": next(seq)}}
                ),
            ):
                res = poll_hub_conversation_completion(
                    t_done,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res["polls"], 4)
            self.assertEqual(res["completion_source"], "conversation_service")

            # CANCELLING -> IDLE without final text PLANNER_RESPONSE settles after confirmation poll
            t_tool_only = _write_jsonl(
                root / "cancel-tool.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "tool_calls": [{"name": "run_command", "args": {"CommandLine": "nrem status"}}],
                    },
                ],
            )
            seq2 = iter(["RUN_STATE_CANCELLING", "RUN_STATE_IDLE", "RUN_STATE_IDLE"])
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": next(seq2)}}
                ),
            ):
                res2 = poll_hub_conversation_completion(
                    t_tool_only,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res2["polls"], 3)
            self.assertEqual(res2["completion_source"], "conversation_service")

    def test_poll_idle_without_saw_running_requires_confirmation_and_handles_continuation(self) -> None:
        secret_csrf = "csrf-test-secret-00000006"
        hub = HubDaemonInfo(pid=10106, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000006"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_fast = _write_jsonl(
                root / "fast.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:05:00Z",
                        "content": "Finished before first poll.",
                    },
                ],
            )
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ),
            ):
                res = poll_hub_conversation_completion(
                    t_fast,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res["polls"], 2)
            self.assertEqual(res["completion_source"], "conversation_service")

            # Brief IDLE followed by continuation RUNNING -> IDLE waits for continuation to finish
            t_cont = _write_jsonl(
                root / "continuation.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:05:00Z",
                        "content": "Draft before continuation.",
                    },
                ],
            )
            step_idx = 0

            def _cont_open(req, timeout=None):
                nonlocal step_idx
                step_idx += 1
                if step_idx == 1:
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})
                if step_idx == 2:
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_RUNNING"}})
                with t_cont.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps({"step_index": 2, "type": "SYSTEM_MESSAGE", "content": "Continue."})
                        + "\n"
                        + json.dumps(
                            {
                                "step_index": 3,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-12-03T03:05:10Z",
                                "content": "Final consolidated report.",
                            }
                        )
                        + "\n"
                    )
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})

            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_cont_open):
                res_cont = poll_hub_conversation_completion(
                    t_cont,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res_cont["polls"], 3)
            self.assertEqual(res_cont["steps"], 4)
            self.assertEqual(res_cont["completion_source"], "conversation_service")

    def test_poll_fallbacks_to_transcript_quiescence_on_rpc_errors_and_hub_info_none(self) -> None:
        secret_csrf = "csrf-test-secret-00000007"
        hub = HubDaemonInfo(pid=10107, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000007"
        url = "http://localhost:5387/product.v1.ConversationService/GetConversation"

        with tempfile.TemporaryDirectory() as tmp:
            transcript = _write_jsonl(
                Path(tmp) / "done.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:06:00Z",
                        "content": "## Dream Consolidation Report\nDone.",
                    },
                ],
            )

            # 1. hub_info=None never calls urlopen and uses transcript fallback
            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open") as m_open:
                res_none = poll_hub_conversation_completion(
                    transcript,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=None,
                )
            m_open.assert_not_called()
            self.assertEqual(res_none["completion_source"], "transcript_fallback")
            self.assertGreaterEqual(res_none["polls"], 3)

            # 2. HTTP 404 (plain / Connect not_found), 501, 405, URLError, TimeoutError fall back cleanly
            fallback_cases: list[tuple[str, object, int | None]] = [
                (
                    "http-404-plain",
                    lambda req, timeout=None: (_ for _ in ()).throw(
                        urllib.error.HTTPError(
                            url, 404, "Not Found", {}, io.BytesIO(b"404 page not found\n")
                        )
                    ),
                    1,
                ),
                (
                    "http-404-not-found",
                    lambda req, timeout=None: (_ for _ in ()).throw(
                        urllib.error.HTTPError(
                            url,
                            404,
                            "Not Found",
                            {},
                            io.BytesIO(b'{"code":"not_found","message":"missing"}'),
                        )
                    ),
                    None,
                ),
                (
                    "http-501",
                    lambda req, timeout=None: (_ for _ in ()).throw(
                        urllib.error.HTTPError(url, 501, "Not Implemented", {}, None)
                    ),
                    1,
                ),
                (
                    "http-405",
                    lambda req, timeout=None: (_ for _ in ()).throw(
                        urllib.error.HTTPError(url, 405, "Method Not Allowed", {}, None)
                    ),
                    1,
                ),
                (
                    "url-error",
                    lambda req, timeout=None: (_ for _ in ()).throw(
                        urllib.error.URLError(ConnectionRefusedError(f"refused {secret_csrf}"))
                    ),
                    None,
                ),
                (
                    "timeout-error",
                    lambda req, timeout=None: (_ for _ in ()).throw(
                        TimeoutError(f"rpc timeout {secret_csrf}")
                    ),
                    None,
                ),
            ]
            for label, effect, expected_max_calls in fallback_cases:
                with self.subTest(case=label):
                    with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=effect) as m_open:
                        res = poll_hub_conversation_completion(
                            transcript,
                            conv_id=conv_id,
                            timeout_seconds=1.0,
                            poll_interval=0.01,
                            hub_info=hub,
                        )
                    self.assertEqual(res["completion_source"], "transcript_fallback")
                    self.assertEqual(res["steps"], 2)
                    self.assertGreaterEqual(res["polls"], 3)
                    if expected_max_calls is not None:
                        self.assertEqual(m_open.call_count, expected_max_calls)

            # 3. Timeout after URLError with CSRF-containing exception still never leaks CSRF token
            pending_transcript = _write_jsonl(
                Path(tmp) / "pending.jsonl",
                [{"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"}],
            )
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=urllib.error.URLError(f"cannot reach hub ({secret_csrf})"),
            ):
                with self.assertRaises(RuntimeError) as ctx_to:
                    poll_hub_conversation_completion(
                        pending_transcript,
                        conv_id=conv_id,
                        timeout_seconds=0.04,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("Timed out after", str(ctx_to.exception))
            self.assertNotIn(secret_csrf, str(ctx_to.exception))

    def test_poll_clamps_rpc_timeout_and_run_dream_wires_hub_info(self) -> None:
        secret_csrf = "csrf-test-secret-00000008"
        hub = HubDaemonInfo(pid=10108, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000008"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending_transcript = _write_jsonl(
                root / "pending.jsonl",
                [{"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"}],
            )
            observed_timeouts: list[float] = []

            def _slow_running(req, timeout=None):
                observed_timeouts.append(float(timeout))
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_RUNNING"}})

            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_slow_running):
                with self.assertRaises(RuntimeError) as ctx:
                    poll_hub_conversation_completion(
                        pending_transcript,
                        conv_id=conv_id,
                        timeout_seconds=0.06,
                        poll_interval=0.015,
                        hub_info=hub,
                    )
            self.assertIn("Timed out after", str(ctx.exception))
            self.assertNotIn(secret_csrf, str(ctx.exception))
            self.assertTrue(observed_timeouts)
            self.assertTrue(all(t <= 0.06 + 1e-6 for t in observed_timeouts))

            # Verify run_dream passes hub_info to ConversationService polling end-to-end
            fake_home = root / "home"
            fake_bin = fake_home / ".local" / "bin"
            fake_bin.mkdir(parents=True)
            fake_agy = fake_bin / "agy"
            fake_agy.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                f"print(json.dumps({{'response': {{'newConversation': {{'conversationId': {conv_id!r}}}}}}}))\n",
                encoding="utf-8",
            )
            fake_agy.chmod(0o755)

            transcript = (
                fake_home
                / ".gemini"
                / "antigravity-cli"
                / "brain"
                / conv_id
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            _write_jsonl(
                transcript,
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:07:00Z",
                        "content": "## Dream Consolidation Report\nClean.",
                    },
                ],
            )
            cfg = NremConfig(
                config_path=root / "config" / "config.json",
                memory_dir=root / "memory",
                state_dir=root / "state",
            )
            rpc_seq = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])
            seen_headers: list[str | None] = []
            seen_paths: list[str] = []

            def _run_dream_open(req, timeout=None):
                seen_headers.append(_header_ci(req, "x-antigravity-csrf-token"))
                seen_paths.append(req.full_url)
                if req.full_url.endswith("/CreateConversation"):
                    return _FakeHttpResponse({"conversation": {"id": conv_id}})
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(rpc_seq)}})

            env_override = {
                "HOME": str(fake_home),
                "PATH": f"{fake_bin}:/usr/bin:/bin",
            }
            with mock.patch.dict(os.environ, env_override, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=hub), mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_run_dream_open
            ):
                dream_res = run_dream(cfg, runner="antigravity", timeout=2.0, poll_interval=0.01)

            self.assertEqual(dream_res["status"], "ok")
            self.assertEqual(dream_res["mode"], "hub")
            self.assertEqual(dream_res["conversation_id"], conv_id)
            self.assertEqual(dream_res["creation_source"], "conversation_service")
            self.assertEqual(dream_res["completion_source"], "conversation_service")
            self.assertEqual(dream_res["tags"], [DREAM_CONVERSATION_TAG])
            self.assertIs(dream_res["archived"], False)
            self.assertEqual(seen_headers, [secret_csrf, secret_csrf, secret_csrf])
            self.assertTrue(seen_paths[0].endswith("/CreateConversation"))
            self.assertTrue(seen_paths[1].endswith("/GetConversation"))
            self.assertTrue(seen_paths[2].endswith("/GetConversation"))
            self.assertNotIn(secret_csrf, json.dumps(dream_res))

    def test_poll_idle_catches_status_error_followed_by_trailing_generic(self) -> None:
        secret_csrf = "csrf-test-secret-00000009"
        hub = HubDaemonInfo(pid=10109, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-000000000009"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. PLANNER_RESPONSE(status="ERROR") followed by GENERIC(status="DONE") MUST fail on RUN_STATE_IDLE
            t_planner_err_generic = _write_jsonl(
                root / "planner-err-generic.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "ERROR"},
                    {"step_index": 2, "type": "GENERIC", "status": "DONE"},
                ],
            )
            state, sig, detail = _inspect_hub_transcript_state(t_planner_err_generic)
            self.assertEqual(state, "error")
            self.assertIsNone(sig)
            self.assertIn("status=ERROR", detail or "")

            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx_pg:
                    poll_hub_conversation_completion(
                        t_planner_err_generic,
                        conv_id=conv_id,
                        timeout_seconds=1.0,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("status=ERROR", str(ctx_pg.exception))
            self.assertNotIn(secret_csrf, str(ctx_pg.exception))

            # 2. ERROR_MESSAGE(status="ERROR") followed by GENERIC(status="DONE") preserves error text
            t_err_msg_status = _write_jsonl(
                root / "err-msg-status-generic.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "ERROR_MESSAGE",
                        "status": "ERROR",
                        "error": "Model backend rejected request",
                    },
                    {"step_index": 2, "type": "GENERIC", "status": "DONE"},
                ],
            )
            with mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open",
                side_effect=lambda req, timeout=None: _FakeHttpResponse(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx_em:
                    poll_hub_conversation_completion(
                        t_err_msg_status,
                        conv_id=conv_id,
                        timeout_seconds=1.0,
                        poll_interval=0.01,
                        hub_info=hub,
                    )
            self.assertIn("status=ERROR", str(ctx_em.exception))
            self.assertIn("Model backend rejected request", str(ctx_em.exception))
            self.assertNotIn(secret_csrf, str(ctx_em.exception))

    def test_get_hub_conversation_state_bypasses_env_proxy_and_blocks_redirects(self) -> None:
        secret_csrf = "csrf-test-secret-0000000a"
        conv_id = "00000000-0000-4000-8000-00000000000a"
        trap_hits: list[str] = []
        hub_hits: list[tuple[str, str | None]] = []
        mode = {"status": 200}

        class _TrapHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                trap_hits.append(f"POST {self.path}")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_GET(self) -> None:  # noqa: N802
                trap_hits.append(f"GET {self.path}")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, fmt: str, *args) -> None:
                return

        trap_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrapHandler)
        trap_port = trap_server.server_address[1]

        class _HubHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                hub_hits.append((self.path, self.headers.get("x-antigravity-csrf-token")))
                status = mode["status"]
                if status in (302, 307):
                    self.send_response(status)
                    self.send_header("Location", f"http://127.0.0.1:{trap_port}/steal")
                    self.end_headers()
                    return
                payload = json.dumps(
                    {"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args) -> None:
                return

        hub_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HubHandler)
        hub_port = hub_server.server_address[1]

        t_trap = threading.Thread(target=trap_server.serve_forever, daemon=True)
        t_hub = threading.Thread(target=hub_server.serve_forever, daemon=True)
        t_trap.start()
        t_hub.start()
        try:
            hub = HubDaemonInfo(pid=10110, csrf_token=secret_csrf, hub_port=str(hub_port))
            proxy_url = f"http://127.0.0.1:{trap_port}"
            env_with_proxy = {
                k: v
                for k, v in os.environ.items()
                if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
            }
            env_with_proxy["http_proxy"] = proxy_url
            env_with_proxy["HTTP_PROXY"] = proxy_url

            with mock.patch.dict(os.environ, env_with_proxy, clear=True):
                # 1. Direct loopback request ignores HTTP_PROXY / http_proxy completely
                run_state, err = _get_hub_conversation_state(hub, conv_id, timeout=2.0)
                self.assertEqual(run_state, "RUN_STATE_IDLE")
                self.assertIsNone(err)
                self.assertEqual(trap_hits, [])
                self.assertEqual(
                    hub_hits[-1],
                    ("/product.v1.ConversationService/GetConversation", secret_csrf),
                )

                # 2. HTTP 302 and 307 redirects are rejected without contacting redirect target
                for redirect_code in (302, 307):
                    mode["status"] = redirect_code
                    r_state, r_err = _get_hub_conversation_state(hub, conv_id, timeout=2.0)
                    self.assertIsNone(r_state)
                    self.assertEqual(r_err, f"http_{redirect_code}")
                    self.assertEqual(trap_hits, [])
        finally:
            hub_server.shutdown()
            hub_server.server_close()
            trap_server.shutdown()
            trap_server.server_close()
            t_hub.join(timeout=2.0)
            t_trap.join(timeout=2.0)

    def test_poll_deadline_expiry_before_rpc_raises_and_idle_sig_tracks_same_step_update(self) -> None:
        secret_csrf = "csrf-test-secret-0000000b"
        hub = HubDaemonInfo(pid=10111, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "00000000-0000-4000-8000-00000000000b"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Deadline already expired before RPC raises Timeout RuntimeError instead of
            #    falling through to transcript_fallback (even with quiesce_seconds=0.0 and done transcript!)
            t_done = _write_jsonl(
                root / "done-deadline.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:08:00Z",
                        "content": "Done.",
                    },
                ],
            )
            clock_ticks = iter([100.0, 101.0])
            with mock.patch("nrem.dream.time.monotonic", side_effect=lambda: next(clock_ticks)), mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open"
            ) as m_open:
                with self.assertRaises(RuntimeError) as ctx_exp:
                    poll_hub_conversation_completion(
                        t_done,
                        conv_id=conv_id,
                        timeout_seconds=0.5,
                        poll_interval=0.01,
                        quiesce_seconds=0.0,
                        hub_info=hub,
                    )
            self.assertIn("Timed out after", str(ctx_exp.exception))
            self.assertNotIn(secret_csrf, str(ctx_exp.exception))
            m_open.assert_not_called()

            # 2. Same-step-count transcript update during RUN_STATE_IDLE confirmation resets consecutive_idle
            t_mut = _write_jsonl(
                root / "same-step-mut.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-12-03T03:09:00Z",
                        "content": "Draft v1.",
                    },
                ],
            )
            call_idx = 0

            def _mut_open(req, timeout=None):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 2:
                    # Rewrite step 1 in-place (still 2 steps, still "done", updated timestamp/content)
                    _write_jsonl(
                        t_mut,
                        [
                            {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                            {
                                "step_index": 1,
                                "type": "PLANNER_RESPONSE",
                                "status": "DONE",
                                "created_at": "2026-12-03T03:09:05Z",
                                "content": "Final v2 revised report.",
                            },
                        ],
                    )
                return _FakeHttpResponse({"id": conv_id, "state": {"runState": "RUN_STATE_IDLE"}})

            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_mut_open):
                res_mut = poll_hub_conversation_completion(
                    t_mut,
                    conv_id=conv_id,
                    timeout_seconds=1.0,
                    poll_interval=0.01,
                    hub_info=hub,
                )
            self.assertEqual(res_mut["polls"], 3)
            self.assertEqual(res_mut["steps"], 2)
            self.assertEqual(res_mut["completion_source"], "conversation_service")


class TestPhase36DreamPromptAndTimerHardening(unittest.TestCase):
    def test_dream_prompt_copies_are_identical_and_prohibit_exit_plan_mode(self) -> None:
        prompt_paths = (
            REPO_ROOT / "prompts" / "DREAM_PROMPT.md",
            REPO_ROOT / "src" / "nrem" / "prompts" / "DREAM_PROMPT.md",
            REPO_ROOT / "plugins" / "antigravity" / "prompts" / "DREAM_PROMPT.md",
        )
        for path in prompt_paths:
            self.assertTrue(path.is_file(), f"Missing {path}")
            self.assertFalse(path.is_symlink(), f"{path} must not be a symlink")

        canonical_bytes = prompt_paths[0].read_bytes()
        for path in prompt_paths[1:]:
            self.assertEqual(
                canonical_bytes,
                path.read_bytes(),
                f"{prompt_paths[0]} and {path} drifted out of byte-for-byte sync",
            )

        text = canonical_bytes.decode("utf-8")
        self.assertIn("NREM.md", text)
        self.assertIn("exit_plan_mode", text)
        self.assertIn("enter_plan_mode", text)
        self.assertIn("ask_question", text)
        self.assertRegex(
            text,
            r"(?i)(never|without|do not|forbid)[^\n]*exit_plan_mode",
        )
        self.assertRegex(
            text,
            r"(?i)(no[- ]op|zero file edits|no corpus files need edits)",
        )
        self.assertIn("nrem write", text)
        self.assertIn("nrem delete", text)

    def test_systemd_dream_timer_copies_are_identical_and_disable_persistent_catchup(self) -> None:
        top_timer = REPO_ROOT / "systemd" / "nrem-dream.timer"
        pkg_timer = REPO_ROOT / "src" / "nrem" / "systemd" / "nrem-dream.timer"
        for path in (top_timer, pkg_timer):
            self.assertTrue(path.is_file(), f"Missing {path}")
            self.assertFalse(path.is_symlink(), f"{path} must not be a symlink")

        self.assertEqual(top_timer.read_bytes(), pkg_timer.read_bytes())

        text = top_timer.read_text(encoding="utf-8")
        self.assertIn("\nPersistent=false\n", text)
        self.assertNotIn("Persistent=true", text)
        self.assertIn("\nOnCalendar=*-*-* 04:00:00\n", text)
        self.assertIn("\nRandomizedDelaySec=5m\n", text)
        self.assertIn("[Install]\nWantedBy=timers.target", text)


class TestPhase45ConversationServiceDreamLifecycle(unittest.TestCase):
    def _seed_transcript(self, fake_home: Path, conv_id: str) -> Path:
        transcript = (
            fake_home
            / ".gemini"
            / "antigravity-cli"
            / "brain"
            / conv_id
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        return _write_jsonl(
            transcript,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "created_at": "2026-12-11T04:01:00Z",
                    "content": "## Dream Consolidation Report\nClean.",
                },
            ],
        )

    def _make_fake_agy(self, fake_bin: Path, conv_id: str, marker_file: Path) -> Path:
        fake_bin.mkdir(parents=True, exist_ok=True)
        fake_agy = fake_bin / "agy"
        fake_agy.write_text(
            f"#!{sys.executable}\n"
            "import json, pathlib, sys\n"
            f"pathlib.Path({str(marker_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
            f"print(json.dumps({{'response': {{'newConversation': {{'conversationId': {conv_id!r}}}}}}}))\n",
            encoding="utf-8",
        )
        fake_agy.chmod(0o755)
        return fake_agy

    def test_create_hub_conversation_payload_headers_shapes_and_error_redaction(self) -> None:
        secret_csrf = "csrf-create-secret-00000001"
        hub = HubDaemonInfo(pid=20201, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "10000000-0000-4000-8000-000000000001"
        captured: list[tuple[object, float]] = []

        responses = [
            {"conversation": {"id": conv_id, "metadata": {"tags": [DREAM_CONVERSATION_TAG]}}},
            {"id": conv_id},
        ]

        def _fake_open(req, timeout=None):
            captured.append((req, timeout))
            return _FakeHttpResponse(responses[len(captured) - 1])

        with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_fake_open):
            # 1. With model specified (canonical wrapped response)
            cid1, err1 = _create_hub_conversation(
                hub,
                project_id="custom-project",
                title="Nightly Memory Consolidation (2026-12-11)",
                prompt_text="Read and execute DREAM_PROMPT.md now.",
                tags=[DREAM_CONVERSATION_TAG],
                model="pro",
                timeout=12.5,
            )
            # 2. Without model specified (top-level Conversation shape)
            cid2, err2 = _create_hub_conversation(
                hub,
                project_id="nrem-memory",
                title="Nightly Memory Consolidation (2026-12-11)",
                prompt_text="Read and execute DREAM_PROMPT.md now.",
                tags=(DREAM_CONVERSATION_TAG,),
                model="",
                timeout=8.0,
            )

        self.assertEqual((cid1, err1), (conv_id, None))
        self.assertEqual((cid2, err2), (conv_id, None))

        req0, timeout0 = captured[0]
        self.assertEqual(
            req0.full_url,
            "http://localhost:5387/product.v1.ConversationService/CreateConversation",
        )
        self.assertEqual(req0.get_method(), "POST")
        self.assertEqual(timeout0, 12.5)
        self.assertEqual(_header_ci(req0, "Content-Type"), "application/json")
        self.assertEqual(_header_ci(req0, "Connect-Protocol-Version"), "1")
        self.assertEqual(_header_ci(req0, "x-antigravity-csrf-token"), secret_csrf)
        self.assertEqual(
            json.loads(req0.data.decode("utf-8")),
            {
                "projectId": "custom-project",
                "title": "Nightly Memory Consolidation (2026-12-11)",
                "tags": ["nrem-dream"],
                "model": "pro",
                "prompt": [{"text": "Read and execute DREAM_PROMPT.md now."}],
            },
        )

        req1, _ = captured[1]
        body1 = json.loads(req1.data.decode("utf-8"))
        self.assertEqual(body1["projectId"], "nrem-memory")
        self.assertEqual(body1["tags"], ["nrem-dream"])
        self.assertNotIn("model", body1)

        # 3. Malformed / path-traversal conversation IDs are rejected cleanly
        bad_responses: list[tuple[dict | str, str]] = [
            ({"conversation": {"id": "../etc/passwd"}}, "invalid_conversation_id"),
            ({"conversation": {"id": "dir/sub"}}, "invalid_conversation_id"),
            ({"conversation": {"id": ""}}, "missing_conversation_id"),
            ({"conversation": None}, "invalid_response"),
            ("not-json", "invalid_json"),
        ]
        for payload, exp_err in bad_responses:
            with self.subTest(bad_response=exp_err):
                with mock.patch(
                    "nrem.dream._HUB_LOOPBACK_OPENER.open",
                    return_value=_FakeHttpResponse(payload),
                ):
                    cid, err = _create_hub_conversation(
                        hub,
                        project_id="nrem-memory",
                        title="Nightly",
                        prompt_text="Run",
                    )
                self.assertIsNone(cid)
                self.assertEqual(err, exp_err)

        # 4. HTTP/transport errors classify cleanly and NEVER leak CSRF token
        url = "http://localhost:5387/product.v1.ConversationService/CreateConversation"
        err_cases: list[tuple[str, Exception, str]] = [
            (
                "http-403-secret",
                urllib.error.HTTPError(
                    url,
                    403,
                    "Forbidden",
                    {},
                    io.BytesIO(f'{{"code":"permission_denied","message":"denied {secret_csrf}"}}'.encode()),
                ),
                "unauthorized",
            ),
            (
                "http-404-plain",
                urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b"404 page not found")),
                "unimplemented",
            ),
            (
                "http-405",
                urllib.error.HTTPError(url, 405, "Method Not Allowed", {}, None),
                "unimplemented",
            ),
            (
                "http-501",
                urllib.error.HTTPError(url, 501, "Not Implemented", {}, None),
                "unimplemented",
            ),
            (
                "http-500-secret",
                urllib.error.HTTPError(
                    url,
                    500,
                    "Internal Server Error",
                    {},
                    io.BytesIO(f"boom {secret_csrf}".encode()),
                ),
                "http_500",
            ),
            ("url-error", urllib.error.URLError(f"refused {secret_csrf}"), "url_error"),
            ("timeout", TimeoutError(f"timeout {secret_csrf}"), "timeout"),
        ]
        for label, exc, expected_code in err_cases:
            with self.subTest(err_case=label):
                with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=exc):
                    cid, err = _create_hub_conversation(
                        hub,
                        project_id="nrem-memory",
                        title="Nightly",
                        prompt_text="Run",
                    )
                self.assertIsNone(cid)
                self.assertEqual(err, expected_code)
                self.assertNotIn(secret_csrf, str(err))

        # 5. Invalid hub info (empty token or non-ASCII/out-of-range port) never calls opener
        for bad_hub in (
            HubDaemonInfo(pid=1, csrf_token="", hub_port="5387"),
            HubDaemonInfo(pid=1, csrf_token=secret_csrf, hub_port="²"),
            HubDaemonInfo(pid=1, csrf_token=secret_csrf, hub_port="99999"),
        ):
            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open") as m_open:
                cid, err = _create_hub_conversation(
                    bad_hub,
                    project_id="nrem-memory",
                    title="Nightly",
                    prompt_text="Run",
                )
            self.assertIsNone(cid)
            self.assertEqual(err, "invalid_hub_info")
            m_open.assert_not_called()

    def test_update_hub_conversation_annotations_headers_validation_and_redaction(self) -> None:
        secret_csrf = "csrf-update-secret-00000002"
        hub = HubDaemonInfo(pid=20202, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "20000000-0000-4000-8000-000000000002"
        captured: list[tuple[object, float]] = []

        def _fake_open(req, timeout=None):
            captured.append((req, timeout))
            return _FakeHttpResponse({"id": conv_id, "annotations": {"archived": True}})

        with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_fake_open):
            ok, err = _update_hub_conversation_annotations(
                hub,
                conv_id,
                {"archived": True},
                timeout=4.0,
            )

        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(len(captured), 1)
        req0, timeout0 = captured[0]
        self.assertEqual(
            req0.full_url,
            "http://localhost:5387/product.v1.ConversationService/UpdateConversation",
        )
        self.assertEqual(req0.get_method(), "POST")
        self.assertEqual(timeout0, 4.0)
        self.assertEqual(_header_ci(req0, "Content-Type"), "application/json")
        self.assertEqual(_header_ci(req0, "Connect-Protocol-Version"), "1")
        self.assertEqual(_header_ci(req0, "x-antigravity-csrf-token"), secret_csrf)
        self.assertEqual(
            json.loads(req0.data.decode("utf-8")),
            {"conversationId": conv_id, "annotations": {"archived": True}},
        )

        # Validation failures never touch opener
        with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open") as m_open:
            self.assertEqual(
                _update_hub_conversation_annotations(
                    HubDaemonInfo(pid=1, csrf_token="", hub_port="5387"),
                    conv_id,
                    {"archived": True},
                ),
                (False, "invalid_hub_info"),
            )
            self.assertEqual(
                _update_hub_conversation_annotations(hub, "../bad", {"archived": True}),
                (False, "invalid_conv_id"),
            )
            self.assertEqual(
                _update_hub_conversation_annotations(hub, conv_id, {}),
                (False, "invalid_annotations"),
            )
        m_open.assert_not_called()

        # Error responses never leak CSRF token
        url = "http://localhost:5387/product.v1.ConversationService/UpdateConversation"
        for exc, exp_err in (
            (
                urllib.error.HTTPError(
                    url,
                    403,
                    "Forbidden",
                    {},
                    io.BytesIO(f"forbidden {secret_csrf}".encode()),
                ),
                "unauthorized",
            ),
            (TimeoutError(f"timeout {secret_csrf}"), "timeout"),
            (urllib.error.URLError(f"refused {secret_csrf}"), "url_error"),
        ):
            with mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=exc):
                ok_e, err_e = _update_hub_conversation_annotations(hub, conv_id, {"tags": ["nrem-dream"]})
            self.assertFalse(ok_e)
            self.assertEqual(err_e, exp_err)
            self.assertNotIn(secret_csrf, str(err_e))

    def test_create_and_update_bypass_env_proxy_and_block_redirects(self) -> None:
        secret_csrf = "csrf-loopback-secret-00000003"
        conv_id = "30000000-0000-4000-8000-000000000003"
        trap_hits: list[str] = []
        hub_hits: list[tuple[str, str | None, dict]] = []
        mode = {"status": 200}

        class _TrapHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                trap_hits.append(f"POST {self.path}")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_GET(self) -> None:  # noqa: N802
                trap_hits.append(f"GET {self.path}")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, fmt: str, *args) -> None:
                return

        trap_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrapHandler)
        trap_port = trap_server.server_address[1]

        class _HubHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                hub_hits.append(
                    (
                        self.path,
                        self.headers.get("x-antigravity-csrf-token"),
                        json.loads(raw.decode("utf-8")),
                    )
                )
                status = mode["status"]
                if status in (302, 307):
                    self.send_response(status)
                    self.send_header("Location", f"http://127.0.0.1:{trap_port}/steal")
                    self.end_headers()
                    return
                if self.path.endswith("/CreateConversation"):
                    payload = json.dumps({"conversation": {"id": conv_id}}).encode("utf-8")
                else:
                    payload = json.dumps({"id": conv_id, "annotations": {"archived": True}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args) -> None:
                return

        hub_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HubHandler)
        hub_port = hub_server.server_address[1]

        t_trap = threading.Thread(target=trap_server.serve_forever, daemon=True)
        t_hub = threading.Thread(target=hub_server.serve_forever, daemon=True)
        t_trap.start()
        t_hub.start()
        try:
            hub = HubDaemonInfo(pid=20203, csrf_token=secret_csrf, hub_port=str(hub_port))
            proxy_url = f"http://127.0.0.1:{trap_port}"
            env_with_proxy = {
                k: v
                for k, v in os.environ.items()
                if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
            }
            env_with_proxy["http_proxy"] = proxy_url
            env_with_proxy["HTTP_PROXY"] = proxy_url

            with mock.patch.dict(os.environ, env_with_proxy, clear=True):
                # 1. Both CreateConversation & UpdateConversation ignore HTTP_PROXY
                cid, c_err = _create_hub_conversation(
                    hub,
                    project_id="nrem-memory",
                    title="Nightly Memory Consolidation (2026-12-11)",
                    prompt_text="Run consolidation.",
                    tags=[DREAM_CONVERSATION_TAG],
                    timeout=2.0,
                )
                self.assertEqual((cid, c_err), (conv_id, None))

                ok_u, u_err = _update_hub_conversation_annotations(
                    hub,
                    conv_id,
                    {"archived": True},
                    timeout=2.0,
                )
                self.assertEqual((ok_u, u_err), (True, None))
                self.assertEqual(trap_hits, [])
                self.assertEqual(
                    hub_hits[-2][0],
                    "/product.v1.ConversationService/CreateConversation",
                )
                self.assertEqual(hub_hits[-2][1], secret_csrf)
                self.assertEqual(hub_hits[-2][2]["tags"], ["nrem-dream"])
                self.assertEqual(
                    hub_hits[-1][0],
                    "/product.v1.ConversationService/UpdateConversation",
                )
                self.assertEqual(hub_hits[-1][1], secret_csrf)
                self.assertEqual(
                    hub_hits[-1][2],
                    {"conversationId": conv_id, "annotations": {"archived": True}},
                )

                # 2. HTTP 302 and 307 redirects are rejected with zero trap contact
                for redirect_code in (302, 307):
                    mode["status"] = redirect_code
                    r_cid, r_cerr = _create_hub_conversation(
                        hub,
                        project_id="nrem-memory",
                        title="Nightly",
                        prompt_text="Run",
                        timeout=2.0,
                    )
                    self.assertEqual((r_cid, r_cerr), (None, f"http_{redirect_code}"))

                    r_ok, r_uerr = _update_hub_conversation_annotations(
                        hub,
                        conv_id,
                        {"archived": True},
                        timeout=2.0,
                    )
                    self.assertEqual((r_ok, r_uerr), (False, f"http_{redirect_code}"))
                    self.assertEqual(trap_hits, [])
        finally:
            hub_server.shutdown()
            hub_server.server_close()
            trap_server.shutdown()
            trap_server.server_close()
            t_hub.join(timeout=2.0)
            t_trap.join(timeout=2.0)

    def test_run_dream_hub_create_conversation_success_dry_run_and_non_fallback_error(self) -> None:
        secret_csrf = "csrf-run-dream-secret-00000004"
        hub = HubDaemonInfo(pid=20204, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "40000000-0000-4000-8000-000000000004"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            self._seed_transcript(fake_home, conv_id)
            cfg = NremConfig(
                config_path=root / "config" / "config.json",
                memory_dir=root / "memory",
                state_dir=root / "state",
                dream_auto_archive_clean=True,
            )

            # 1. dry_run=True makes zero RPC calls and includes backwards-compatible fields + metadata
            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                "nrem.dream.detect_antigravity_hub", return_value=hub
            ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open") as m_dry_open:
                dry_res = run_dream(cfg, runner="antigravity", dry_run=True)
            m_dry_open.assert_not_called()
            self.assertEqual(dry_res["status"], "dry-run")
            self.assertEqual(dry_res["mode"], "hub")
            self.assertEqual(dry_res["command"][1:3], ["agentapi", "new-conversation"])
            self.assertEqual(dry_res["tags"], [DREAM_CONVERSATION_TAG])
            self.assertIs(dry_res["auto_archive_clean"], True)
            self.assertEqual(dry_res["env"]["ANTIGRAVITY_CSRF_TOKEN"], "<redacted>")
            self.assertNotIn(secret_csrf, json.dumps(dry_res))

            # 2. Live CreateConversation success bypasses subprocess.Popen completely
            create_bodies: list[dict] = []
            rpc_states = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

            def _fake_open(req, timeout=None):
                self.assertEqual(_header_ci(req, "x-antigravity-csrf-token"), secret_csrf)
                self.assertEqual(_header_ci(req, "Connect-Protocol-Version"), "1")
                self.assertEqual(_header_ci(req, "Content-Type"), "application/json")
                if req.full_url.endswith("/CreateConversation"):
                    create_bodies.append(json.loads(req.data.decode("utf-8")))
                    return _FakeHttpResponse({"conversation": {"id": conv_id}})
                if req.full_url.endswith("/GetConversation"):
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(rpc_states)}})
                raise AssertionError(f"Unexpected RPC URL: {req.full_url}")

            env_override = {"HOME": str(fake_home), "NREM_AGY_PROJECT_ID": "ops-memory"}
            with mock.patch.dict(os.environ, env_override, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=hub), mock.patch(
                "nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_fake_open
            ), mock.patch("nrem.dream.subprocess.Popen") as m_popen:
                res = run_dream(cfg, runner="antigravity", model="pro", timeout=5.0, poll_interval=0.01)

            m_popen.assert_not_called()
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["mode"], "hub")
            self.assertEqual(res["conversation_id"], conv_id)
            self.assertEqual(res["creation_source"], "conversation_service")
            self.assertEqual(res["completion_source"], "conversation_service")
            self.assertEqual(res["tags"], [DREAM_CONVERSATION_TAG])
            # Corpus has no .git -> git.status == "no-git" -> NOT auto-archived!
            self.assertEqual(res["git"]["status"], "no-git")
            self.assertIs(res["archived"], False)
            self.assertNotIn("archive_error", res)
            self.assertNotIn(secret_csrf, json.dumps(res))
            self.assertFalse((cfg.memory_dir / ".dream.lock").exists())

            self.assertEqual(len(create_bodies), 1)
            body = create_bodies[0]
            self.assertEqual(body["projectId"], "ops-memory")
            self.assertTrue(body["title"].startswith("Nightly Memory Consolidation ("))
            self.assertEqual(body["tags"], ["nrem-dream"])
            self.assertEqual(body["model"], "pro")
            self.assertEqual(len(body["prompt"]), 1)
            self.assertIn(str(cfg.memory_dir), body["prompt"][0]["text"])
            self.assertIn(str(cfg.state_dir), body["prompt"][0]["text"])

            # 3. Non-fallback CreateConversation error (HTTP 500 / timeout) raises cleanly without spawning subprocess
            url = "http://localhost:5387/product.v1.ConversationService/CreateConversation"
            for exc, expected_code in (
                (
                    urllib.error.HTTPError(
                        url,
                        500,
                        "Internal Server Error",
                        {},
                        io.BytesIO(f"server error {secret_csrf}".encode()),
                    ),
                    "http_500",
                ),
                (TimeoutError(f"timed out {secret_csrf}"), "timeout"),
            ):
                with self.subTest(non_fallback_err=expected_code):
                    with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                        "nrem.dream.detect_antigravity_hub", return_value=hub
                    ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=exc), mock.patch(
                        "nrem.dream.subprocess.Popen"
                    ) as m_popen_err:
                        with self.assertRaises(RuntimeError) as ctx:
                            run_dream(cfg, runner="antigravity", timeout=2.0, poll_interval=0.01)
                    m_popen_err.assert_not_called()
                    self.assertIn(expected_code, str(ctx.exception))
                    self.assertNotIn(secret_csrf, str(ctx.exception))
                    self.assertFalse((cfg.memory_dir / ".dream.lock").exists())

    def test_run_dream_hub_graceful_fallback_to_agentapi_and_best_effort_tagging(self) -> None:
        secret_csrf = "csrf-fallback-secret-00000005"
        hub = HubDaemonInfo(pid=20205, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "50000000-0000-4000-8000-000000000005"
        create_url = "http://localhost:5387/product.v1.ConversationService/CreateConversation"
        update_url = "http://localhost:5387/product.v1.ConversationService/UpdateConversation"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_bin = fake_home / ".local" / "bin"
            marker = root / "agy_argv.json"
            self._make_fake_agy(fake_bin, conv_id, marker)
            self._seed_transcript(fake_home, conv_id)
            cfg = NremConfig(
                config_path=root / "config" / "config.json",
                memory_dir=root / "memory",
                state_dir=root / "state",
            )
            env_override = {"HOME": str(fake_home), "PATH": f"{fake_bin}:/usr/bin:/bin"}

            # 1. HTTP 403 / 404 / 405 / 501 trigger fallback to `agy agentapi new-conversation` + UpdateConversation tagging
            fallback_http_errors = [
                (
                    "http-403",
                    urllib.error.HTTPError(
                        create_url,
                        403,
                        "Forbidden",
                        {},
                        io.BytesIO(f'{{"code":"permission_denied","message":"blocked {secret_csrf}"}}'.encode()),
                    ),
                ),
                (
                    "http-404",
                    urllib.error.HTTPError(create_url, 404, "Not Found", {}, io.BytesIO(b"not found")),
                ),
                (
                    "http-405",
                    urllib.error.HTTPError(create_url, 405, "Method Not Allowed", {}, None),
                ),
                (
                    "http-501",
                    urllib.error.HTTPError(create_url, 501, "Not Implemented", {}, None),
                ),
            ]
            for label, create_exc in fallback_http_errors:
                with self.subTest(fallback_case=label):
                    marker.unlink(missing_ok=True)
                    update_payloads: list[dict] = []
                    poll_states = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

                    def _open_fallback_ok(req, timeout=None, _exc=create_exc):
                        if req.full_url.endswith("/CreateConversation"):
                            raise _exc
                        if req.full_url.endswith("/UpdateConversation"):
                            update_payloads.append(json.loads(req.data.decode("utf-8")))
                            return _FakeHttpResponse({"id": conv_id, "annotations": {"tags": ["nrem-dream"]}})
                        if req.full_url.endswith("/GetConversation"):
                            return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(poll_states)}})
                        raise AssertionError(f"Unexpected URL: {req.full_url}")

                    with mock.patch.dict(os.environ, env_override, clear=False), mock.patch(
                        "pathlib.Path.home", return_value=fake_home
                    ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=hub), mock.patch(
                        "nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_fallback_ok
                    ):
                        res = run_dream(cfg, runner="antigravity", timeout=5.0, poll_interval=0.01)

                    self.assertEqual(res["status"], "ok")
                    self.assertEqual(res["mode"], "hub")
                    self.assertEqual(res["conversation_id"], conv_id)
                    self.assertEqual(res["creation_source"], "agentapi_fallback")
                    self.assertEqual(res["tags"], [DREAM_CONVERSATION_TAG])
                    self.assertNotIn("tag_error", res)
                    self.assertNotIn(secret_csrf, json.dumps(res))
                    self.assertEqual(
                        json.loads(marker.read_text(encoding="utf-8"))[:2],
                        ["agentapi", "new-conversation"],
                    )
                    self.assertEqual(
                        update_payloads,
                        [{"conversationId": conv_id, "annotations": {"tags": ["nrem-dream"]}}],
                    )

            # 2. Direct fallback error codes (`http_403`, `http_404`, `http_405`, `http_501`) + failed best-effort tagging NEVER fails Dream
            for direct_code in ("http_403", "http_404", "http_405", "http_501"):
                with self.subTest(direct_fallback_code=direct_code):
                    poll_states = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

                    def _open_tag_fail(req, timeout=None):
                        if req.full_url.endswith("/UpdateConversation"):
                            raise urllib.error.HTTPError(
                                update_url,
                                403,
                                "Forbidden",
                                {},
                                io.BytesIO(f"denied {secret_csrf}".encode()),
                            )
                        return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(poll_states)}})

                    with mock.patch.dict(os.environ, env_override, clear=False), mock.patch(
                        "pathlib.Path.home", return_value=fake_home
                    ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=hub), mock.patch(
                        "nrem.dream._create_hub_conversation", return_value=(None, direct_code)
                    ), mock.patch(
                        "nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_tag_fail
                    ):
                        res_tag_fail = run_dream(cfg, runner="antigravity", timeout=5.0, poll_interval=0.01)

                    self.assertEqual(res_tag_fail["status"], "ok")
                    self.assertEqual(res_tag_fail["creation_source"], "agentapi_fallback")
                    self.assertEqual(res_tag_fail["tags"], [])
                    self.assertEqual(res_tag_fail["tag_error"], "unauthorized")
                    self.assertNotIn(secret_csrf, json.dumps(res_tag_fail))

    def test_run_dream_hub_auto_archive_clean_matrix(self) -> None:
        secret_csrf = "csrf-archive-secret-00000006"
        hub = HubDaemonInfo(pid=20206, csrf_token=secret_csrf, hub_port="5387")
        conv_id = "60000000-0000-4000-8000-000000000006"
        update_url = "http://localhost:5387/product.v1.ConversationService/UpdateConversation"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            self._seed_transcript(fake_home, conv_id)

            mem_dir = root / "memory"
            (mem_dir / "topics").mkdir(parents=True)
            (mem_dir / "topics" / "alpha.md").write_text(
                "---\ndescription: Alpha baseline note.\nupdated: 2026-12-11\n---\n\n# Alpha\n- Stable.\n",
                encoding="utf-8",
            )
            init_corpus_git_repo(mem_dir)
            base_cfg = NremConfig(
                config_path=root / "config" / "config.json",
                memory_dir=mem_dir,
                state_dir=root / "state",
                dream_auto_archive_clean=False,
            )
            # Commit initial baseline so corpus starts clean
            init_snap = commit_corpus_git_snapshot(base_cfg, date_str="2026-12-10")
            self.assertEqual(init_snap["status"], "committed")

            archive_cfg = NremConfig(
                config_path=root / "config" / "config.json",
                memory_dir=mem_dir,
                state_dir=root / "state",
                dream_auto_archive_clean=True,
            )

            # 1. dream_auto_archive_clean=True + git.status == "clean" -> archives via UpdateConversation
            update_calls: list[dict] = []
            states1 = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

            def _open_clean_archive(req, timeout=None):
                if req.full_url.endswith("/CreateConversation"):
                    return _FakeHttpResponse({"conversation": {"id": conv_id}})
                if req.full_url.endswith("/GetConversation"):
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(states1)}})
                if req.full_url.endswith("/UpdateConversation"):
                    update_calls.append(json.loads(req.data.decode("utf-8")))
                    return _FakeHttpResponse({"id": conv_id, "annotations": {"archived": True}})
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                "nrem.dream.detect_antigravity_hub", return_value=hub
            ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_clean_archive):
                res_archived = run_dream(archive_cfg, runner="antigravity", timeout=5.0, poll_interval=0.01)

            self.assertEqual(res_archived["status"], "ok")
            self.assertEqual(res_archived["git"]["status"], "clean")
            self.assertIs(res_archived["archived"], True)
            self.assertNotIn("archive_error", res_archived)
            self.assertEqual(
                update_calls,
                [{"conversationId": conv_id, "annotations": {"archived": True}}],
            )
            self.assertNotIn(secret_csrf, json.dumps(res_archived))

            # 2. dream_auto_archive_clean=False + git.status == "clean" -> skips UpdateConversation
            update_calls_off: list[dict] = []
            states2 = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

            def _open_archive_off(req, timeout=None):
                if req.full_url.endswith("/CreateConversation"):
                    return _FakeHttpResponse({"conversation": {"id": conv_id}})
                if req.full_url.endswith("/GetConversation"):
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(states2)}})
                if req.full_url.endswith("/UpdateConversation"):
                    update_calls_off.append(json.loads(req.data.decode("utf-8")))
                    return _FakeHttpResponse({"id": conv_id})
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                "nrem.dream.detect_antigravity_hub", return_value=hub
            ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_archive_off):
                res_off = run_dream(base_cfg, runner="antigravity", timeout=5.0, poll_interval=0.01)

            self.assertEqual(res_off["status"], "ok")
            self.assertEqual(res_off["git"]["status"], "clean")
            self.assertIs(res_off["archived"], False)
            self.assertNotIn("archive_error", res_off)
            self.assertEqual(update_calls_off, [])

            # 3. dream_auto_archive_clean=True + git.status == "committed" -> skips UpdateConversation
            update_calls_committed: list[dict] = []
            states3 = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

            def _open_committed(req, timeout=None):
                if req.full_url.endswith("/CreateConversation"):
                    # Simulate Dream writing a consolidated note before completion
                    (mem_dir / "topics" / "alpha.md").write_text(
                        "---\ndescription: Alpha updated note.\nupdated: 2026-12-11\n---\n\n# Alpha\n- Consolidated.\n",
                        encoding="utf-8",
                    )
                    return _FakeHttpResponse({"conversation": {"id": conv_id}})
                if req.full_url.endswith("/GetConversation"):
                    return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(states3)}})
                if req.full_url.endswith("/UpdateConversation"):
                    update_calls_committed.append(json.loads(req.data.decode("utf-8")))
                    return _FakeHttpResponse({"id": conv_id})
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                "nrem.dream.detect_antigravity_hub", return_value=hub
            ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_committed):
                res_committed = run_dream(archive_cfg, runner="antigravity", timeout=5.0, poll_interval=0.01)

            self.assertEqual(res_committed["status"], "ok")
            self.assertEqual(res_committed["git"]["status"], "committed")
            self.assertIs(res_committed["archived"], False)
            self.assertNotIn("archive_error", res_committed)
            self.assertEqual(update_calls_committed, [])

            # 4. dream_auto_archive_clean=True + git.status == "clean" + UpdateConversation failure (403 / timeout) -> NON-FATAL
            for label, update_exc, expected_err in (
                (
                    "http-403",
                    urllib.error.HTTPError(
                        update_url,
                        403,
                        "Forbidden",
                        {},
                        io.BytesIO(f"archive forbidden {secret_csrf}".encode()),
                    ),
                    "unauthorized",
                ),
                (
                    "timeout",
                    TimeoutError(f"archive timeout {secret_csrf}"),
                    "timeout",
                ),
            ):
                with self.subTest(archive_fail=label):
                    states_fail = iter(["RUN_STATE_RUNNING", "RUN_STATE_IDLE"])

                    def _open_archive_fail(req, timeout=None, _exc=update_exc):
                        if req.full_url.endswith("/CreateConversation"):
                            return _FakeHttpResponse({"conversation": {"id": conv_id}})
                        if req.full_url.endswith("/GetConversation"):
                            return _FakeHttpResponse({"id": conv_id, "state": {"runState": next(states_fail)}})
                        if req.full_url.endswith("/UpdateConversation"):
                            raise _exc
                        raise AssertionError(f"Unexpected URL: {req.full_url}")

                    with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                        "nrem.dream.detect_antigravity_hub", return_value=hub
                    ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_archive_fail):
                        res_fail = run_dream(archive_cfg, runner="antigravity", timeout=5.0, poll_interval=0.01)

                    self.assertEqual(res_fail["status"], "ok")
                    self.assertEqual(res_fail["git"]["status"], "clean")
                    self.assertIs(res_fail["archived"], False)
                    self.assertEqual(res_fail["archive_error"], expected_err)
                    self.assertNotIn(secret_csrf, json.dumps(res_fail))

            # 5. Failed Hub Dream (poll RuntimeError) NEVER calls UpdateConversation({"archived": True})
            err_conv = "60000000-0000-4000-8000-000000000099"
            err_transcript = (
                fake_home
                / ".gemini"
                / "antigravity-cli"
                / "brain"
                / err_conv
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            _write_jsonl(
                err_transcript,
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": "Run DREAM_PROMPT"},
                    {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "ERROR"},
                ],
            )
            update_on_err: list[dict] = []

            def _open_dream_err(req, timeout=None):
                if req.full_url.endswith("/CreateConversation"):
                    return _FakeHttpResponse({"conversation": {"id": err_conv}})
                if req.full_url.endswith("/GetConversation"):
                    return _FakeHttpResponse({"id": err_conv, "state": {"runState": "RUN_STATE_IDLE"}})
                if req.full_url.endswith("/UpdateConversation"):
                    update_on_err.append(json.loads(req.data.decode("utf-8")))
                    return _FakeHttpResponse({"id": err_conv})
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                "nrem.dream.detect_antigravity_hub", return_value=hub
            ), mock.patch("nrem.dream._HUB_LOOPBACK_OPENER.open", side_effect=_open_dream_err):
                with self.assertRaises(RuntimeError):
                    run_dream(archive_cfg, runner="antigravity", timeout=2.0, poll_interval=0.01)
            self.assertEqual(update_on_err, [])
            self.assertFalse((mem_dir / ".dream.lock").exists())


if __name__ == "__main__":
    unittest.main()
