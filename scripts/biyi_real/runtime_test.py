import time
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import call

import numpy as np
import pytest

from scripts.biyi_real import run_pi05_real
from scripts.biyi_real import runtime
from scripts.biyi_real.run_pi05_real import _device_health
from scripts.biyi_real.run_pi05_real import _enable_streaming

ENABLE_NS = 12_000_000_000


@pytest.fixture
def startup(monkeypatch):
    monkeypatch.setattr(run_pi05_real, "time", SimpleNamespace(monotonic_ns=lambda: ENABLE_NS))
    feedback = SimpleNamespace(valid=True, q_rad=np.arange(6) / 10, received_monotonic_ns=ENABLE_NS, controller_error=0)
    devices = Mock()
    devices.arm.enabled = False
    devices.arm.sender_alive = True
    devices.arm.joint_state.return_value = feedback
    return devices, feedback


@pytest.mark.parametrize("age_ns", [0, 200_000_000])
def test_enable_publishes_measured_hold_before_sender_can_run(startup, age_ns):
    devices, feedback = startup
    feedback.received_monotonic_ns -= age_ns
    _enable_streaming(devices.arm, devices.hand, None)

    target = devices.arm.send_joint_target.call_args.args[0]
    np.testing.assert_array_equal(target, feedback.q_rad)
    assert not np.shares_memory(target, feedback.q_rad)
    assert devices.mock_calls == [
        call.arm.joint_state(),
        call.arm.send_joint_target(target, command_bundle_id=-1),
        call.hand.set_enabled(True),
        call.arm.set_enabled(True),
    ]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("valid", False, "feedback invalid"),
        ("received_monotonic_ns", ENABLE_NS - 200_000_001, "feedback stale"),
        ("received_monotonic_ns", ENABLE_NS + 1, "feedback stale"),
        ("q_rad", np.full(6, np.nan), "feedback not finite"),
        ("q_rad", np.zeros(5), "feedback not finite"),
        ("controller_error", 1, "controller error"),
        ("sender_alive", False, "sender thread down"),
        ("enabled", True, "already enabled"),
    ],
)
def test_enable_refuses_unhealthy_arm_before_publishing(startup, field, value, reason):
    devices, feedback = startup
    setattr(devices.arm if field in {"enabled", "sender_alive"} else feedback, field, value)

    with pytest.raises(RuntimeError, match=reason):
        _enable_streaming(devices.arm, devices.hand, devices.dagger)
    assert devices.mock_calls == [call.arm.joint_state()]


def test_enable_never_falls_back_to_startup_pose_without_feedback(startup):
    devices, _ = startup
    devices.arm.joint_state.return_value = None
    with pytest.raises(RuntimeError, match="feedback invalid"):
        _enable_streaming(devices.arm, devices.hand, None)
    assert devices.mock_calls == [call.arm.joint_state()]


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize(
    ("age_ns", "accepted"),
    [(-1, False), (136_600_000, True), (200_000_000, True), (200_000_001, False), (5_000_000_000, False)],
)
def test_device_health_checks_original_arm_sample_within_200_ms(startup, age_ns, accepted, cached):
    devices, feedback = startup
    devices.arm.enabled = True
    devices.arm.offline_simulation = False
    # A newer sample in the backend cannot make a stale observation valid.
    recorded = SimpleNamespace(**vars(feedback)) if cached else feedback
    recorded.received_monotonic_ns -= age_ns
    options = {"arm_feedback": recorded} if cached else {}
    health = _device_health(devices.arm, SimpleNamespace(offline_simulation=True), lambda: ENABLE_NS, **options)
    assert health["healthy"] is accepted
    assert health["arm"]["feedback_received_ns"] == recorded.received_monotonic_ns
    assert devices.arm.joint_state.call_count == (0 if cached else 1)
    if not accepted:
        assert health["reason"] == "arm: RM65 feedback stale"


@pytest.mark.parametrize("report_delay_ns", [None, 30_000_000])
def test_g7_sender_timeout_starts_at_enable_and_tracks_actual_sends(startup, tmp_path, monkeypatch, report_delay_ns):
    pytest.importorskip("sg100_teleop")
    from scripts.biyi_real import g7_dagger

    devices, feedback = startup
    now = 0
    monkeypatch.setattr(g7_dagger, "time", SimpleNamespace(monotonic_ns=lambda: now))
    runner = g7_dagger.LiveDaggerRunner(
        tmp_path,
        source=SimpleNamespace(poll=lambda: None),
        controller=object(),
        home_arm=feedback.q_rad,
        hand_sdk_user=np.zeros(11),
        sdk_user_range_rad=None,
        mode="5",
    )
    # A slow inference and operator wait elapse with the arm disabled.
    now = ENABLE_NS
    _enable_streaming(devices.arm, devices.hand, runner)
    policy = np.zeros(17)
    observation = {
        "state": policy,
        "_offline_device_health": {"healthy": True, "arm": {"feedback_received_ns": now}},
    }
    ack = SimpleNamespace(effective_checkpoint_qcmd_rad=policy[6:])
    assert runner.last_report_ns is None
    assert runner.select(now, policy, observation) is policy
    runner.committed(ack, policy[:6], tick=0, arm_publish_stamp=now)
    if report_delay_ns is not None:
        now += report_delay_ns
        runner.record_arm_events([SimpleNamespace(sent_monotonic_ns=now)])
        assert runner.last_report_ns == now

    now += g7_dagger.SEND_REPORT_MAX_AGE_NS
    assert runner.select(now, policy, observation) is policy
    runner.committed(ack, policy[:6], tick=1, arm_publish_stamp=now)
    with pytest.raises(RuntimeError, match="arm sender silent"):
        runner.select(now + 1, policy, observation)


def make_chunk(offset: float = 0.0) -> np.ndarray:
    values = np.arange(
        runtime.ACTION_HORIZON * runtime.ACTION_DIM,
        dtype=np.float64,
    ).reshape(runtime.ACTION_HORIZON, runtime.ACTION_DIM)
    return values + offset


def test_split_action_preserves_absolute_radian_values():
    action = np.linspace(-2.0, 2.0, runtime.ACTION_DIM)

    arm, hand = runtime.split_action(action)

    np.testing.assert_array_equal(arm, action[:6])
    np.testing.assert_array_equal(hand, action[6:])
    assert arm.shape == (6,)
    assert hand.shape == (11,)


def test_async_response_discards_rows_consumed_since_observation():
    initial = make_chunk()
    response = make_chunk(10_000.0)
    buffer = runtime.ActionChunkBuffer()
    buffer.install_initial(initial)

    for row in range(8):
        np.testing.assert_array_equal(buffer.next_action(), initial[row])
    request_tick = buffer.executed_total
    prefix = buffer.remaining
    np.testing.assert_array_equal(prefix, initial[8:])

    for row in range(8, 13):
        np.testing.assert_array_equal(buffer.next_action(), initial[row])
    actual_delay = buffer.install_response(response, request_tick=request_tick)

    assert actual_delay == 5
    np.testing.assert_array_equal(buffer.next_action(), response[5])


def test_short_delay_aligned_chunk_requests_again_before_it_drains():
    buffer = runtime.ActionChunkBuffer()
    buffer.install_initial(make_chunk())
    for _ in range(8):
        buffer.next_action()
    request_tick = buffer.executed_total
    for _ in range(43):
        buffer.next_action()

    buffer.install_response(make_chunk(10_000.0), request_tick=request_tick)

    assert len(buffer.remaining) == 7
    assert buffer.request_due(open_loop_horizon=8)


def test_rtc_request_uses_unexecuted_17d_tail_and_bounded_delay():
    base = {"state": np.zeros(17)}
    prefix = make_chunk()[8:]

    request = runtime.add_rtc_request(
        base,
        action_prefix=prefix,
        inference_delay=9,
    )

    assert request["rtc"]["action_prefix"].shape == (42, 17)
    assert request["rtc"]["inference_delay"] == 9
    assert request["rtc"]["prefix_horizon"] == 42
    assert "rtc" not in base


def test_latency_estimator_rounds_up_to_control_ticks_and_caps_to_prefix():
    estimator = runtime.LatencyEstimator(30.0)
    estimator.observe(0.201)

    assert estimator.predicted_ticks(maximum=50) == 7
    assert estimator.predicted_ticks(maximum=4) == 4


def test_chunk_exhaustion_holds_last_absolute_target_without_modification():
    chunk = make_chunk()
    buffer = runtime.ActionChunkBuffer()
    buffer.install_initial(chunk)
    for _ in range(runtime.ACTION_HORIZON):
        buffer.next_action()

    held = buffer.next_action()

    np.testing.assert_array_equal(held, chunk[-1])
    assert buffer.hold_count == 1


@pytest.mark.parametrize(
    "metadata",
    [
        {"action_horizon": 49, "physical_action_dim": 17},
        {"action_horizon": 50, "physical_action_dim": 16},
        {"observation_contract": "other"},
    ],
)
def test_server_metadata_rejects_non_biyivla_contract(metadata):
    with pytest.raises(ValueError, match="must be|Unexpected"):
        run_pi05_real.validate_server_metadata(metadata)


class FakeClient:
    def get_server_metadata(self):
        return {"rtc": True, "action_horizon": 50, "physical_action_dim": 17}

    def infer(self, observation):
        time.sleep(0.001)
        return {"actions": make_chunk(), "echo": observation["prompt"]}


def test_policy_worker_owns_sync_client_and_returns_valid_chunk():
    worker = runtime.AsyncPolicyWorker(FakeClient)
    worker.start()
    assert worker.wait_ready(timeout_s=1.0)["rtc"] is True
    request = worker.submit({"prompt": "move"}, request_tick=12)

    result = worker.wait_result(timeout_s=1.0)

    assert result.request == request
    assert result.response["echo"] == "move"
    np.testing.assert_array_equal(runtime.result_actions(result), make_chunk())
    worker.close()


def test_invalid_policy_actions_are_not_clipped_or_silently_accepted():
    with pytest.raises(ValueError, match="NaN"):
        runtime.validate_action_chunk(np.full((50, 17), np.nan))
    with pytest.raises(ValueError, match="shape"):
        runtime.validate_action_chunk(np.zeros((50, 16)))
