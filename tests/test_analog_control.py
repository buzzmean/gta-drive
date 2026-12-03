from threading import Event, Lock
from unittest.mock import Mock

import pytest

from src.control import Control, BrakeGuard, Sample, drive_decision
from src.game_input import XboxController, open_gamepad


def pad_clock():
    now = [0.]
    return XboxController(Mock(), clock=lambda: now[0]), now


def test_axes_ramp_by_time_and_steer_crosses_zero_without_jump():
    pad, now = pad_clock()
    previous = pad.axes
    for i in range(1, 101):
        now[0] = i*.008
        values = pad.drive(.6, 0, 0, -.7 if i <= 50 else .7)
        assert 0 <= values[0]-previous[0] <= .6*.008+1e-9
        assert abs(values[2]-previous[2]) <= 1.2*.008+1e-9
        assert values[1] == 0
        previous = values
    assert previous[0] == pytest.approx(.48)


def test_long_tick_does_not_jump_to_full_axis():
    pad, now = pad_clock()
    now[0] = 10
    gas, brake, steer = pad.drive(1, 0, 0, 1)
    assert gas <= .6*.032 and steer <= 1.2*.032 and brake == 0


def test_braking_revokes_gas_and_lt_veto_is_immediate():
    pad, now = pad_clock()
    pad.write(.5, 0, .3)
    now[0] = .008
    gas, brake, _ = pad.drive(0, .8, 0, .3)
    assert gas == 0 and 0 < brake <= .016
    now[0] += .008
    assert pad.drive(0, 0, 0, .3)[1] == 0
    with pytest.raises(ValueError):
        pad.drive(.2, .2, 0, 0)


@pytest.mark.parametrize("reason", ["navigate", "join_road", "uturn_forward", "exit_forward"])
def test_analog_has_no_pwm_off_phase(reason):
    for i in range(60):
        now = 1+i*.008
        sample = Sample(now, 10, now, 12, .4, .4, reason, taxi_state="DRIVE_TO_PICKUP")
        keys, reason = drive_decision(sample, now, 1, analog=True)
        assert keys == {"w", "d"}
        assert reason.endswith("/throttle")


def test_required_analog_fails_instead_of_silent_keyboard_fallback():
    with pytest.raises(RuntimeError, match="No keyboard fallback"):
        open_gamepad(Mock(side_effect=RuntimeError("BUS_NOT_FOUND")), required=True)


def test_reverse_starts_softly_without_inheriting_full_brake():
    pad, now = pad_clock()
    pad.drive(0, 1, 0, -.5, immediate=True)
    now[0] = .008
    gas, reverse, steer = pad.drive(0, 0, .32, .5)
    assert gas == 0 and 0 < reverse <= .016
    assert -.5 < steer < 0
    now[0] += .008
    assert pad.drive(0, 0, 0, .5)[1] == 0


@pytest.mark.parametrize("reason", ["frame_timeout", "ocr_timeout", "camera_align", "pedestrian", "window_lost"])
@pytest.mark.parametrize("backend", ["gamepad", "keyboard_smooth"])
def test_stop_bypasses_ramp_and_resets_real_axes(reason, backend):
    ctl = Control.__new__(Control)
    ctl.gamepad, now = pad_clock()
    if backend == "keyboard_smooth":
        from src.game_input import SmoothKeyboardController
        ctl.gamepad = SmoothKeyboardController(Mock(), clock=lambda: now[0])
    ctl.gamepad.write(.6, 0, .5)
    if backend == "keyboard_smooth":
        for i in range(1, 10):
            now[0] = i*.008
            ctl.gamepad.write(.6, 0, .5)
            if ctl.gamepad.pad.held:
                break
        assert ctl.gamepad.pad.held
    ctl.device = Mock()
    ctl.held = {"w", "d"}
    ctl.active, ctl.emergency, ctl.done = True, False, Event()
    ctl.sample = Sample(0, 0, 0, 0, 0, None, reason)
    ctl.output_reason = reason
    ctl.brake_guard, ctl.brake_reading = BrakeGuard(), 0
    ctl.apply(set())
    assert ctl.gamepad.axes == (0., 0., 0.)
    if backend == "keyboard_smooth":
        assert not ctl.gamepad.pad.held


def test_disconnect_stops_session_and_does_not_press_keyboard():
    ctl = Control.__new__(Control)
    ctl.gamepad = Mock()
    ctl.gamepad.drive.side_effect = RuntimeError("device lost")
    ctl.device, ctl.done = Mock(), Event()
    ctl.held = set()
    ctl.active, ctl.emergency = True, False
    ctl.sample = Sample(0, 10, 0, 20, .4, .4, "navigate")
    ctl.output_reason = "navigate"
    ctl.brake_guard = BrakeGuard()
    ctl.apply({"w", "d"})
    assert ctl.done.is_set() and not ctl.active
    assert ctl.pause_reason == "input_backend_lost"
    ctl.device.send.assert_not_called()


@pytest.mark.parametrize("duty", [.08, .25, .65])
def test_smooth_keyboard_delivers_bounded_taps_at_requested_duty(duty):
    from src.game_input import KeyboardAxes
    now = [0.]
    device = Mock()
    transport = KeyboardAxes(device, clock=lambda: now[0])
    transport.right_trigger_float(value_float=duty)
    down_time, run, longest = 0., 0., 0.
    for i in range(1, 1251):
        now[0] = i*.008
        transport.update()
        if "w" in transport.held:
            down_time += .008
            run += .008
            longest = max(longest, run)
        else:
            run = 0.
    assert down_time/10 == pytest.approx(duty, abs=.015)
    assert longest <= .080
    assert any(call.args == ("w", True) for call in device.send.call_args_list)
    transport.reset()
    assert not transport.held
    now[0] += 10
    transport.update()
    assert not transport.held  # no delayed catch-up burst


def test_smooth_keyboard_direction_change_and_brake_neutralize_opposites():
    from src.game_input import SmoothKeyboardController
    now = [0.]
    device = Mock()
    ctl = SmoothKeyboardController(device, clock=lambda: now[0])
    for i in range(1, 200):
        now[0] = i*.008
        ctl.drive(.25, 0, 0, -.5)
        assert not {"a", "d"} <= ctl.pad.held
    for i in range(200, 400):
        now[0] = i*.008
        ctl.drive(0, .3, 0, .5)
        assert "w" not in ctl.pad.held
        assert not {"a", "d"} <= ctl.pad.held
    ctl.drive(0, 0, 0, 0, immediate=True)
    assert not ctl.pad.held
    assert all(v == 0 for v in ctl.pad.budget.values())


def test_smooth_keyboard_does_not_require_virtual_driver():
    from src.game_input import SmoothKeyboardController
    ctl = SmoothKeyboardController(Mock())
    assert ctl.backend == "keyboard_smooth"
    ctl.write(0, 0, 0)
    assert not ctl.pad.held


@pytest.mark.parametrize("speed,target,ceiling",[(0,60,.25),(5,60,.25),(14,60,.25),(30,60,.65),(0,16,.25)])
def test_launch_request_is_capped_even_when_target_jumps_to_cruise(speed,target,ceiling):
    ctl=Control.__new__(Control)
    ctl.gamepad=Mock()
    ctl.gamepad.drive.return_value=(.1,0.,0.)
    ctl.device=Mock()
    ctl.held=set()
    ctl.active=True
    ctl.emergency=False
    ctl.done=Event()
    ctl.sample=Sample(0,speed,0,target,0,None,"navigate")
    ctl.output_reason="navigate"
    ctl.brake_guard=BrakeGuard()
    ctl.brake_reading=speed
    ctl.apply({"w"})
    requested=ctl.gamepad.drive.call_args.args[0]
    assert 0<requested<=ceiling
    if speed==30:
        assert requested>.25
