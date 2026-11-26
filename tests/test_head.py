"""Unit tests for head pose estimation (synthetic projection round trip) and the head drop tracker."""
import cv2
import numpy as np
import pytest

from drowsiness.head import HEAD_DROP, HEAD_POINTS, MODEL_POINTS, HeadTracker, camera_matrix, head_pose

FPS = 30
WIDTH, HEIGHT = 640, 480


def rot(axis, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def landmarks_for(pitch, yaw, roll, distance=600.0, offset=(0.0, 0.0)):
    """A (478, 2) pixel array in which the six head landmarks are the projection of the model at the given pose."""
    rotation = rot("z", roll) @ rot("y", yaw) @ rot("x", pitch)
    rvec, _ = cv2.Rodrigues(rotation)
    tvec = np.array([offset[0], offset[1], distance], dtype=np.float64)
    projected, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, camera_matrix(WIDTH, HEIGHT), None)
    points = np.zeros((478, 2))
    points[HEAD_POINTS] = projected.reshape(-1, 2)
    return points


@pytest.mark.parametrize("pitch", [-30, -10, 0, 15, 25, 40])
def test_pitch_is_recovered_from_a_projection(pitch):
    est = head_pose(landmarks_for(pitch, 0, 0), WIDTH, HEIGHT)
    assert est[0] == pytest.approx(pitch, abs=0.5)
    assert est[1] == pytest.approx(0, abs=0.5) and est[2] == pytest.approx(0, abs=0.5)


@pytest.mark.parametrize("pitch,yaw,roll", [(20, 15, -10), (-15, -25, 5), (30, 0, 12), (5, 30, -20)])
def test_all_three_angles_are_recovered(pitch, yaw, roll):
    est = head_pose(landmarks_for(pitch, yaw, roll, distance=700, offset=(40, -20)), WIDTH, HEIGHT)
    assert est == pytest.approx((pitch, yaw, roll), abs=1.0)


def test_distance_does_not_change_the_angles():
    near = head_pose(landmarks_for(20, 0, 0, distance=450), WIDTH, HEIGHT)
    far = head_pose(landmarks_for(20, 0, 0, distance=1000), WIDTH, HEIGHT)
    assert near[0] == pytest.approx(far[0], abs=0.5)


def test_forward_nod_moves_the_nose_down_relative_to_the_eyes_in_the_image():
    # sign check of the convention: a forward nod (positive pitch) lowers the nose tip relative to the eye line
    straight = landmarks_for(0, 0, 0)
    nodded = landmarks_for(25, 0, 0)

    def nose_below_eyes(points):
        return points[HEAD_POINTS[0]][1] - (points[HEAD_POINTS[2]][1] + points[HEAD_POINTS[3]][1]) / 2

    assert nose_below_eyes(nodded) > nose_below_eyes(straight)


def test_degenerate_input_returns_none():
    assert head_pose(np.zeros((478, 2)), WIDTH, HEIGHT) is None


# ---------------------------------------------------------------- tracker
def simulate(tracker, segments, t0_s=0.0):
    """segments: [(duration_s, pitch), ...] (pitch=None: no face). Returns (end time in s, events)."""
    t, events = t0_s, []
    for duration, pitch in segments:
        for _ in range(round(duration * FPS)):
            events += tracker.update(t * 1000, pitch)
            t += 1 / FPS
    return t, events


@pytest.fixture
def tracker():
    t = HeadTracker()
    simulate(t, [(3.5, 12.0)])           # calibration pose: a generic model gives 12 degrees "straight ahead"
    assert t.is_calibrated
    return t


def test_calibration_uses_the_median_pose():
    t = HeadTracker()
    assert not t.is_calibrated
    simulate(t, [(1.0, 12.0), (0.2, 40.0), (2.3, 12.0)])
    assert t.baseline == pytest.approx(12.0)


def test_head_drop_over_20_degrees_for_over_a_second_is_reported(tracker):
    _, events = simulate(tracker, [(1.0, 12.0), (2.0, 12.0 + 30), (1.0, 12.0)], t0_s=3.5)
    assert [e.kind for e in events] == [HEAD_DROP]
    assert tracker.drop_count == 1
    assert tracker.events[0].peak_deg == pytest.approx(30, abs=1)
    assert tracker.events[0].duration_ms == pytest.approx(2000, abs=100)


def test_drop_is_reported_while_the_head_is_still_down(tracker):
    _, events = simulate(tracker, [(1.0, 12.0), (1.3, 12.0 + 30)], t0_s=3.5)
    assert len(events) == 1 and tracker.is_down


def test_exactly_20_degrees_is_not_a_drop(tracker):
    simulate(tracker, [(1.0, 12.0), (3.0, 12.0 + 19.5), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 0


def test_short_nod_is_not_a_drop(tracker):
    simulate(tracker, [(1.0, 12.0), (0.6, 12.0 + 35), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 0


def test_looking_up_is_not_a_drop(tracker):
    simulate(tracker, [(1.0, 12.0), (3.0, 12.0 - 30), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 0


def test_a_long_drop_is_counted_once(tracker):
    simulate(tracker, [(1.0, 12.0), (6.0, 12.0 + 30), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 1


def test_two_separate_drops(tracker):
    simulate(tracker, [(1.0, 12.0), (1.5, 42.0), (2.0, 12.0), (1.5, 42.0), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 2


def test_single_frame_jump_is_smoothed_away(tracker):
    segments = [(1.0, 12.0), (1 / FPS, 80.0), (1.0, 12.0)]
    simulate(tracker, segments, t0_s=3.5)
    assert tracker.drop_count == 0


def test_short_face_loss_during_a_tracked_drop_keeps_it(tracker):
    simulate(tracker, [(1.0, 12.0), (0.8, 42.0), (0.3, None), (0.8, 42.0), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 1


# the real head falls forward and the face detector loses the face (seen in the live test)
NOD = [(0.2, 14.0), (0.2, 20.0), (0.2, 26.0)]       # a quick forward movement of 14 degrees, below the 20 degree limit


def test_face_lost_after_a_forward_movement_is_a_head_drop(tracker):
    _, events = simulate(tracker, [(1.0, 12.0)] + NOD + [(2.5, None), (1.5, 12.0)], t0_s=3.5)
    assert [e.kind for e in events] == [HEAD_DROP]
    assert tracker.drop_count == 1
    assert not tracker.is_down                          # the head is up again at the end
    assert tracker.events[0].duration_ms >= 2000


def test_the_drop_is_reported_after_the_hold_time_of_the_lost_face(tracker):
    _, events = simulate(tracker, [(1.0, 12.0)] + NOD + [(0.8, None)], t0_s=3.5)
    assert events == []                                  # lost for only 0.8 s
    _, events = simulate(tracker, [(0.4, None)], t0_s=3.5 + 1.0 + 0.6 + 0.8)
    assert len(events) == 1 and tracker.is_down


def test_face_lost_without_a_forward_movement_is_not_a_head_drop(tracker):
    simulate(tracker, [(2.0, 12.0), (4.0, None), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 0


def test_face_lost_after_looking_up_is_not_a_head_drop(tracker):
    simulate(tracker, [(1.0, 12.0), (0.2, 6.0), (0.2, 0.0), (0.2, -6.0), (3.0, None), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 0


def test_short_loss_after_a_forward_movement_is_not_a_head_drop(tracker):
    simulate(tracker, [(1.0, 12.0)] + NOD + [(0.5, None), (1.0, 12.0)], t0_s=3.5)
    assert tracker.drop_count == 0


def test_a_lost_face_that_never_returns_stops_counting_after_the_maximum(tracker):
    t, _ = simulate(tracker, [(1.0, 12.0)] + NOD + [(3.0, None)], t0_s=3.5)
    assert tracker.drop_count == 1 and tracker.is_down
    simulate(tracker, [(20.0, None)], t0_s=t)
    assert tracker.drop_count == 1 and not tracker.is_down


def test_no_events_without_a_face_and_reset(tracker):
    _, events = simulate(tracker, [(3.0, None)], t0_s=3.5)
    assert events == [] and tracker.deviation is None
    tracker.reset()
    assert not tracker.is_calibrated and tracker.events == []


def test_finish_gives_the_final_duration(tracker):
    simulate(tracker, [(1.0, 12.0), (4.0, 42.0)], t0_s=3.5)
    tracker.finish()
    assert tracker.events[0].duration_ms == pytest.approx(4000, abs=100)
