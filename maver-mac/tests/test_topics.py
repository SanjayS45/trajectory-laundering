import multiprocessing as mp
import time

import pytest

from maver_mac import topics
from hexfellow_deploy.topics import JsonTopic
from hexfellow_deploy.control_topics import FeedbackTopic
from hexfellow_deploy.robot.joints import JOINTS


def _child_write(topic, value):
    assert topic.put(value, timeout=.01)


def _child_read(topic, out):
    out.put(topic.get(timeout=.01))


def test_json_topic_latest_value_across_spawned_processes():
    topic = topics.make("hexfellow_deploy.topics.JsonTopic", "status_test")
    try:
        assert isinstance(topic, JsonTopic)
        assert topic.get(timeout=.001) is None  # never written
        ctx = mp.get_context("spawn")
        p = ctx.Process(target=_child_write, args=(topic, {"phase": "running", "n": 1}))
        p.start(); p.join(30)
        assert p.exitcode == 0
        assert topic.get(timeout=.001) == {"phase": "running", "n": 1}
        topic.put({"phase": "closed"}, timeout=.001)
        out = ctx.Queue()
        p = ctx.Process(target=_child_read, args=(topic, out))
        p.start(); p.join(30)
        assert out.get(timeout=5) == {"phase": "closed"}
    finally:
        topic.clean_up()


def test_timed_lock_reports_busy_instead_of_blocking():
    topic = topics.make("hexfellow_deploy.topics.JsonTopic", "busy_test")
    try:
        topic._mac_lock.acquire()
        started = time.monotonic()
        assert topic.put({"x": 1}, timeout=.005) is False
        assert time.monotonic() - started < .5
        topic._mac_lock.release()
        assert topic.put({"x": 1}, timeout=.005) is True
    finally:
        topic.clean_up()


def test_numeric_feedback_topic_keeps_deploy_validation():
    topic = topics.make("hexfellow_deploy.control_topics.FeedbackTopic", "feedback_test")
    try:
        assert isinstance(topic, FeedbackTopic)
        measured = dict(timestamp_s=time.monotonic(),
                        joint_positions={n: 0.1 for n in JOINTS},
                        joint_velocities={n: 0.0 for n in JOINTS},
                        gripper_state={"left": "absent", "right": "absent"})
        received = {g: measured["timestamp_s"] for g in ("left", "right", "theta", "base")}
        assert topic.put(dict(measured=measured, received=received,
                              publication_sequence=1, published_s=measured["timestamp_s"]))
        row = topic.get()
        assert row["measured"]["joint_positions"] == measured["joint_positions"]
        with pytest.raises(ValueError):
            topic.put(dict(measured=dict(measured, joint_positions={}), received=received,
                           publication_sequence=2, published_s=1.))
    finally:
        topic.clean_up()


def test_short_segment_names():
    topic = topics.make("hexfellow_deploy.topics.JsonTopic", "a_rather_long_topic_name_for_macos")
    try:
        assert len("/" + topic._name) <= 31
    finally:
        topic.clean_up()
