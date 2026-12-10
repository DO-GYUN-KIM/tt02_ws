"""fork_core 단위 시험 (12-08). python3 -m pytest test/test_fork_core.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from tt02_mission_test import fork_core as FC


def det(cls, conf, h, u=300.0):
    return (cls, conf, 2.0, 0.0, u - 10, 200.0, u + 10, 200.0 + h)


def feed(V, seq, t0=0.0, dt=1 / 15):
    t = t0
    for d in seq:
        V.update(t, d); t += dt
    return t


def test_not_armed_no_decision():
    V = FC.ForkVote()
    feed(V, [[det(FC.FORK_A, 0.9, 30)]] * 20)
    assert not V.locked and V.decision()[0] == FC.NONE


def test_pre_arm_votes_used():
    V = FC.ForkVote()
    t = feed(V, [[det(FC.FORK_A, 0.9, 25)]] * 10)
    V.arm(t)
    assert V.decision()[0] == FC.A


def test_far_flip_then_near_correct():
    """멀리서 B 로 잘못 잡히다가 가까이에서 A -> 가까운 표가 이김"""
    V = FC.ForkVote(); V.arm(0.0)
    t = feed(V, [[det(FC.FORK_B, 0.6, 14)]] * 15)
    t = feed(V, [[det(FC.FORK_A, 0.9, 30)]] * 6, t)
    assert V.decision()[0] == FC.A
    feed(V, [[det(FC.FORK_A, 0.9, 45)]] * 3, t)
    assert V.locked and V.choice == FC.A and V.why == 'near'


def test_both_classes_same_frame_take_best():
    V = FC.ForkVote(); V.arm(0.0)
    feed(V, [[det(FC.FORK_A, 0.4, 30), det(FC.FORK_B, 0.8, 30)]] * 8)
    assert V.decision()[0] == FC.B


def test_lock_when_passed():
    V = FC.ForkVote(dict(h_lock=40.0)); V.arm(0.0)
    t = feed(V, [[det(FC.FORK_B, 0.9, 32)]] * 10)
    feed(V, [[]] * 12, t)
    assert V.locked and V.choice == FC.B and V.why == 'passed'


def test_edge_and_small_rejected():
    V = FC.ForkVote(); V.arm(0.0)
    feed(V, [[det(FC.FORK_A, 0.9, 60, u=5.0), det(FC.FORK_B, 0.9, 8)]] * 20)
    assert V.S[FC.A] == 0 and V.S[FC.B] == 0


def test_force_lock_default():
    V = FC.ForkVote(); V.arm(0.0)
    assert V.force_lock(1.0) == FC.B


def test_road_check():
    V = FC.ForkVote(); V.arm(0.0)
    t = feed(V, [[det(FC.FORK_A, 0.9, 45)]] * 3)
    assert V.locked
    V.update(t, [(FC.ROAD_A, 0.9, 1.0, 0.05, 280, 300, 340, 330)])
    assert V.check is True


def test_pre_arm_false_positive_does_not_force_lock():
    """무장 전(출발선·직선) 오검출이 있어도 무장 직후 passed/near 로 즉시 잠기면 안 됨"""
    V = FC.ForkVote()
    feed(V, [[det(FC.FORK_B, 0.9, 40)]] * 5, t0=0.0)
    V.arm(10.0)
    choice, locked = V.update(10.1, [])
    assert not locked and choice == FC.NONE
    # 이후 진짜 A 표지판이 나오면 정상적으로 A 확정
    feed(V, [[det(FC.FORK_A, 0.9, 30)]] * 4, t0=10.2)
    assert V.locked and V.choice == FC.A and V.why == 'near'
