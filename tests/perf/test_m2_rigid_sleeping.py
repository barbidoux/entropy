"""M2 measurement: what sleeping stacks cost against awake ones (#89, ADR 0033).

5,000 boxes of 20 cm (SPEC 3's capacity) in 500 stacks of 10 on the floor (mu = 0.5)
settle until all sleep. The frame's GPU time (CUDA events around `step`, 1/30 s frames,
16 substeps) is then measured over 60 frames three ways: all asleep (the world stands
still and the step does no work), all asleep but one box falling far away (every
substep runs; the sleepers exit early), and with sleeping off after 5 s to settle. The
first must cost at most half the third (it costs nothing), the second no more than the
third: its fixed costs, the hash grid's clearing and the launches, are #90's (ADR
0033). A random heap keeps a few of its boxes moving and its main island awake (a
named limit, ADR 0033), so it is not the scene. SPEC 3's budget for rigid bodies is
#90's.
"""

import numpy as np
import warp as wp

from bench.harness import BenchSession
from entropy.solvers.rigid import Body, RigidSetup, RigidSolver, Shape
from entropy.world.sdf import HalfSpace, Solids

DEVICE = "cuda:0"
BODIES = 5000
CAPACITY = BODIES + 1  # the falling box
FRAME_S = 1.0 / 30.0
MU = 0.5


def _stacks(sleeping: bool) -> RigidSolver:
    floor = Solids((HalfSpace((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),)).to_device(DEVICE)
    solver = RigidSolver.create(
        RigidSetup(gravity_m_per_s2=(0.0, 0.0, -9.81), max_bodies=CAPACITY, solids=floor,
                   sleeping=sleeping, static_friction=MU, dynamic_friction=MU),
        DEVICE,
    )  # fmt: skip
    bodies = []
    for k in range(BODIES):
        column, level = divmod(k, 10)
        x, y = 0.4 * (column % 25 - 12.0), 0.4 * (column // 25 - 9.5)
        bodies.append(Body(Shape.BOX, (0.1, 0.1, 0.1), 600.0, position_m=(x, y, 0.1 + 0.2 * level),
                           static_friction=MU, dynamic_friction=MU))  # fmt: skip
    solver.add_bodies(bodies)
    return solver


def _frame_ms(solver: RigidSolver, frames: int) -> list[float]:
    times = []
    for _ in range(frames):
        start, end = wp.Event(DEVICE, enable_timing=True), wp.Event(DEVICE, enable_timing=True)
        wp.record_event(start)
        solver.step(FRAME_S)
        wp.record_event(end)
        wp.synchronize_event(end)
        times.append(wp.get_event_elapsed_time(start, end))
    return times


def test_sleeping_stacks_cost_at_most_half_awake_ones(bench_session: BenchSession) -> None:
    asleep = _stacks(sleeping=True)
    for _ in range(round(20.0 / FRAME_S)):
        asleep.step(FRAME_S)
        if asleep.diagnostics()["sleeping"] == BODIES:
            break
    asleep.step(FRAME_S)
    assert asleep.diagnostics()["sleeping"] == BODIES
    awake = _stacks(sleeping=False)
    for _ in range(round(5.0 / FRAME_S)):
        awake.step(FRAME_S)

    bench_session.start("rigid_sleeping_5000")
    still_ms = float(np.median(_frame_ms(asleep, 60)))
    asleep.add_bodies([Body(Shape.BOX, (0.1, 0.1, 0.1), 600.0, position_m=(20.0, 0.0, 100.0))])
    asleep_ms = float(np.median(_frame_ms(asleep, 60)))  # one box falls: 2 s of its 4.5
    assert asleep.diagnostics()["sleeping"] == BODIES
    awake_ms = float(np.median(_frame_ms(awake, 60)))
    path = bench_session.record(
        "rigid_sleeping_5000",
        {"bodies": BODIES, "frame_s": FRAME_S, "still_median_ms": still_ms,
         "asleep_one_awake_median_ms": asleep_ms, "awake_median_ms": awake_ms,
         "ratio": asleep_ms / awake_ms},
    )  # fmt: skip
    print(f"\n5,000 boxes: all asleep {still_ms:.2f} ms, asleep but one {asleep_ms:.2f} ms,"
          f" awake {awake_ms:.2f} ms per frame -> {path}")  # fmt: skip
    assert still_ms <= 0.5 * awake_ms
    # With one body awake every substep still runs: the hash grid's clearing (about
    # 1.7 ms a frame) and the launches are fixed costs, #90's (ADR 0033). The frame is
    # mostly launch-bound, so its ratio to the awake one moves with the CPU's state
    # (0.76 in performance mode, 0.93 to 0.97 in the balanced plan): only "not dearer".
    assert asleep_ms <= awake_ms
