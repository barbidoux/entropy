"""M2 measurement: 5,000 rigid bodies against SPEC 3's 3 ms (#90).

5,000 bodies, two boxes of 8 to 16 cm for each capsule (a barrel) of 8 to 10 cm, are
dropped from a lattice of 25 by 20 by 10 into a room of the Room's size (5 by 4 by 2.7 m,
#96, an open box until the map exists), μ = 0.5, sleeping on. Each 1/30 s frame (16
substeps) is timed on the GPU (CUDA events around `step`) and on the host (the time
`step` takes to return, Python's orchestration). Two spans: the first 3 s, while the
bodies fall and land, and 1 s from 10 s, when they lie in a pile that keeps shifting
(a heap this size does not sleep, ADR 0033). SPEC 3 gives rigid bodies 3 ms of GPU time
per frame; the host bound, 1 ms, is half of SPEC 3's 2 ms for game logic, UI and
orchestration.
"""

import time

import numpy as np
import warp as wp

from bench.harness import BenchSession
from entropy.solvers.rigid import Body, RigidSetup, RigidSolver, Shape
from entropy.world.sdf import OpenBox, Solids

DEVICE = "cuda:0"
BODIES = 5000
FRAME_S = 1.0 / 30.0
MU = 0.5
RIGID_BUDGET_MS = 3.0  # SPEC 3, rigid bodies and fracture
HOST_BUDGET_MS = 1.0  # half of SPEC 3's orchestration budget


def _room_of_bodies() -> RigidSolver:
    room = Solids((OpenBox((0.0, 0.0, 0.0), (5.0, 4.0, 2.7), 0.2),)).to_device(DEVICE)
    solver = RigidSolver.create(
        RigidSetup(gravity_m_per_s2=(0.0, 0.0, -9.81), max_bodies=BODIES, solids=room,
                   static_friction=MU, dynamic_friction=MU),
        DEVICE,
    )  # fmt: skip
    rng = np.random.default_rng(1)
    bodies = []
    for k in range(BODIES):
        layer, cell = divmod(k, 25 * 20)
        row, column = divmod(cell, 25)
        jitter = rng.uniform(-0.02, 0.02, 2)
        position = (0.1 + 0.2 * column + jitter[0], 0.1 + 0.2 * row + jitter[1], 0.3 + 0.2 * layer)
        turn = rng.normal(size=4)
        turn /= np.linalg.norm(turn)
        if k % 3 == 2:  # a barrel: radius, half length
            shape, size = Shape.CAPSULE, (rng.uniform(0.04, 0.05), rng.uniform(0.03, 0.05), 0.0)
        else:
            shape, size = Shape.BOX, tuple(rng.uniform(0.04, 0.08, 3))
        bodies.append(Body(shape, size, 600.0, position_m=position, orientation=tuple(turn),
                           static_friction=MU, dynamic_friction=MU))  # fmt: skip
    solver.add_bodies(bodies)
    return solver


def _frames(solver: RigidSolver, count: int) -> tuple[list[float], list[float]]:
    """GPU and host milliseconds of `count` frames, each started on an idle GPU."""
    gpu, host = [], []
    for _ in range(count):
        start, end = wp.Event(DEVICE, enable_timing=True), wp.Event(DEVICE, enable_timing=True)
        wp.synchronize_device(DEVICE)
        began = time.perf_counter()
        wp.record_event(start)
        solver.step(FRAME_S)
        host.append((time.perf_counter() - began) * 1e3)
        wp.record_event(end)
        wp.synchronize_event(end)
        gpu.append(wp.get_event_elapsed_time(start, end))
    return gpu, host


def test_five_thousand_bodies_fit_the_rigid_budget(bench_session: BenchSession) -> None:
    solver = _room_of_bodies()
    solver.step(FRAME_S)  # the first frame compiles and allocates

    bench_session.start("rigid_5000")
    falling_gpu, falling_host = _frames(solver, round(3.0 / FRAME_S))
    for _ in range(round(7.0 / FRAME_S)):
        solver.step(FRAME_S)
    pile_gpu, pile_host = _frames(solver, round(1.0 / FRAME_S))
    diagnostics = solver.diagnostics()
    metrics = {
        "bodies": BODIES,
        "frame_s": FRAME_S,
        "falling_gpu_median_ms": float(np.median(falling_gpu)),
        "falling_gpu_max_ms": float(np.max(falling_gpu)),
        "pile_gpu_median_ms": float(np.median(pile_gpu)),
        "pile_gpu_max_ms": float(np.max(pile_gpu)),
        "host_median_ms": float(np.median(falling_host + pile_host)),
        "pile_contacts": int(diagnostics["contacts"]),
        "pile_sleeping": int(diagnostics["sleeping"]),
    }
    path = bench_session.record("rigid_5000", metrics)
    print("\n5,000 bodies: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                         for k, v in metrics.items()) + f" -> {path}")  # fmt: skip

    assert np.isfinite(solver.body_positions()).all()
    assert metrics["falling_gpu_median_ms"] <= RIGID_BUDGET_MS
    assert metrics["pile_gpu_median_ms"] <= RIGID_BUDGET_MS
    assert metrics["host_median_ms"] <= HOST_BUDGET_MS
