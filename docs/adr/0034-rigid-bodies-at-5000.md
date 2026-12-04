# ADR 0034: 5,000 rigid bodies: pairs by thread, neighbours by cell, frames from graphs

- Status: accepted
- Date: 2026-12-04

## Context

SPEC 3 gives rigid bodies and fracture 3 ms of GPU time per 1/30 s frame, for 5,000
bodies. Issue #90 asks for a `-m perf` benchmark and for SPEC 3's row to be updated from
an official run.

The benchmark (`tests/perf/test_m2_rigid_5000.py`) drops 5,000 bodies, two boxes of 8 to
16 cm for each capsule of 8 to 10 cm, from a lattice into a room the Room's size (5 by 4
by 2.7 m, an open box until #96), with μ = 0.5 and sleeping on. Each frame is timed on
the GPU by CUDA events around `step`, and on the host by the time `step` takes to return,
over two spans: the first 3 s, while the bodies fall, and 1 s from 10 s, when they lie in
a pile that keeps shifting (ADR 0033). The host bound is 1 ms, half of SPEC 3's 2 ms for
game logic, UI and orchestration.

It started red (34709fe): 35.9 ms of GPU time falling, 38.3 ms in the pile, 6.6 ms on the
host. Where the time went:
- Contact detection ran one thread per body, which tested every neighbour's samples in
  turn: 27 of the pile's 36 ms.
- Every kernel and clear was launched from Python, about 640 GPU operations per frame:
  6.6 ms of CPU time, more than the GPU work in a small world.

## Decision

The physics stays as ADR 0030 to 0033 decided it. Each change computes what the solver
computed before, apart from which pairs are dropped when their room runs out (below).

1. **Each candidate pair is tested by its own thread** (3af83b7). `find_candidates` lists
   the pairs whose bounding spheres meet. `test_candidates` then tests each pair's
   samples by its own thread. A pair in contact takes its owner's next anchor entry by an
   atomic count. On the CPU the threads run in order, so every CPU result is as before.
   The candidate list has room for twice the pairs (`CANDIDATES_PER_PAIR`); a candidate
   past it is dropped and counted as a pair past `max_pairs` is.
2. **Neighbours are looked up cell by cell** (138b37f). `find_candidates` runs one thread
   per body and grid cell, 27 per body. The grid's cells are 2.002 times the largest
   bound wide. A body's reach is its bound plus the largest bound plus 0.1 %, so it spans
   at most 3 cells along each axis. Each thread queries its cell's centre with a radius of
   a quarter cell, which visits that cell only. A thread per body walked its 27 cells one
   lookup after another: 147 µs per substep in the pile; per cell, 27 µs.
3. **Pairs apart on a separating axis are set aside** (138b37f, `_apart`).
   - The axes tried are the 15 of two boxes (each one's 3 axes and their 9 cross
     products) and the line between the centres. A shape's extent along an axis is a
     box's support radius, a sphere's radius, or a capsule's radius plus its half length
     times the axis's cosine.
   - A pair more than 0.1 mm apart along one axis has no sample inside the other body,
     so its sample tests are skipped.
   - A touching pair still tests every sample, with no early exit. The order in which
     touching pairs take the patches decides which are dropped when the patches run out.
     With an early exit, a box sunk deep in another, its pair dropped for a while, took
     the room first and was thrown out.
4. **The static solve skips bodies far from every solid** (9b3de2c,
   `_far_from_solids`). A body whose bounding sphere, grown by `TOUCH_M`, stays clear of
   every static solid over the substep has no sample or static box edge in reach. Its
   static solve skips the sample and edge loops, and gives what the loops would have
   given with nothing found.
5. **Each frame is replayed from a CUDA graph** (55fdf54).
   - On CUDA a frame's work (the state kept for a NaN dump, the substeps, the islands'
     sleep) is captured once per key and replayed. The key is the body count, the number
     of substeps, the substep's length and the largest bound: what the launches take by
     value.
   - A key's first frame runs launched, because it loads the kernels and the hash grid's
     memory. Its second frame is captured.
   - Only the current key's graph is kept, so a spawner adding bodies one by one does
     not pile graphs up. `RigidSetup.cuda_graphs` turns replay off, for tests and
     per-kernel profiles.
   - The pairs' friction anchor tables no longer swap in Python each substep. The
     substeps take turns between them, and a frame of an odd number of substeps copies
     the last table back, so every frame starts from `_pair_anchors`.
6. **The rigid kernels have no adjoint code.** Warp writes gradient code by default;
   nothing differentiates the rigid bodies. Without it the module's CUDA source, which a
   first run compiles, is a third of the size (25,000 lines instead of 75,000). The frame
   takes the same time.
7. **`predict` does the substep's bookkeeping** (ad4f751). Each thread copies its body's
   velocities before the substep and clears its patch and bounce counts and its island's
   wake mark; thread 0 clears the substep's counters (`Counters`). These were nine graph
   operations per substep, 144 per frame.

## Measured

Unofficial: the GPU was idle before the runs (P8, 4 %); mains power and the power mode
were not checked. Benchmark with a 20 s warm-up, medians per 1/30 s frame:

| Step | Falling, GPU | Pile, GPU | Host |
| --- | --- | --- | --- |
| Start (34709fe) | 35.9 ms | 38.3 ms | 6.6 ms |
| Frames from graphs (55fdf54) | 11.3 ms | 11.5 ms | 1.1 ms |
| All seven (ad4f751) | 8.8 ms | 9.2 ms | 0.84 ms |

At ad4f751, the falling span's slowest frame took 17.5 ms and the pile's 10.0 ms; the
pile held 30,000 contacts.

Nsight Systems, 30 pile frames at ad4f751: 329 kernels, 130 clears and 36 copies per
frame. The GPU span is 8.8 ms per frame, of which 0.8 ms is idle between operations.
Per substep:

| Kernel | Time |
| --- | --- |
| `solve_static` (each body against the static solids) | 134 µs |
| `solve_pairs` | 112 µs |
| `test_candidates` | 106 µs |
| `solve_velocities` | 33 µs |
| `find_candidates` | 27 µs |
| The hash grid's sort (4 passes) | 35 µs |

By body count (same room and lattice, falling and pile medians):

| Bodies | Falling | Pile |
| --- | --- | --- |
| 500 | 4.4 ms | 0.01 ms (all asleep) |
| 1,000 | 5.3 ms | 5.1 ms |
| 2,500 | 6.0 ms | 6.0 ms |
| 5,000 | 8.5 ms | 8.7 ms |

## Why 3 ms is out of reach with this physics

- **A frame has a floor of about 4.4 ms.** 500 bodies cost half of what 5,000 do. Each
  substep runs about 30 GPU operations, and most of their time is set by the longest
  thread, not by the body count. A body's thread runs through its samples against every
  static plane one after another (up to 26 samples for a box); a pair's thread runs
  through both bodies' samples. 3 ms leaves about 190 µs per substep, while the three
  large kernels take 350 µs at 5,000 bodies.
- **8 substeps instead of 16** (1/240 s) gave 5.1 to 5.8 ms at 5,000 bodies, but 19
  tests failed, among them the stacks' and the bounces' validation tests. The 16 substeps
  stay (ADR 0030).
- **What could still come down with the same physics,** not measured:
  - several threads per body or per pair (Warp's tiles), so a body's samples run side
    by side instead of one after another;
  - fewer graph operations, by fusing the small kernels of the velocity pass and the
    clears;
  - compacting the awake bodies into a list (ADR 0033 left it to #90; the pile has 4 to
    9 sleepers among 5,000, so it would not help this benchmark).
- SPEC 3's rigid row is marked at risk with these figures. Whether to raise the budget,
  cut the substeps' work, or go on with the same physics is Matt's decision; #90 stays
  open for it and for the official run (#82, #85).

## Named simplifications

- **Which pairs are dropped when the room runs out depends on the GPU's order.** On CUDA
  the threads take the candidate and patch room by atomic counts, so when it runs out the
  pairs left out are whichever came last. In a substep as many are lost either way; the tests
  check the count and that bodies whose pairs were lost stay awake, not which pair.
- **The rigid bodies cannot be differentiated.** A use that needs gradients must turn
  `enable_backward` back on for `_kernels.py`.
- **A replayed frame keeps its key's values.** Anything a launch takes by value must be
  in the key; a value added to a launch later and left out of the key would be replayed
  stale. The test that replayed frames move bodies as launched ones guards it for the
  frame rate, an added body and a restore.

Found while testing, not caused by #90: a box overhanging a smaller one can tremble
forever and keep its pile awake. Main's code (ee5ba6c) does it too from the same captured
state. On CUDA, `test_a_pile_falls_asleep` fails about 1 run in 10 to 20 because of it
(#104).

## Alternatives considered

- **A hash grid of 32³ or 64³ cells instead of 128³:** no measurable gain.
- **Testing a box's face samples first, and stopping at the first sample sunk in:**
  slower, and the early exit changed which pairs were dropped (above).
- **Setting aside a pair's samples far from the other body inside `solve_pairs`:** 5 %
  of that kernel, not worth the extra test.
- **A bounding volume hierarchy (BVH) instead of the hash grid:** the grid's build and
  query now cost 62 µs of a substep's 550; a BVH would not change the floor.
- **8 substeps:** above.

## How we would know it is wrong

- Replayed frames move bodies differently from launched ones (the graph test fails, or
  turning `cuda_graphs` off changes a scene).
- A pair set aside as apart touches (the property test over 20,000 random pairs).
- Pair overflows appear in scenes that had none before (`diagnostics()["pair_overflows"]`).
- A body larger than the others is missed by its neighbours (the reach is built from the
  largest bound; a new graph is captured when it changes).
