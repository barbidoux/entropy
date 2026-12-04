# ADR 0033: Rigid bodies sleep in islands, rebuilt each frame on the GPU

- Status: accepted
- Date: 2026-11-28

## Context

SPEC 5.4: "bodies at rest sleep in islands and wake on contact, to save time". Issue #89
asks for V-RB-05 (a stack of 10 boxes for 60 s, drift ≤ 1 mm), for islands that sleep and
wake on contact or when a tool touches them, for a count of sleeping bodies on the HUD,
and for tests that a sleeping stack costs less and that a body dropped on it wakes it.

V-RB-05 already passes on the CPU and CUDA: #88's friction holds the stack. What is left
is sleeping. Without it, everything at rest is solved every substep: a settled pile of
5,000 boxes costs as much as a falling one (22 ms per 1/30 s frame, SPEC 3 allows 3 ms,
#90), and piles never stop: 4 to 17 of 100 boxes still move a few centimetres between 15
and 25 s (ADR 0032).

The solver (ADR 0030 to 0032) runs 16 substeps per 1/30 s frame. Each substep finds the
pairs of bodies in contact again (a hash grid, `detect`), solves pairs in parallel
(Jacobi), each body against the static solids by its own thread, then the velocity pass.
Pairs keep friction anchors from substep to substep in per-body rows; static patches keep
theirs in place.

How the engines do it (studied 2026-11-28, from their sources):
- **Box2D v3** and **PhysX** keep persistent islands with serial or CPU bookkeeping:
  merged when a contact begins, split later. Box2D sleeps a body slower than 0.05 m/s
  (plus its turn times its extent) for 0.5 s; PhysX filters the velocity over 0.4 s.
- **Jolt** rebuilds islands every step with a lock-free union-find and tests a
  displacement window: three points of the body may wander 1.5 cm (0.03 m/s × 0.5 s)
  before the timer resets, so jitter that cancels out does not keep a body awake.
- **Bullet** rebuilds islands every step from broadphase pairs; 0.8 m/s and 1 rad/s for
  2 s.
- **NVIDIA Newton's Steel solver** (Warp) rebuilds islands each step with a
  compare-and-swap union-find, requires an island to touch static geometry, and skips
  sleepers by flags. **MuJoCo Warp** finds the gain mostly in contacts not solved.
- All of them sleep an island only as a whole, and one touch wakes it whole.

Matt decided (2026-11-28) that a pile still sliding very slowly, a few centimetres in
10 s, may fall asleep: it is frozen where it is, as the engines above do.

## Decision

- **Islands are rebuilt once per frame, on the GPU**, after the frame's last substep:
  a union-find with compare-and-swap over that substep's pairs of bodies in contact,
  each link joining the larger root to the smaller, then a find per body. The static
  solids join no island. The root is the island's smallest body index, whatever the
  order of the threads, so islands are deterministic. Since every link goes to a smaller
  index, the finds walk until they reach a root and the links retry until they succeed
  (a failed swap means another thread made progress): on CUDA a chain's links are made
  all at once and leave trees as deep as the chain, and walks capped at 64 hops left 725
  of a 1,000-body chain with a wrong root (#103's review).
- **A body is quiet** when its speed has stayed under `SLEEP_SPEED_M_PER_S` = 0.05 m/s
  for `SLEEP_TIME_S` = 0.5 s (Box2D's rule and values). Its speed is the larger of
  |v| + |ω| r and (|Δx| + |Δθ| r) / Δt, r its bounding radius and Δ over the frame, so
  both the recovered velocities and the frame's motion count. A faster frame starts the
  timer again. A body is tested once per frame. A displacement window (Jolt's way) was
  considered first: a body speeding up from rest slower than 0.2 m/s² stays within its
  2.5 cm for the first 0.5 s and would sleep before it got going, and V-RB-03's block
  1° past its friction angle (0.19 m/s²) with it. With the speed rule the block passes
  0.05 m/s after 0.26 s and slides.
- **An island sleeps only as a whole**, when every body in it is quiet, at least one
  touches a static solid (so a body in flight, at the top of a throw, never sleeps), and
  none is held back: a body a tool set this frame, or a pair dropped for want of room
  (`pair_overflows`). A body can then never sleep under one that moves.
- **A sleeping body is frozen.** Its velocities are zero; it skips the prediction (no
  gravity), the static solve and the velocity pass. In `detect` it tests nothing: its
  pairs with sleeping bodies keep their anchors as they are, and an awake neighbour tests
  it, whichever index it has (a pair with a sleeper starts with no anchor). Sleeping
  bodies stay in the hash grid, so awake bodies find them.
- **A world all asleep stands still.** When every body sleeps and nothing has touched
  them since the last step (no body added, no tool), a step runs no substep at all; a
  checkpoint restored with every body asleep stands still the same way.
- **Waking:**
  - **Contact:** when `detect` finds an awake body touching a sleeping one, it marks the
    sleeper's island, and a kernel run before the pairs are solved wakes every body of
    it. From then on it is solved as usual.
  - **Tools:** `set_body_velocity` (what the spawner and the grabber will use) wakes the
    body's whole island and holds it back from sleeping that frame, and
    `wake_in_box(low, high)` wakes every island with a body whose bounds meet the box
    (for tools that act on a region, and for Build mode's edits, M6). New bodies start
    awake; one spawned touching a sleeping island wakes it by contact.
  - **Water** pushes bodies only once the coupling exists (#92); the coupling wakes the
    bodies it pushes (#92's work, noted in that issue).
  - A woken body's timer starts again.
- **Sleeping can be turned off:** `RigidSetup.sleeping`, on by default. The tests of the
  contact and friction physics (stacks, slopes, piles, V-RB-05's stacking) run with it
  off, so a stack that falls asleep cannot pass them trivially; the tests of sleeping
  run with it on, and V-RB-05 runs both ways.
- **Sleep is state.** Each body's sleep flag, quiet timer, island root and last pose go
  into checkpoints (`sleep_*`) and NaN dumps (as they were before the frame); a
  checkpoint or dump without them, or one restored into a solver with sleeping off,
  restores every body awake, its timer at 0. A restore drops a tool's hold on the frame.
- **The count:** `diagnostics()["sleeping"]`, counted in the frame's sleep kernel and
  read with the rest of the status, without waiting. The HUD shows "N corps, dont M
  endormis" once the game runs rigid bodies (the spawner, #93); #89 provides the line.

## Tests

Written first, each seen failing where it tests new behaviour (`test_rigid_sleeping.py`):
- V-RB-05, committed first, already passing by #88's friction; it runs both ways.
- A body's quiet timer runs at rest and stays at 0 while it slides.
- A stack falls asleep whole within 1.5 s of settling, the count never partial; asleep,
  its positions and orientations do not change at all over 10 s, and the solver reports
  no contacts.
- Nothing sleeps in zero gravity (no static support); a box sliding at 0.2 m/s and a
  ball rolling at 0.5 m/s stay awake; V-RB-03 passes with sleeping on and off; with
  sleeping off nothing sleeps.
- Forty boxes of random sizes dropped into a pile all sleep within 15 s (Matt's
  decision: the slow creep is frozen).
- A box dropped 0.5 m on a sleeping stack wakes it whole in the frame of the contact; the
  stack ends within 1 mm of where an awake one ends, no faster than 1.1 times; struck
  from 0.5 m and 2 m it sinks no deeper than an awake one, within 0.5 mm. Woken only at
  the frame's end, the top box sank 3.2 mm deeper and the bottom one 0.24 mm into the
  floor; woken in the substep, 196.39 against 196.31 mm and 192.20 against 192.17 mm
  between the top and middle centres.
- A stack a tool keeps pushing stays awake, then sleeps whole; `set_body_velocity`
  wakes a whole island; `wake_in_box` wakes the islands it meets and no other.
- A world all asleep runs no substep until a body is added, which falls and wakes it.
- A checkpoint keeps the sleep state bit for bit, the stack falling asleep in the same
  frame; one without it, or restored with sleeping off, restores everything awake; a
  restore drops a tool's hold; a dump replays a frame with sleeping bodies.
- Added after #103's two reviews, each seen failing against the mistake it guards:
  1,000 bodies linked as a chain from its far end, a star and a chain of shuffled
  indices are one island (deep trees, links that must retry on CUDA); a sleeping stack
  beside an awake body wakes whole (its kept root); a stack on a slope woken often
  keeps its anchors; a world all asleep runs again after a restore or a wake; bodies
  added after a restore start awake; a pair dropped for want of room holds its island
  awake; a woken body's timer starts again.
- The HUD's note: "5,000 corps, dont 4,200 endormis".
- Every test runs on CPU and CUDA except the bit-for-bit ones (CPU).

Measured on the laptop (`tests/perf/test_m2_rigid_sleeping.py`, unofficial, 20 s
warm-up), 5,000 boxes of 20 cm in 500 stacks of 10, per 1/30 s frame: all asleep
0.01 ms; all asleep but one box falling far away 8.2 ms; awake 10.8 ms. With a body
awake every substep still runs: of the 5.7 ms of GPU work, clearing the hash grid's 2
million cells takes 1.7 ms, and each of the dozen kernels costs 0.1 to 0.4 ms in early
exits; the launches add the rest, so that frame is mostly launch-bound and moves with
the CPU's state: #103's review measured 9.7 to 9.8 ms against 10.1 to 10.5 ms awake in
the balanced power plan. Those fixed costs are #90's; the benchmark asks the all-asleep
frame to cost at most half the awake one, and the one-awake frame no more.

## Named simplifications

- **Slow creep is frozen:** an island whose bodies all stay under 0.05 m/s for 0.5 s
  sleeps, so a pile still settling by a few centimetres a minute stops where it is
  (Matt's decision). A body speeding up from rest slower than 0.1 m/s² freezes before it
  gets going: a block less than about 0.5° past its friction angle (V-RB-03 asks ±1°),
  or a box tipping very slowly over an edge. A body turning round counts its slowing
  too: a ball rolled up a 0.5° slope freezes at the top of its roll, 2 m up; at 1° it
  rolls back down.
- **One touch wakes the whole island**, however large the pile; a thrown box landing on
  a corner of a 1,000-box pile wakes it all, as in every engine studied.
- **A large heap may never sleep.** One body moving faster than 0.05 m/s keeps its whole
  island awake, and a heap shifts now and then (ADR 0032's "piles still move"): 1,000
  boxes of random sizes dropped in 100 columns end as one island of about 820 bodies,
  still awake after 40 s, a few of them moving at 0.1 to 0.9 m/s. Neat stacks and small
  piles sleep. #90's Gauss–Seidel settling is the way.
- **A woken island's own contacts come back one substep later:** for that substep its
  bodies are not held against each other. Measured, a struck stack sinks as an awake one
  does to within 0.1 mm, so no second pass of `detect` was needed.
- **Water does not wake a sleeping body** until the coupling (#92) does it.
- **Removing a support does not wake.** No body or solid can be removed yet; when Build
  mode (M6) edits solids or a tool deletes bodies, the islands they touched must be
  woken.
- **With any body awake, the fixed costs remain** (above): the hash grid is cleared and
  rebuilt over every body, and every kernel is launched over every body or patch slot,
  each substep. The active bodies are not compacted (#90).
- Islands are tested once per frame, so a body is asleep or awake for a whole frame,
  apart from waking.

## Alternatives considered

- **Persistent islands** (Box2D, PhysX): cheaper to maintain on a CPU, but the merges and
  splits are serial and our contacts are rebuilt on the GPU every substep; the
  bookkeeping would cross between them every substep.
- **Each body sleeping on its own, without islands**: a box could sleep under one still
  moving, and a stack would come apart; every engine avoids it.
- **A displacement window** (Jolt): not woken by jitter that cancels out, but a body
  speeding up slowly from rest sleeps before it gets going (above). Our resting bodies'
  recovered velocities are near zero (#101, #102), so jitter does not need the window.
- **Compacting the awake bodies into a list** (Jolt, MuJoCo Warp): saves the early exits,
  at the cost of a scan each frame and indirection in every kernel; left to #90, which
  will measure what remains.

## How we would know it is wrong

- Things freeze in mid-air, mid-slide or while visibly tipping.
- A pile wakes and pops when touched, or a woken stack jumps.
- A pile never falls asleep (watch the HUD's count), or sleeps and keeps costing.
- A stack hangs in the air after the box under it was thrown away.
