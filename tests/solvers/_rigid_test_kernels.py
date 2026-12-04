"""Warp kernels the rigid-body tests launch (#90).

pyright cannot type Warp's kernel maths (its stubs do not cover vectors and quaternions
in kernels), so this kernel-only module relaxes those rules, as `_kernels.py` does.
"""

# pyright: reportOperatorIssue=false, reportCallIssue=false, reportArgumentType=false
# pyright: reportGeneralTypeIssues=false, reportAssignmentType=false, reportIndexIssue=false

import warp as wp

from entropy.solvers.rigid import _kernels as _k


@wp.kernel
def static_reach(
    starts_m: wp.array(dtype=wp.vec3),
    centres_m: wp.array(dtype=wp.vec3),
    orientation: wp.array(dtype=wp.quat),
    shapes: wp.array(dtype=wp.int32),
    sizes_m: wp.array(dtype=wp.vec3),
    bounds_m: wp.array(dtype=float),
    signs: wp.array(dtype=wp.vec3),
    box_centres: wp.array(dtype=wp.vec3),
    box_halves: wp.array(dtype=wp.vec3),
    tank_lows: wp.array(dtype=wp.vec3),
    tank_highs: wp.array(dtype=wp.vec3),
    tank_walls: wp.array(dtype=float),
    plane_points: wp.array(dtype=wp.vec3),
    plane_normals: wp.array(dtype=wp.vec3),
    far: wp.array(dtype=wp.int32),
    near: wp.array(dtype=wp.int32),
):
    """Body i, moving from starts_m[i] to centres_m[i]: whether `_far_from_solids` sets it
    aside, and whether any of its samples meets a static plane within `TOUCH_M` or its
    bounding sphere reaches a static box (whose edges it could then touch)."""
    i = wp.tid()
    x0 = starts_m[i]
    x = centres_m[i]
    q = orientation[i]
    if _k._far_from_solids(x0, x, bounds_m[i], box_centres, box_halves, tank_lows, tank_highs,
                           tank_walls, plane_points, plane_normals):  # fmt: skip
        far[i] = 1
    candidates = plane_points.shape[0] + box_centres.shape[0] + 6 * tank_lows.shape[0]
    for k in range(_k._samples(shapes[i], sizes_m[i])):
        sample = _k._sample(shapes[i], sizes_m[i], k, signs)
        local = wp.quat_rotate(q, wp.vec3(sample[0], sample[1], sample[2]))
        for c in range(candidates):
            plane = _k._plane(c, x0 + local, x + local, sample[3], box_centres, box_halves,
                              tank_lows, tank_highs, tank_walls, plane_points,
                              plane_normals)  # fmt: skip
            n = wp.vec3(plane[0], plane[1], plane[2])
            if wp.length(n) > 0.0:  # noqa: SIM102 (Warp)
                if sample[3] + plane[3] - wp.dot(x + local, n) > -_k.TOUCH_M:
                    near[i] = 1
    for b in range(box_centres.shape[0]):
        gap = wp.max(wp.abs(x - box_centres[b]) - box_halves[b], wp.vec3(0.0, 0.0, 0.0))
        if wp.length(gap) <= bounds_m[i] + _k.TOUCH_M:
            near[i] = 1


@wp.kernel
def pair_reach(
    position_m: wp.array(dtype=wp.vec3),
    orientation: wp.array(dtype=wp.quat),
    shapes: wp.array(dtype=wp.int32),
    sizes_m: wp.array(dtype=wp.vec3),
    signs: wp.array(dtype=wp.vec3),
    apart: wp.array(dtype=wp.int32),
    touching: wp.array(dtype=wp.int32),
):
    """Pair p, bodies 2p and 2p + 1: whether `_apart` sets it apart, and whether any
    sample of either body sinks into the other."""
    p = wp.tid()
    a = 2 * p
    b = 2 * p + 1
    if _k._apart(position_m[a], orientation[a], shapes[a], sizes_m[a],
                 position_m[b], orientation[b], shapes[b], sizes_m[b]):  # fmt: skip
        apart[p] = 1
    none = wp.vec3(0.0, 0.0, 0.0)
    for side in range(2):
        s = a
        o = b
        if side == 1:
            s = b
            o = a
        for k in range(_k._samples(shapes[s], sizes_m[s])):
            sample = _k._sample(shapes[s], sizes_m[s], k, signs)
            offset = wp.quat_rotate(orientation[s], wp.vec3(sample[0], sample[1], sample[2]))
            hit = _k._sink(position_m[s] + offset, sample[3], position_m[o], orientation[o], none,
                           shapes[o], sizes_m[o], none)  # fmt: skip
            if hit[3] > 0.0:
                touching[p] = 1
