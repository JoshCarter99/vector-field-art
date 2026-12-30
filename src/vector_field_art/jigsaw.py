"""The wide-tab hexagon and standard-height internal brace from trial R008-C004."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon

# Local millimetres along each hinge and into the folded base, at trial size.
# Scale all mating contours together to preserve their mitres and clearances.
SIDE = 23.19298509944611
START = 0.47
EAR = np.array([(0, 0), (1.604701, 2), (2.795212, 4), (5.5, 4), (5.5, 0)])
SHOULDER = np.array(
    [
        (0, 0),
        (1.604701, 2),
        (2.880778, 4.141775),
        (1.179025, 7.089298),
        (2.281956, 7.726076),
        (10.556657, 4.993873),
        (18.018717, 9.302095),
        (21.577729, 7.257706),
        (20.256948, 4.705366),
        (SIDE - 1.604701, 2),
        (SIDE, 0),
    ]
)
FLANK = np.array(
    [
        (6.1, 0),
        (6.074935, 8.782095),
        (11.308253, 5.760638),
        (18.555142, 7.343972),
        (22.642675, 1.318261),
        (SIDE, 0),
    ]
)
HALF = np.array(
    [
        (6.1, 0),
        (6.1, 6.085714),
        (SIDE / 2 - 12, 11.885714),
        (SIDE / 2 - 12, 26.785714),
        (SIDE / 2 - 6.9, 32.385714),
        (SIDE / 2 - 10.2, 39.321429),
    ]
)


def _mirror(path: np.ndarray) -> np.ndarray:
    return [SIDE, 0] + path[::-1] * [-1, 1]


def pattern(hinge: int) -> dict[str, tuple[int, np.ndarray]]:
    """Return the nine independently hinged parts, indexed around the base."""
    anchor = (hinge + 3) % 6
    return {
        f"base_{anchor}": (anchor, np.vstack([HALF, _mirror(HALF)])),
        "support_left": (anchor, EAR),
        "support_right": (anchor, _mirror(EAR)),
        f"base_{(hinge + 4) % 6}": ((hinge + 4) % 6, SHOULDER),
        f"base_{(hinge + 2) % 6}": ((hinge + 2) % 6, _mirror(SHOULDER)),
        f"base_{(hinge + 5) % 6}": ((hinge + 5) % 6, FLANK),
        "support_near_left": ((hinge + 5) % 6, EAR),
        f"base_{(hinge + 1) % 6}": ((hinge + 1) % 6, _mirror(FLANK)),
        "support_near_right": ((hinge + 1) % 6, _mirror(EAR)),
    }


def brace_parts(
    vertices: np.ndarray, seam: int, tip: float, minimum: float, target: float, clearance: float
) -> dict[str, np.ndarray] | None:
    """Unroll the repeated face, diagonal partition and reverse-fold glue foot.

    A and B are actual attachment lines on opposite faces, 0.55 mm from
    their corners. Each ray starts at the ideal apex. Only the partition
    starts partway down. Its support lip ends 0.28 mm inside the base plane.
    """
    base = vertices[:6] - vertices[6]
    height = -base[0, 2]
    if height <= 1.45 / (1 - START):
        return None
    inner = (seam - 1) % 6
    across = (inner + 3) % 6

    def attachment(side: int) -> np.ndarray:
        edge = base[(side + 1) % 6] - base[side]
        return base[side] + 0.55 * edge / np.linalg.norm(edge)

    def unfold(ray: np.ndarray, first: np.ndarray, other: np.ndarray) -> np.ndarray:
        length = np.linalg.norm(ray)
        unit = ray / length
        x = np.dot(first, other) / length
        y = np.linalg.norm(other - x * first / length)
        return x * unit + y * np.array([unit[1], -unit[0]])

    start = np.array([np.linalg.norm(base[seam]), 0.0])
    a, b = attachment(inner), attachment(across)
    left = unfold(start, base[seam], a)
    right = unfold(left, a, b)
    t = 1 - 1.45 / height
    lip = 1 - 0.28 / height

    def between(fraction: float) -> np.ndarray:
        return (1 - fraction) * left + fraction * right

    duplicate = np.array(
        [
            tip * start / np.linalg.norm(start),
            t * start,
            t * left,
            tip * left / np.linalg.norm(left),
        ]
    )
    if not tip:
        duplicate = duplicate[:3]
    partition = np.array(
        [
            START * left,
            t * left,
            t * between(0.13),
            lip * between(0.16),
            lip * between(0.84),
            t * between(0.87),
            t * right,
            START * right,
        ]
    )
    # Fit the foot against the actual receiving triangle, even for high leans.
    unit = right / np.linalg.norm(right)
    normal = np.array([unit[1], -unit[0]])
    far = unfold(right, b, base[(across + 1) % 6])
    receiver = Polygon([[0.0, 0.0], right, far])
    lo, hi = START + 0.046, t - 0.049
    if (hi - lo) * np.linalg.norm(right) < 2 * minimum:
        return None
    for depth in (target, 0.85 * target, 0.65 * target, minimum):
        if depth < minimum:
            continue
        shoulder = np.array([hi * right, lo * right]) + depth * normal
        foot = np.array([t * right, *shoulder, START * right])
        if (
            receiver.buffer(1e-7).covers(Polygon(foot))
            and receiver.exterior.distance(LineString(shoulder)) >= clearance - 1e-6
        ):
            return {f"apex_{seam}": duplicate, "partition": partition, "brace_foot": foot}
    return None
