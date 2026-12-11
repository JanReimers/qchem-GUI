"""
qviz.bandpaths -- the k-paths a band plot offers for the common cells (OpenWork item 3, band dispersion; lane G 2026-12-11).

A path is a list of CORNERS in fractional reciprocal coordinates of the run's own cell (what SolidRun.bands takes) with a label each.
The high-symmetry points are stated in CARTESIAN units of 2π/a for the cubic families (Setyawan & Curtarolo 2010, the convention VASP,
QE and ASE share) and converted with the cell's own lattice vectors, k_frac_j = k_cart · a_j / 2π, so a cell's ORIENTATION and vector
order cannot mislabel a point.  The hexagonal family is stated on the reciprocal vectors and picks K by its distance from Γ, which holds
for either in-plane convention (a1, a2 at 60° or 120°).  Each path is CONNECTED (consecutive corners are joined): the library walks it
as segments, so a standard path's jumps (U|K, P|N, ...) are left out.

`guess(lattice)` names the family a cell is (its vector lengths and angles), or None: a cell outside these four (MnO's rhombohedral
AFM-II supercell, a slab) gets no preset, and the panel says so.
"""
from __future__ import annotations

import math

import numpy as np

#: The families and their paths: (label, point) with points in 2π/a Cartesian (cubic) or on (b1, b2, b3) fractions (hex, see `corners`).
CUBIC = {
    "fcc": [("Γ", (0, 0, 0)), ("X", (0, 1, 0)), ("W", (0.5, 1, 0)), ("K", (0.75, 0.75, 0)), ("Γ", (0, 0, 0)),
            ("L", (0.5, 0.5, 0.5)), ("U", (0.25, 1, 0.25)), ("W", (0.5, 1, 0)), ("L", (0.5, 0.5, 0.5)), ("K", (0.75, 0.75, 0))],
    "bcc": [("Γ", (0, 0, 0)), ("H", (0, 1, 0)), ("N", (0.5, 0.5, 0)), ("Γ", (0, 0, 0)), ("P", (0.5, 0.5, 0.5)), ("H", (0, 1, 0))],
    "sc":  [("Γ", (0, 0, 0)), ("X", (0, 0.5, 0)), ("M", (0.5, 0.5, 0)), ("Γ", (0, 0, 0)), ("R", (0.5, 0.5, 0.5)), ("X", (0, 0.5, 0))],
}
FAMILIES = ("fcc", "bcc", "sc", "hex")
NAMES = {"fcc": "fcc  Γ–X–W–K–Γ–L–U–W–L–K", "bcc": "bcc  Γ–H–N–Γ–P–H", "sc": "simple cubic  Γ–X–M–Γ–R–X",
         "hex": "hexagonal  Γ–M–K–Γ–A–L–H–A"}


def _angle(u, v) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))))))


def guess(lattice) -> str | None:
    """The family `lattice` (rows = a1, a2, a3, bohr) is, from its lengths and angles (1e-3 relative, 0.1°), or None."""
    if lattice is None:
        return None
    A = np.asarray(lattice, float)
    n = [float(np.linalg.norm(a)) for a in A]
    ang = [_angle(A[1], A[2]), _angle(A[0], A[2]), _angle(A[0], A[1])]
    eq = lambda x, y: abs(x - y) <= 1e-3 * max(abs(x), abs(y))
    near = lambda x, y: abs(x - y) <= 0.1
    if eq(n[0], n[1]) and eq(n[1], n[2]):
        if all(near(t, 60.0) for t in ang):
            return "fcc"
        if all(near(t, math.degrees(math.acos(-1.0 / 3.0))) for t in ang):
            return "bcc"
        if all(near(t, 90.0) for t in ang):
            return "sc"
    for i, j, c in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):   # hexagonal: two equal in-plane vectors at 60° or 120°, the third normal to both
        if eq(n[i], n[j]) and (near(_angle(A[i], A[j]), 60.0) or near(_angle(A[i], A[j]), 120.0)) \
                and near(_angle(A[i], A[c]), 90.0) and near(_angle(A[j], A[c]), 90.0):
            return "hex" if c == 2 else None    # the library's hexagonal cells put c last; another order is not a preset
    return None


def conventional_a(family: str, lattice) -> float:
    """The cubic cell's edge a (bohr) from its primitive vectors."""
    L = float(np.linalg.norm(np.asarray(lattice, float)[0]))
    return {"fcc": L * math.sqrt(2.0), "bcc": L * 2.0 / math.sqrt(3.0), "sc": L}[family]


def corners(family: str, lattice) -> tuple[list[list[float]], list[str]]:
    """The path's corners (fractional, on the cell's own reciprocal vectors) and labels.  Raises ValueError for an unknown family."""
    A = np.asarray(lattice, float)
    if family in CUBIC:
        a = conventional_a(family, A)
        pts, labels = [], []
        for lab, p in CUBIC[family]:
            k = np.asarray(p, float)                       # 2π/a units, so k_frac_j = (2π/a) p · a_j / 2π = p · a_j / a
            pts.append([_clean(float(np.dot(k, A[j]) / a)) for j in range(3)])
            labels.append(lab)
        return pts, labels
    if family == "hex":
        B = 2.0 * math.pi * np.linalg.inv(A).T             # rows b1, b2, b3
        bl = float(np.linalg.norm(B[0]))
        K = min(((1 / 3, 1 / 3, 0.0), (1 / 3, -1 / 3, 0.0)),
                key=lambda f: abs(float(np.linalg.norm(np.asarray(f) @ B)) - bl / math.sqrt(3.0)))
        M, Gam, Az = (0.5, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.5)
        L, H = (0.5, 0.0, 0.5), (K[0], K[1], 0.5)
        path = [("Γ", Gam), ("M", M), ("K", K), ("Γ", Gam), ("A", Az), ("L", L), ("H", H), ("A", Az)]
        return [[_clean(x) for x in p] for _, p in path], [lab for lab, _ in path]
    raise ValueError(f"no k-path preset {family!r}; known: {', '.join(FAMILIES)}")


def _clean(x: float) -> float:
    """Snap a fraction to the nearest n/d (d <= 48) the library rationalises to, dropping the float noise of the conversion."""
    for d in range(1, 49):
        n = round(x * d)
        if abs(x * d - n) < 1e-7:
            return n / d
    return x
