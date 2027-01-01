"""
qviz.symmetry -- the symmetry a structure HAS, as the library detects it (qchem_py.point_group / space_group).

DETECTED, never imposed: what the positions (and, for a crystal, the site moments) allow.  Whether the SCF is then
blocked by it is a separate, stated choice in the spec (accuracy.scf.impose_symmetry); a user may impose a subgroup of
what is detected, never more.

The library names a crystal's CLASS (one of the 32) by its Schoenflies symbol; the Hermann-Mauguin one is added here.  With
the signs of the site moments the answer is the SPIN-PRESERVING subgroup (the unitary half of the Shubnikov group; the
moment-flipping half is not named here).
"""
from __future__ import annotations

from .spec import RunSpec

#: the 32 crystal classes: Schoenflies (the library's name) -> Hermann-Mauguin
_HERMANN_MAUGUIN = {
    "C1": "1", "Ci": "-1", "C2": "2", "Cs": "m", "C2h": "2/m", "D2": "222", "C2v": "mm2", "D2h": "mmm", "C4": "4",
    "S4": "-4", "C4h": "4/m", "D4": "422", "C4v": "4mm", "D2d": "-42m", "D4h": "4/mmm", "C3": "3", "S6": "-3",
    "D3": "32", "C3v": "3m", "D3d": "-3m", "C6": "6", "C3h": "-6", "C6h": "6/m", "D6": "622", "C6v": "6mm",
    "D3h": "-6m2", "D6h": "6/mmm", "T": "23", "Th": "m-3", "O": "432", "Td": "-43m", "Oh": "m-3m",
}


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def detected(spec: RunSpec, qc) -> list[str]:
    """What the library detects for `spec`'s structure, as lines for the Structure tab; `qc` is the qchem_py module (None:
    one line saying detection needs it)."""
    if qc is None:
        return ["detection needs the qchem_py extension (QCHEM_BUILD)"]
    st = spec.structure
    try:
        if st.kind == "atom":
            return ["O(3) -- a spherical atom (the radial facade blocks by l, m analytic)"]
        if st.kind == "molecule":
            if len(st.sites) == 1:
                return ["O(3) -- a spherical atom (the SCF blocks by D2h)"]
            g = qc.point_group([s.Z for s in st.sites], [x for s in st.sites for x in s.xyz])
            return [f"{g['symbol']}  point group" + (f", order {g['order']}" if g["order"] else "")
                    + f"  (the SCF blocks by {g['abelian']})"]
        L = [x for row in st.lattice_bohr for x in row]
        frac = [x for s in st.sites for x in s.frac]
        out = []

        def line(what: str, **moments) -> str:
            g = qc.space_group(L, [s.Z for s in st.sites], frac, **moments)
            name = f"class {_HERMANN_MAUGUIN.get(g['symbol'], '?')} ({g['symbol']})"
            return f"{what}: {g['order']} operations, {name}, {'symmorphic' if g['symmorphic'] else 'non-symmorphic'}"
        out.append(line("space group"))
        m = spec.physics.spin.site_moments
        if spec.physics.spin.polarized and m and any(m):
            out.append(line("with the site moments (spin-preserving)", moments=[_sign(x) for x in m]))
        return out
    except Exception as e:                            # noqa: BLE001 -- a readout, never a crash
        return [f"detection failed: {e}"]
