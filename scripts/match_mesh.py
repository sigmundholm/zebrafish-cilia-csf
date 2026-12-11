#!/usr/bin/env python3
"""Scale and move mesh A so it has the same size and position as mesh B.

Both meshes are XDMF + HDF5 files as written by meshio or DOLFINx. The result
is a copy of A in which only the point coordinates have changed,

    x' = s * x + t,

so cell numbering, facet/cell tags and any other data in A stay as they are.
No rotation is applied.

    python match_mesh.py A.xdmf B.xdmf                  # -> A_matched.xdmf / A_matched.h5
    python match_mesh.py A.xdmf B.xdmf --match volume   # match volume and centroid
    python match_mesh.py A.xdmf B.xdmf -o A_in_B.xdmf

--match bbox    (default) uniform scale from the bounding-box diagonals, then
                bounding-box centres on top of each other
--match volume  uniform scale from the volume ratio, then volume centroids on
                top of each other (triangle/tetrahedron meshes); less sensitive
                to a few stray boundary points than the bounding box
--per-axis      separate scale per axis from the bounding boxes (distorts A if
                the two models do not have the same proportions)

Requires: numpy, h5py
"""

import argparse
import itertools
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

TOPOLOGY_DIM = {"polyvertex": 0, "polyline": 1, "edge": 1, "triangle": 2, "quadrilateral": 2,
                "tetrahedron": 3, "hexahedron": 3, "wedge": 3, "pyramid": 3}
AXES = "xyz"


# --------------------------------------------------------------------------- reading

@dataclass
class HDFRef:
    """An HDF5 dataset referenced from an XDMF DataItem as "file.h5:/path"."""
    xdmf: Path
    filename: str  # as written in the XDMF (relative to the XDMF file)
    dataset: str

    @property
    def path(self):
        return self.xdmf.parent / self.filename


def hdf_ref(dataitem, xdmf):
    if dataitem is None or (dataitem.get("Format") or "XML").upper() != "HDF":
        return None
    filename, _, dataset = (dataitem.text or "").strip().partition(":")
    return HDFRef(Path(xdmf), filename, dataset)


def read_dataset(ref):
    with h5py.File(ref.path, "r") as f:
        return np.asarray(f[ref.dataset][()])


@dataclass
class Mesh:
    path: Path
    name: str
    kind: str
    tdim: int
    x: np.ndarray       # all points, padded to 3 columns
    cells: np.ndarray

    @property
    def used(self):
        return self.x[np.unique(self.cells)]


def load_mesh(path, name=None):
    """Read the highest-dimensional grid (or the grid called `name`) of an XDMF file."""
    best = None
    for g in ET.parse(path).getroot().iter("Grid"):
        topo, geom = g.find("Topology"), g.find("Geometry")
        if topo is None or geom is None:
            continue
        kind = (topo.get("TopologyType") or topo.get("Type") or "").split("_")[0].lower()
        if kind not in TOPOLOGY_DIM or (name is not None and g.get("Name") != name):
            continue
        if best is None or TOPOLOGY_DIM[kind] > best[1]:
            best = (g, TOPOLOGY_DIM[kind], kind, topo, geom)
    if best is None:
        raise SystemExit(f"{path}: no mesh grid found" + (f' with name "{name}"' if name else ""))
    g, tdim, kind, topo, geom = best
    if len(geom.findall("DataItem")) != 1:
        raise SystemExit(f"{path}: only geometry stored as one XYZ or XY array is supported")
    gref, tref = hdf_ref(geom.find("DataItem"), path), hdf_ref(topo.find("DataItem"), path)
    if gref is None or tref is None:
        raise SystemExit(f"{path}: the mesh data must be stored in HDF5, not inline XML")
    x = read_dataset(gref).astype(np.float64)
    x = np.hstack([x, np.zeros((len(x), 3 - x.shape[1]))])
    cells = read_dataset(tref).astype(np.int64)
    if cells.ndim == 1:
        cells = cells.reshape(int(topo.get("NumberOfElements")), -1)
    return Mesh(Path(path), g.get("Name", ""), kind, tdim, x, cells)


# --------------------------------------------------------------------------- measures

def bbox(mesh):
    p = mesh.used
    return p.min(axis=0), p.max(axis=0)


def volume_centroid(mesh):
    """Total volume (area for triangle meshes) and its centroid, for simplex meshes."""
    if mesh.kind == "tetrahedron":
        P = mesh.x[mesh.cells[:, :4]]
        vol = np.abs(np.linalg.det(np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0],
                                             P[:, 3] - P[:, 0]], axis=2))) / 6.0
    elif mesh.kind == "triangle":
        P = mesh.x[mesh.cells[:, :3]]
        vol = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    else:
        raise SystemExit(f"--match volume needs triangle or tetrahedron meshes, not {mesh.kind}; "
                         "use --match bbox")
    return vol.sum(), (vol[:, None] * P.mean(axis=1)).sum(axis=0) / vol.sum()


def vec(v):
    return "(" + " ".join(f"{c:.6g}" for c in v) + ")"


def axis_ratios(ext_a, ext_b, perm=(0, 1, 2)):
    """B/A extent ratios on the axes where both meshes have a size, with A's axes permuted."""
    ea = ext_a[list(perm)]
    tiny = 1e-12 * max(np.linalg.norm(ext_a), np.linalg.norm(ext_b))
    ok = (ea > tiny) & (ext_b > tiny)
    return ext_b[ok] / ea[ok]


def spread(r):
    return r.max() / r.min() - 1.0 if len(r) else 0.0


def describe(label, mesh):
    lo, hi = bbox(mesh)
    print(f'{label}: {mesh.path} (grid "{mesh.name}", {len(mesh.cells)} {mesh.kind} cells, '
          f"{len(np.unique(mesh.cells))} points)")
    print(f"    bounding box {vec(lo)} {vec(hi)}")
    print(f"    size         {vec(hi - lo)}")
    if mesh.kind in ("triangle", "tetrahedron"):
        v, c = volume_centroid(mesh)
        print(f"    {'volume' if mesh.tdim == 3 else 'area':<12} {v:.6g}, centroid {vec(c)}")
    return lo, hi


# --------------------------------------------------------------------------- writing

def write_transformed(src, out, s, t):
    """Copy src.xdmf and its HDF5 files to out, applying x' = s*x + t to all point coordinates."""
    root = ET.parse(src).getroot()
    all_refs = [r for r in (hdf_ref(d, src) for d in root.iter("DataItem")) if r is not None]
    geom_refs = {(r.filename, r.dataset): r for r in
                 (hdf_ref(d, src) for g in root.iter("Geometry") for d in g.findall("DataItem"))
                 if r is not None}
    filenames = sorted({r.filename for r in all_refs})
    if len(filenames) == 1:
        new_names = {filenames[0]: out.with_suffix(".h5").name}
    else:
        new_names = {f: f"{out.stem}_{Path(f).stem}.h5" for f in filenames}
    for f, new in new_names.items():
        target = out.parent / new
        if target.resolve() == (src.parent / f).resolve():
            raise SystemExit(f"Refusing to overwrite the input file {target}")
        shutil.copyfile(src.parent / f, target)

    for (filename, dataset) in geom_refs:
        with h5py.File(out.parent / new_names[filename], "r+") as f:
            d = f[dataset]
            x = np.asarray(d[()], dtype=np.float64)
            g = x.shape[1]
            d[...] = x * s[:g] + t[:g]

    text = src.read_text()
    for f, new in new_names.items():
        text = re.sub(r"(>\s*)" + re.escape(f) + ":", lambda m: m.group(1) + new + ":", text)
    out.write_text(text)
    return [out.parent / n for n in new_names.values()]


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Scale and translate mesh A to the size and position of mesh B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("a", type=Path, help="mesh to transform (.xdmf)")
    parser.add_argument("b", type=Path, help="reference mesh (.xdmf)")
    parser.add_argument("-o", "--output", type=Path, help="output .xdmf (default: <A>_matched.xdmf)")
    parser.add_argument("--match", choices=("bbox", "volume"), default="bbox",
                        help="what to match: bounding box or volume and centroid")
    parser.add_argument("--per-axis", action="store_true",
                        help="scale each axis separately (bbox only; may distort A)")
    parser.add_argument("--name-a", help="grid name of the mesh in A (default: auto-detect)")
    parser.add_argument("--name-b", help="grid name of the mesh in B (default: auto-detect)")
    args = parser.parse_args()
    if args.per_axis and args.match != "bbox":
        parser.error("--per-axis only works with --match bbox")

    A = load_mesh(args.a, args.name_a)
    B = load_mesh(args.b, args.name_b)
    if A.tdim != B.tdim:
        print(f"Warning: A is made of {A.kind} cells and B of {B.kind} cells.")
    loA, hiA = describe("A", A)
    loB, hiB = describe("B", B)
    extA, extB = hiA - loA, hiB - loB

    if args.match == "bbox":
        cA, cB = 0.5 * (loA + hiA), 0.5 * (loB + hiB)
        if args.per_axis:
            tiny = 1e-12 * np.linalg.norm(extA)
            s = np.where(extA > tiny, extB / np.where(extA > tiny, extA, 1.0), 1.0)
        else:
            s = np.full(3, np.linalg.norm(extB) / np.linalg.norm(extA))
    else:
        vA, cA = volume_centroid(A)
        vB, cB = volume_centroid(B)
        s = np.full(3, (vB / vA) ** (1.0 / A.tdim))
    t = cB - s * cA

    # Do the two models have the same proportions in the same orientation?
    r = axis_ratios(extA, extB)
    if spread(r) > 0.01:
        print(f"\nWarning: the size ratios B/A differ between the axes: {vec(r)}.")
        perms = sorted(itertools.permutations(range(3)), key=lambda p: spread(axis_ratios(extA, extB, p)))
        best = perms[0]
        if best != (0, 1, 2) and spread(axis_ratios(extA, extB, best)) < 0.01:
            print(f"    A's {', '.join(AXES[i] for i in best)} sizes match B's x, y, z sizes, so the "
                  "models look rotated relative to each other (e.g. a Y-up vs Z-up export). "
                  "This script only scales and translates.")
        elif not args.per_axis:
            print("    The models do not have the same proportions; check that they really are the same "
                  "model (or use --per-axis).")

    print(f"\nTransform ({args.match}{', per axis' if args.per_axis else ''}): x' = s * x + t")
    print(f"    s = {s[0]:.10g}" if np.all(s == s[0]) else f"    s = {vec(s)}")
    print(f"    t = {vec(t)}")

    # Check the result before writing it.
    A.x = A.x * s + t
    loR, hiR = bbox(A)
    diag = np.linalg.norm(extB)
    dev = max(np.abs(loR - loB).max(), np.abs(hiR - hiB).max()) / diag
    print(f"\nResult: bounding box {vec(loR)} {vec(hiR)}")
    print(f"    largest bounding-box mismatch with B: {dev:.3g} of B's diagonal")
    if A.kind in ("triangle", "tetrahedron") and B.kind == A.kind:
        vR, cR = volume_centroid(A)
        vB, cB2 = volume_centroid(B)
        print(f"    volume ratio to B: {vR / vB:.6g}, centroid offset: "
              f"{np.linalg.norm(cR - cB2) / diag:.3g} of B's diagonal")

    output = args.output or args.a.with_name(args.a.stem + "_matched.xdmf")
    output.parent.mkdir(parents=True, exist_ok=True)
    h5_files = write_transformed(args.a, output, s, t)
    print(f"\nWrote {output} and {', '.join(str(p) for p in h5_files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
