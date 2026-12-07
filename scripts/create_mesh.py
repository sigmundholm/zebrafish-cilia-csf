#!/usr/bin/env python3
"""Tetrahedralize a closed STL surface with wildmeshing (fTetWild) and write
the volume mesh as XDMF (+ HDF5) for FEniCS / FEniCSx.

Examples
--------
    python stl_to_xdmf.py part.stl part.xdmf
    python stl_to_xdmf.py part.stl part.xdmf --edge-length 0.5
    python stl_to_xdmf.py part.stl part.xdmf --scale 1e-3 --epsilon 1e-4

Reading the mesh
----------------
FEniCSx (dolfinx):
    from mpi4py import MPI
    from dolfinx.io import XDMFFile
    with XDMFFile(MPI.COMM_WORLD, "part.xdmf", "r") as f:
        mesh = f.read_mesh(name="Grid")

Legacy FEniCS (dolfin):
    from dolfin import Mesh, XDMFFile
    mesh = Mesh()
    with XDMFFile("part.xdmf") as f:
        f.read(mesh)

Requires: numpy, meshio, h5py, wildmeshing 0.4.x (the old fTetWild bindings;
wildmeshing >= 2.0 is a different package with a different API)
    pip install "wildmeshing==0.4.1" meshio h5py
"""

import argparse
from pathlib import Path

import meshio
import numpy as np
import wildmeshing as wm

if not hasattr(wm, "Tetrahedralizer"):
    raise SystemExit("This script needs wildmeshing 0.4.x: pip install 'wildmeshing==0.4.1'")


def read_surface(path, scale=1.0):
    """Read an STL (or any surface meshio understands) as float64 vertices and int32 triangles."""
    surf = meshio.read(path)
    tris = [block.data for block in surf.cells if block.type == "triangle"]
    if not tris:
        raise SystemExit(f"{path}: no triangles found")
    V = np.asarray(surf.points, dtype=np.float64)[:, :3] * scale
    F = np.ascontiguousarray(np.vstack(tris), dtype=np.int32)
    return V, F


def enclosed_volume(V, F):
    """Signed volume enclosed by a closed triangle surface (> 0 if normals point outwards)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0


def tetrahedralize(V, F, *, edge_length_r, epsilon, stop_quality, max_its, fix_orientation=False):
    """Run fTetWild on the surface (V, F) and return tet vertices and connectivity."""
    tetra = wm.Tetrahedralizer(
        stop_quality=stop_quality,
        max_its=max_its,
        epsilon=epsilon,
        edge_length_r=edge_length_r,
    )
    tetra.set_mesh(V, F)
    tetra.tetrahedralize()
    kwargs = {"correct_surface_orientation": True} if fix_orientation else {}
    # Older wildmeshing versions return (V, T), newer ones (V, T, tags).
    result = tetra.get_tet_mesh(**kwargs)
    return np.asarray(result[0], dtype=np.float64), np.asarray(result[1], dtype=np.int64)


def clean_tets(V, T):
    """Drop unreferenced vertices and make every tetrahedron positively oriented."""
    used, inverse = np.unique(T.ravel(), return_inverse=True)
    V = V[used]
    T = inverse.reshape(-1, 4).astype(np.int64)
    a, b, c, d = (V[T[:, i]] for i in range(4))
    vol6 = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    flip = vol6 < 0
    T[flip] = T[flip][:, [0, 1, 3, 2]]
    return V, T, np.abs(vol6) / 6.0


def tet_quality(V, T, vol):
    """6*sqrt(2)*volume / rms_edge_length**3: 1 for a regular tet, -> 0 for slivers."""
    P = V[T]
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    l_rms = np.sqrt(sum(((P[:, j] - P[:, i]) ** 2).sum(axis=1) for i, j in pairs) / 6.0)
    return 6.0 * np.sqrt(2.0) * vol / l_rms**3


def main():
    parser = argparse.ArgumentParser(
        description="Tetrahedralize an STL surface with wildmeshing and write XDMF for FEniCS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="input surface mesh (.stl)")
    parser.add_argument("output", type=Path, nargs="?", help="output .xdmf (default: input name with .xdmf)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--edge-length", type=float,
                      help="target edge length in output units (after --scale)")
    size.add_argument("--edge-length-r", type=float, default=0.05,
                      help="target edge length relative to the bounding-box diagonal")
    parser.add_argument("--epsilon", type=float, default=1e-3,
                        help="allowed deviation from the surface, relative to the bounding-box diagonal")
    parser.add_argument("--stop-quality", type=float, default=10,
                        help="stop optimizing when the worst tet AMIPS energy is below this (lower = better, slower)")
    parser.add_argument("--max-its", type=int, default=80, help="maximum optimization iterations")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="scale factor applied to the STL coordinates, e.g. 1e-3 for mm -> m")
    parser.add_argument("--fix-orientation", action="store_true",
                        help="let fTetWild repair inconsistently oriented triangles")
    args = parser.parse_args()

    output = args.output or args.input.with_suffix(".xdmf")
    output.parent.mkdir(parents=True, exist_ok=True)

    V, F = read_surface(args.input, args.scale)
    lo, hi = V.min(axis=0), V.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    print(f"Surface: {len(V)} vertices, {len(F)} triangles")
    print(f"Bounding box: {lo} -> {hi} (diagonal {diag:.6g})")

    vol_surface = enclosed_volume(V, F)
    if vol_surface < 0:
        print("Triangle normals point inwards; flipping them.")
        F = np.ascontiguousarray(F[:, [0, 2, 1]])
        vol_surface = -vol_surface

    edge_length_r = args.edge_length / diag if args.edge_length else args.edge_length_r
    print(f"Target edge length: {edge_length_r * diag:.6g} (edge_length_r = {edge_length_r:.4g})")

    VT, TT = tetrahedralize(
        V, F,
        edge_length_r=edge_length_r,
        epsilon=args.epsilon,
        stop_quality=args.stop_quality,
        max_its=args.max_its,
        fix_orientation=args.fix_orientation,
    )
    if len(TT) == 0:
        raise SystemExit("No tetrahedra were generated. Is the STL closed? Try --fix-orientation.")

    VT, TT, vol = clean_tets(VT, TT)
    q = tet_quality(VT, TT, vol)

    meshio.write(output, meshio.Mesh(points=VT, cells=[("tetra", TT)]))

    rel = abs(vol.sum() - vol_surface) / vol_surface if vol_surface > 0 else float("nan")
    print(f"Volume mesh: {len(VT)} vertices, {len(TT)} tetrahedra")
    print(f"Volume: {vol.sum():.6g} (STL encloses {vol_surface:.6g}, rel. diff {rel:.2e})")
    print(f"Quality (1 = regular tet): min {q.min():.3f}, mean {q.mean():.3f}")
    print(f"Wrote {output} and {output.with_suffix('.h5')}")


if __name__ == "__main__":
    main()
