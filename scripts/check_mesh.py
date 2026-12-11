import argparse
from pathlib import Path

import numpy as np
from mpi4py import MPI
import dolfinx as dfx


def read_mesh(filename: str) -> dfx.mesh.Mesh:
    """Read a mesh from a file and return a DOLFINx mesh object."""
    if filename.endswith(".xdmf"):
        with dfx.io.XDMFFile(MPI.COMM_WORLD, filename, "r") as xdmf:
            try:
                mesh = xdmf.read_mesh(name="Grid")
            except RuntimeError:
                mesh = xdmf.read_mesh()  # name="Grid")
            return mesh
    else:
        raise ValueError(f"Unsupported file format: {filename}")


def num_cells(mesh):
    """Return the number of cells in the mesh."""
    return mesh.topology.index_map(mesh.topology.dim).size_local


def check_h(mesh):
    """Check the minimum and maximum cell size (h) in the mesh."""
    # h = dfx.fem.estimate_cell_sizes(mesh)

    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local
    cells = np.arange(num_cells, dtype=np.int32)
    h = dfx.cpp.mesh.h(mesh._cpp_object, tdim, cells)
    min_h = h.min()
    max_h = h.max()
    return min_h, max_h


def main():
    parser = argparse.ArgumentParser(
        description="Check mesh properties.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="input surface mesh (.stl)")
    args = parser.parse_args()

    mesh = read_mesh(str(args.input))

    print(f"Number of cells in the mesh: {num_cells(mesh)}")

    min_h, max_h = check_h(mesh)
    print("Cell size (h) statistics:")
    print(f" - Minimum cell size (h): {min_h:.6g}")
    print(f" - Maximum cell size (h): {max_h:.6g}")
    print(f" - Ratio of max to min cell size: {max_h/min_h:.6g}")


if __name__ == "__main__":
    main()
