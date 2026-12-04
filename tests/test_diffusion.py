"""Tests for ``diffusion_problem`` (SIPG / implicit Euler diffusion solver).

The unit tests run on a small unit-cube mesh and replace the ventricle
region of interest (ROI) with the slab ``x <= 0.25``, so they need no mesh
files and take seconds. Instead of stored reference numbers they check
properties that hold exactly for this discretisation (DG-SIPG in space,
implicit Euler in time, Dirichlet data on every dof of the ROI cells, no
exterior-facet terms, i.e. zero-flux outer boundary):

* the ROI holds exactly ``photoconversion_curve(t)`` after each step,
* with D = 0 nothing leaves the ROI; with D > 0 concentration spreads out,
* total concentration and the mass outside the ROI grow from step 1 to 2,
* a larger diffusion coefficient moves more mass out of the ROI.

The test marked ``slow`` runs the solver on the real ventricle mesh with the
real ROI tagging, and is skipped when that mesh is not in the repository.

All checks are MPI-safe: run with ``mpirun -n 2 python -m pytest``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
import ufl
import dolfinx as dfx
from mpi4py import MPI

# ---------------------------------------------------------------------------
# Parameters mirrored from diffusion_problem().
# Update these if you change the hard-coded values inside the solver.
# ---------------------------------------------------------------------------
FREQUENCY = 2.22             # cardiac frequency [Hz]
PERIOD    = 1 / FREQUENCY    # cardiac period [s]
T_END     = 1900 * PERIOD    # simulation end time [s]
DT        = PERIOD / 20      # time step [s]
C_TILDE   = 1.0
A_GROWTH  = 65.0

D_VALUE = 2e-6               # value used in the solver's __main__ block


def photoconversion(t: float) -> float:
    """Expected Dirichlet value in the ROI at time ``t``."""
    return C_TILDE * np.log(1 + t / A_GROWTH) / np.log(1 + T_END / A_GROWTH)


# ---------------------------------------------------------------------------
# Stand-in for utilities.mesh.create_ventricle_volumes_meshtags
# ---------------------------------------------------------------------------
ROI_TAG   = 1
ROI_X_MAX = 0.25


def slab_roi_meshtags(mesh: dfx.mesh.Mesh):
    """Tag every cell in the slab ``x <= ROI_X_MAX`` as the ROI.

    Returns ``(meshtags, tags)`` with the same structure as the real
    ``create_ventricle_volumes_meshtags``.
    """
    tdim = mesh.topology.dim
    cells = dfx.mesh.locate_entities(mesh, tdim, lambda x: x[0] <= ROI_X_MAX + 1e-10)
    values = np.full(cells.size, ROI_TAG, dtype=np.int32)
    return dfx.mesh.meshtags(mesh, tdim, cells, values), [ROI_TAG]


# ---------------------------------------------------------------------------
# MPI-safe helpers
# ---------------------------------------------------------------------------
def all_ranks(flag: bool, comm: MPI.Comm) -> bool:
    """True only if ``flag`` is True on every rank (keeps ranks in step)."""
    return comm.allreduce(int(bool(flag)), op=MPI.MIN) == 1


def integrate(expr, comm: MPI.Comm) -> float:
    local = dfx.fem.assemble_scalar(dfx.fem.form(expr))
    return comm.allreduce(local, op=MPI.SUM)


def global_abs_max(values: np.ndarray, comm: MPI.Comm) -> float:
    local = float(np.abs(values).max()) if values.size else 0.0
    return comm.allreduce(local, op=MPI.MAX)


# ---------------------------------------------------------------------------
# Running the solver
# ---------------------------------------------------------------------------
@dataclass
class Run:
    mesh: dfx.mesh.Mesh
    k: int
    c1: dfx.fem.Function        # concentration after the first time step
    c2: dfx.fem.Function        # concentration after the second time step
    roi_cells: dfx.mesh.MeshTags
    roi_tag: int
    roi_dofs: np.ndarray        # local dof indices inside the ROI
    outside_dofs: np.ndarray    # local dof indices outside the ROI

    @property
    def comm(self) -> MPI.Comm:
        return self.mesh.comm

    def total(self, c: dfx.fem.Function) -> float:
        """Integral of c over the whole domain."""
        return integrate(c * ufl.Measure("dx", domain=self.mesh), self.comm)

    def mass_outside_roi(self, c: dfx.fem.Function) -> float:
        """Integral of c over the cells outside the ROI."""
        V0 = dfx.fem.functionspace(self.mesh, ("DG", 0))
        in_roi = dfx.fem.Function(V0)
        tdim = self.mesh.topology.dim
        roi_cell_dofs = dfx.fem.locate_dofs_topological(V0, tdim, self.roi_cells.find(self.roi_tag))
        in_roi.x.array[roi_cell_dofs] = 1.0
        return integrate((1 - in_roi) * c * ufl.Measure("dx", domain=self.mesh), self.comm)


def run_solver(solver, mesh, k, D_value, roi_function=None) -> Run:
    """Call ``solver.diffusion_problem``; if ``roi_function`` is given it
    replaces ``create_ventricle_volumes_meshtags`` for the duration of the call."""
    with pytest.MonkeyPatch.context() as mp:
        if roi_function is not None:
            mp.setattr(solver, "create_ventricle_volumes_meshtags", roi_function)
        c1, c2 = solver.diffusion_problem(mesh, k, D_value)
        roi_cells, roi_tags = solver.create_ventricle_volumes_meshtags(mesh=mesh)

    roi_tag = roi_tags[0]
    tdim = mesh.topology.dim
    roi_dofs = dfx.fem.locate_dofs_topological(c1.function_space, tdim, roi_cells.find(roi_tag))
    all_dofs = np.arange(c1.x.array.size, dtype=roi_dofs.dtype)
    outside_dofs = np.setdiff1d(all_dofs, roi_dofs)
    return Run(mesh, k, c1, c2, roi_cells, roi_tag, roi_dofs, outside_dofs)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def unit_cube() -> dfx.mesh.Mesh:
    return dfx.mesh.create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)


@pytest.fixture(scope="module", params=[1, 2], ids=["DG1", "DG2"])
def cube_run(request, solver, unit_cube) -> Run:
    """One solver run per polynomial degree, shared by the tests below."""
    return run_solver(solver, unit_cube, k=request.param, D_value=D_VALUE,
                      roi_function=slab_roi_meshtags)


# ---------------------------------------------------------------------------
# Unit tests on the unit cube
# ---------------------------------------------------------------------------
def test_returns_two_dg_functions_of_degree_k(cube_run):
    c1, c2 = cube_run.c1, cube_run.c2
    assert isinstance(c1, dfx.fem.Function) and isinstance(c2, dfx.fem.Function)
    assert c1 is not c2
    assert c2.function_space is c1.function_space

    # A discontinuous P_k space has exactly comb(k + d, d) dofs per simplex
    # cell and no dofs shared between cells.
    V = c1.function_space
    tdim = cube_run.mesh.topology.dim
    num_cells = cube_run.mesh.topology.index_map(tdim).size_global
    num_dofs = V.dofmap.index_map.size_global * V.dofmap.index_map_bs
    assert num_dofs == num_cells * math.comb(cube_run.k + tdim, tdim)


def test_roi_is_not_empty(cube_run):
    # Guards the other tests against passing vacuously.
    assert cube_run.comm.allreduce(cube_run.roi_dofs.size, op=MPI.SUM) > 0
    assert cube_run.comm.allreduce(cube_run.outside_dofs.size, op=MPI.SUM) > 0


def test_solutions_are_finite(cube_run):
    ok = np.isfinite(cube_run.c1.x.array).all() and np.isfinite(cube_run.c2.x.array).all()
    assert all_ranks(ok, cube_run.comm)


def test_roi_holds_photoconversion_value(cube_run):
    r = cube_run
    ok1 = np.allclose(r.c1.x.array[r.roi_dofs], photoconversion(DT), rtol=1e-10, atol=0.0)
    assert all_ranks(ok1, r.comm), "ROI value after step 1 != photoconversion_curve(dt)"
    ok2 = np.allclose(r.c2.x.array[r.roi_dofs], photoconversion(2 * DT), rtol=1e-10, atol=0.0)
    assert all_ranks(ok2, r.comm), "ROI value after step 2 != photoconversion_curve(2*dt)"


def test_concentration_diffuses_out_of_roi(cube_run):
    r = cube_run
    spread = global_abs_max(r.c1.x.array[r.outside_dofs], r.comm)
    assert spread > 1e-3 * photoconversion(DT)


def test_total_concentration_grows(cube_run):
    m1, m2 = cube_run.total(cube_run.c1), cube_run.total(cube_run.c2)
    assert 0.0 < m1 < m2


def test_mass_outside_roi_is_positive_and_grows(cube_run):
    m1 = cube_run.mass_outside_roi(cube_run.c1)
    m2 = cube_run.mass_outside_roi(cube_run.c2)
    assert 0.0 < m1 < m2


def test_without_diffusion_nothing_leaves_roi(solver, unit_cube):
    r = run_solver(solver, unit_cube, k=1, D_value=0.0, roi_function=slab_roi_meshtags)

    outside = max(global_abs_max(r.c1.x.array[r.outside_dofs], r.comm),
                  global_abs_max(r.c2.x.array[r.outside_dofs], r.comm))
    assert outside <= 1e-10 * photoconversion(2 * DT)

    ok = (np.allclose(r.c1.x.array[r.roi_dofs], photoconversion(DT), rtol=1e-10, atol=0.0)
          and np.allclose(r.c2.x.array[r.roi_dofs], photoconversion(2 * DT), rtol=1e-10, atol=0.0))
    assert all_ranks(ok, r.comm)


def test_faster_diffusion_moves_more_mass_out_of_roi(solver, unit_cube):
    masses = []
    for D in (2e-7, 2e-6, 2e-5):
        r = run_solver(solver, unit_cube, k=1, D_value=D, roi_function=slab_roi_meshtags)
        masses.append(r.mass_outside_roi(r.c1))
    assert masses[0] < masses[1] < masses[2]


# ---------------------------------------------------------------------------
# Integration test on the real ventricle mesh
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_runs_on_ventricle_mesh(solver, ventricle_mesh_path):
    if not ventricle_mesh_path.exists():
        pytest.skip(f"mesh not found: {ventricle_mesh_path}")

    with dfx.io.XDMFFile(MPI.COMM_WORLD, str(ventricle_mesh_path), "r") as xdmf:
        mesh = xdmf.read_mesh()

    r = run_solver(solver, mesh, k=1, D_value=D_VALUE)  # real ROI tagging

    finite = np.isfinite(r.c1.x.array).all() and np.isfinite(r.c2.x.array).all()
    assert all_ranks(finite, r.comm)
    assert r.comm.allreduce(r.roi_dofs.size, op=MPI.SUM) > 0

    ok = (np.allclose(r.c1.x.array[r.roi_dofs], photoconversion(DT), rtol=1e-10, atol=0.0)
          and np.allclose(r.c2.x.array[r.roi_dofs], photoconversion(2 * DT), rtol=1e-10, atol=0.0))
    assert all_ranks(ok, r.comm)

    assert 0.0 < r.total(r.c1) < r.total(r.c2)
