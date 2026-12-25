"""High-order reconstruction FVM for compressible Euler equations on unstructured grids.

Supports MUSCL (linear reconstruction with slope limiters) and WENO-3/WENO-5
(weighted essentially non-oscillatory) reconstruction on 2-D unstructured
triangular/quadrilateral meshes.  Includes Roe/HLLC/AUSM+ flux solvers,
explicit Runge-Kutta time integration, and strict conservation verification.

Public API
----------
UnstructuredMesh2D : mesh data structure with cell-face-node topology
MUSCLReconstructor : linear reconstruction + Venkatakrishnan/Barth-Jespersen limiters
WENOReconstructor  : WENO-3 / WENO-5 reconstruction via polynomial basis
RKTimeIntegrator   : explicit SSP-RK2/RK3 with local time stepping
EulerSolver        : full solver tying reconstruction + flux + time integration
conservation_check : strict mass/momentum/energy conservation verifier
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from .local_linalg import (face_increment, solve_local_least_squares,
                           fixed_stencil_response, apply_local_matrix)


# ---------------------------------------------------------------------------
# 1. Unstructured mesh data structure
# ---------------------------------------------------------------------------

@dataclass
class UnstructuredMesh2D:
    """Cell-centred unstructured 2-D mesh with face-based topology."""
    cell_centers: torch.Tensor
    cell_volumes: torch.Tensor
    face_centers: torch.Tensor
    face_area_vectors: torch.Tensor
    face_lengths: torch.Tensor
    face_normals: torch.Tensor
    owner: torch.Tensor
    neighbor: torch.Tensor
    interior: torch.Tensor
    boundary: torch.Tensor
    cell_vertices: List[np.ndarray] = field(default_factory=list)
    bc_masks: Dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def ncell(self) -> int:
        return int(self.cell_centers.shape[0])

    @property
    def nface(self) -> int:
        return int(self.owner.shape[0])

    @property
    def device(self):
        return self.cell_centers.device


def make_rectangular_mesh(
    nx: int, ny: int, lx: float = 1.0, ly: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> UnstructuredMesh2D:
    """Structured rectangular mesh split into triangles (each quad → 2 triangles)."""
    xv = torch.linspace(0, lx, nx + 1, dtype=dtype)
    yv = torch.linspace(0, ly, ny + 1, dtype=dtype)
    X, Y = torch.meshgrid(xv, yv, indexing="xy")
    verts = torch.stack([X.ravel(), Y.ravel()], dim=-1)

    cells_verts = []
    for j in range(ny):
        for i in range(nx):
            v0 = j * (nx + 1) + i
            v1 = v0 + 1
            v2 = v0 + (nx + 1)
            v3 = v2 + 1
            cells_verts.append([v0, v1, v2])
            cells_verts.append([v1, v3, v2])
    ncell = len(cells_verts)

    centers = torch.zeros(ncell, 2, dtype=dtype)
    volumes = torch.zeros(ncell, dtype=dtype)
    for c, cv in enumerate(cells_verts):
        pts = verts[cv]
        centers[c] = pts.mean(0)
        e1 = pts[1] - pts[0]
        e2 = pts[2] - pts[0]
        volumes[c] = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])

    face_map: Dict[Tuple[int, int], int] = {}
    faces_owner: List[int] = []
    faces_neighbor: List[int] = []
    faces_vverts: List[List[int]] = []
    fid = 0
    for c, cv in enumerate(cells_verts):
        edges = [(cv[0], cv[1]), (cv[1], cv[2]), (cv[2], cv[0])]
        for v0, v1 in edges:
            key = (min(v0, v1), max(v0, v1))
            if key in face_map:
                faces_neighbor[face_map[key]] = c
            else:
                face_map[key] = fid
                faces_owner.append(c)
                faces_neighbor.append(-1)
                faces_vverts.append([v0, v1])
                fid += 1
    nface = fid

    face_centers = torch.zeros(nface, 2, dtype=dtype)
    face_area_vectors = torch.zeros(nface, 2, dtype=dtype)
    face_lengths = torch.zeros(nface, dtype=dtype)
    face_normals = torch.zeros(nface, 2, dtype=dtype)

    for f in range(nface):
        v0, v1 = faces_vverts[f]
        p0, p1 = verts[v0], verts[v1]
        fc = 0.5 * (p0 + p1)
        edge = p1 - p0
        fl = torch.sqrt(edge[0]**2 + edge[1]**2)
        n = torch.tensor([edge[1], -edge[0]], dtype=dtype)
        n = n / torch.linalg.vector_norm(n)
        oc = centers[faces_owner[f]]
        to_center = fc - oc
        if torch.dot(n, to_center) < 0:
            n = -n
        av = n * fl
        face_centers[f] = fc
        face_area_vectors[f] = av
        face_lengths[f] = fl
        face_normals[f] = n

    owner = torch.tensor(faces_owner, dtype=torch.long)
    neighbor = torch.tensor(faces_neighbor, dtype=torch.long)
    interior = neighbor >= 0
    boundary = ~interior

    return UnstructuredMesh2D(
        cell_centers=centers, cell_volumes=volumes,
        face_centers=face_centers, face_area_vectors=face_area_vectors,
        face_lengths=face_lengths, face_normals=face_normals,
        owner=owner, neighbor=neighbor,
        interior=interior, boundary=boundary,
        cell_vertices=[np.array(cv) for cv in cells_verts],
    )


def make_triangular_mesh_uniform(
    nx: int, ny: int, lx: float = 1.0, ly: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> UnstructuredMesh2D:
    """Alias for make_rectangular_mesh (triangular split)."""
    return make_rectangular_mesh(nx, ny, lx, ly, dtype)


# ---------------------------------------------------------------------------
# 2. MUSCL reconstruction
# ---------------------------------------------------------------------------

class MUSCLReconstructor:
    """Linear (P1) reconstruction with slope limiting on unstructured meshes."""

    def __init__(self, mesh: UnstructuredMesh2D, limiter: str = "venkatakrishnan"):
        self.mesh = mesh
        self.limiter = limiter.lower()
        assert self.limiter in ("venkatakrishnan", "barth_jespersen", "none")
        self._build_stencil()

    def _build_stencil(self):
        mesh = self.mesh
        ncell = mesh.ncell
        self._gradient_batch_cache = {}
        self._limiter_batch_cache = {}
        self.cell_neighbours: List[List[int]] = [[] for _ in range(ncell)]
        self.cell_neigh_deltas: List[List[np.ndarray]] = [[] for _ in range(ncell)]
        for f in range(mesh.nface):
            o = int(mesh.owner[f])
            n = int(mesh.neighbor[f])
            if n >= 0:
                self.cell_neighbours[o].append(n)
                self.cell_neigh_deltas[o].append(
                    (mesh.cell_centers[n] - mesh.cell_centers[o]).numpy())
                self.cell_neighbours[n].append(o)
                self.cell_neigh_deltas[n].append(
                    (mesh.cell_centers[o] - mesh.cell_centers[n]).numpy())

    def _gradient_batches(self, q):
        key = (q.device, q.dtype)
        if key not in self._gradient_batch_cache:
            groups = {}
            for c, neighbors in enumerate(self.cell_neighbours):
                if len(neighbors) >= 2:
                    groups.setdefault(len(neighbors), []).append(c)
            batches = []
            for cells in groups.values():
                ids = torch.tensor(cells, dtype=torch.long, device=q.device)
                neighbors = torch.tensor([self.cell_neighbours[c] for c in cells],
                                         dtype=torch.long, device=q.device)
                design = torch.as_tensor(np.array([self.cell_neigh_deltas[c] for c in cells]),
                                         dtype=q.dtype, device=q.device)
                batches.append((ids, neighbors, fixed_stencil_response(design)))
            self._gradient_batch_cache[key] = batches
        return self._gradient_batch_cache[key]

    def compute_gradients(self, q: torch.Tensor) -> torch.Tensor:
        mesh = self.mesh
        ncell = mesh.ncell
        nvar = q.shape[1]
        grad = torch.zeros(ncell, nvar, 2, dtype=q.dtype, device=q.device)

        for ids, neighbors, operator in self._gradient_batches(q):
            differences = q[neighbors] - q[ids, None, :]
            response = apply_local_matrix(operator, differences)
            grad[ids] = response.transpose(1, 2)

        if self.limiter == "none":
            return grad
        return self._apply_limiter(q, grad)

    def _limiter_batches(self, q):
        key = (q.device, q.dtype)
        if key not in self._limiter_batch_cache:
            groups = {}
            for c, neighbors in enumerate(self.cell_neighbours):
                if neighbors:
                    groups.setdefault(len(neighbors), []).append(c)
            batches = []
            for cells in groups.values():
                ids = torch.tensor(cells, dtype=torch.long, device=q.device)
                neighbors = torch.tensor([self.cell_neighbours[c] for c in cells],
                                         dtype=torch.long, device=q.device)
                dr = torch.as_tensor(np.array([self.cell_neigh_deltas[c] for c in cells]),
                                     dtype=q.dtype, device=q.device)
                batches.append((ids, neighbors, dr))
            self._limiter_batch_cache[key] = batches
        return self._limiter_batch_cache[key]

    def _apply_limiter(self, q: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        limited = grad.clone()
        for ids, neighbors, dr in self._limiter_batches(q):
            qc = q[ids]
            qmin = q[neighbors].amin(dim=1)
            qmax = q[neighbors].amax(dim=1)
            hi, lo = qmax - qc, qmin - qc
            if self.limiter == "venkatakrishnan":
                eps = 1e-6 * (qmax - qmin + 1e-30)
                pos = hi.square() + 2 * eps * hi
                neg = lo.square() - 2 * eps * lo
                phi = torch.minimum(pos / (pos + eps.square() + 1e-30),
                                    neg / (neg + eps.square() + 1e-30))
            elif self.limiter == "barth_jespersen":
                delta = apply_local_matrix(dr, grad[ids].transpose(1, 2))
                reconstructed = qc[:, None, :] + delta
                upper = torch.maximum(reconstructed.amax(dim=1), qc)
                lower = torch.minimum(reconstructed.amin(dim=1), qc)
                up = upper > qmax
                down = lower < qmin
                upden = torch.where(up, upper - qc + 1e-30, torch.ones_like(qc))
                dnden = torch.where(down, lower - qc + 1e-30, torch.ones_like(qc))
                phi = torch.minimum(torch.where(up, hi / upden, torch.ones_like(qc)),
                                    torch.where(down, lo / dnden, torch.ones_like(qc)))
            else:
                continue
            # Preserve the original frozen-limiter differentiation semantics.
            limited[ids] = grad[ids] * phi.clamp(0, 1).detach().unsqueeze(-1)
        return limited

    def reconstruct_face(self, q: torch.Tensor, grad: torch.Tensor,
                         face_idx: int, side: str = "owner") -> torch.Tensor:
        mesh = self.mesh
        if side == "owner":
            c = int(mesh.owner[face_idx])
        else:
            c = int(mesh.neighbor[face_idx]) if bool(mesh.interior[face_idx]) else int(mesh.owner[face_idx])
        dr = mesh.face_centers[face_idx] - mesh.cell_centers[c]
        return q[c] + grad[c] @ dr

    def reconstruct_faces_vectorized(self, q, grad, side="owner"):
        """Vectorized face reconstruction for all faces."""
        mesh = self.mesh
        if side == "owner":
            cells = mesh.owner
        else:
            cells = torch.where(mesh.interior, mesh.neighbor, mesh.owner)
        dr = mesh.face_centers - mesh.cell_centers[cells]
        return q[cells] + face_increment(grad[cells], dr)


# ---------------------------------------------------------------------------
# 3. WENO reconstruction
# ---------------------------------------------------------------------------

class WENOReconstructor:
    """WENO-3 / WENO-5 reconstruction on 2-D unstructured meshes."""

    def __init__(self, mesh: UnstructuredMesh2D, order: int = 3):
        assert order in (3, 5), "WENO order must be 3 or 5"
        self.mesh = mesh
        self.order = order
        self._build_stencils()

    def _build_stencils(self):
        self._face_batch_cache = {}
        mesh = self.mesh
        ncell = mesh.ncell
        n_stencils = 3 if self.order == 3 else 5
        self.stencils: List[List[List[int]]] = [[] for _ in range(ncell)]

        for c in range(ncell):
            neigh = list(set(
                int(mesh.neighbor[f]) for f in range(mesh.nface)
                if int(mesh.owner[f]) == c and int(mesh.neighbor[f]) >= 0
            ))
            second_neigh = set()
            for n in neigh:
                for f2 in range(mesh.nface):
                    if int(mesh.owner[f2]) == n:
                        nn = int(mesh.neighbor[f2])
                        if nn >= 0 and nn != c:
                            second_neigh.add(nn)
            all_neigh = [c] + neigh + list(second_neigh)

            needed = self.order
            if len(all_neigh) >= needed:
                dists = [(n, float(torch.norm(mesh.cell_centers[n] - mesh.cell_centers[c])))
                         for n in all_neigh if n != c]
                dists.sort(key=lambda x: x[1])
                central = [c] + [d[0] for d in dists[:needed - 1]]
                self.stencils[c].append(central)
                for shift in range(1, n_stencils):
                    biased = [c] + [d[0] for d in dists[shift:shift + needed - 1]]
                    if len(biased) == needed:
                        self.stencils[c].append(biased)
            else:
                self.stencils[c].append(all_neigh[:needed])

    def _lsq_reconstruct_stencil(self, q: torch.Tensor, stencil: List[int],
                                  target: torch.Tensor) -> torch.Tensor:
        nvar = q.shape[1]
        c0 = stencil[0]
        xc = self.mesh.cell_centers[c0]
        npts = len(stencil)
        if npts < 2:
            return q[c0]

        indices = torch.as_tensor(stencil[1:], dtype=torch.long, device=q.device)
        centers = self.mesh.cell_centers.to(device=q.device, dtype=q.dtype)
        design = (centers[indices] - centers[c0]).unsqueeze(0)
        differences = (q[indices] - q[c0]).unsqueeze(0)
        gradient = solve_local_least_squares(design, differences).transpose(1, 2)
        displacement = (target.to(q) - centers[c0]).unsqueeze(0)
        result = q[c0] + face_increment(gradient, displacement)[0]
        return result

    def _smoothness_indicator(self, q: torch.Tensor, stencil: List[int]) -> torch.Tensor:
        if len(stencil) < 2:
            return q.new_tensor(1e-6)
        vals = q[stencil, 0]
        return torch.var(vals) + 1e-10

    def reconstruct_face(self, q: torch.Tensor, face_idx: int,
                         side: str = "owner") -> torch.Tensor:
        mesh = self.mesh
        # Boundary faces have no neighbor. Use the owner's stencil as in _face_batches.
        if side == "owner" or not bool(mesh.interior[face_idx]):
            c = int(mesh.owner[face_idx])
        else:
            c = int(mesh.neighbor[face_idx])

        target = mesh.face_centers[face_idx]
        stencils = self.stencils[c]
        if not stencils:
            return q[c]

        nvar = q.shape[1]
        n_stencils = len(stencils)

        q_stencil = torch.stack([
            self._lsq_reconstruct_stencil(q, stencil, target)
            for stencil in stencils
        ])
        beta = torch.stack([self._smoothness_indicator(q, stencil)
                            for stencil in stencils])

        gamma = torch.ones(n_stencils, dtype=q.dtype, device=q.device) / n_stencils
        epsilon = 1e-6
        alpha = gamma / (beta + epsilon) ** 2
        omega = alpha / alpha.sum()

        return (omega[:, None] * q_stencil).sum(dim=0)

    def _face_batches(self, q, side):
        key = (q.device, q.dtype, side)
        if key not in self._face_batch_cache:
            mesh = self.mesh
            cells = mesh.owner if side == "owner" else torch.where(mesh.interior, mesh.neighbor, mesh.owner)
            centers = mesh.cell_centers.to(q)
            targets = mesh.face_centers.to(q)
            groups = {}
            for face, cell in enumerate(cells.tolist()):
                for stencil in self.stencils[cell]:
                    groups.setdefault(len(stencil), []).append((face, stencil))
            batches = []
            for size, entries in groups.items():
                faces = torch.tensor([f for f, _ in entries], device=q.device)
                indices = torch.tensor([st for _, st in entries], device=q.device)
                base = indices[:, 0]
                operator = None
                if size > 1:
                    design = centers[indices[:, 1:]] - centers[base, None]
                    response = fixed_stencil_response(design)
                    operator = apply_local_matrix((targets[faces] - centers[base]).unsqueeze(1), response)
                batches.append((size, faces, indices, operator))
            self._face_batch_cache[key] = (cells.to(q.device), batches)
        return self._face_batch_cache[key]

    def reconstruct_faces_vectorized(self, q, side="owner"):
        """Batched WENO on fixed geometry."""
        mesh = self.mesh
        cells, batches = self._face_batches(q, side)
        numerator = q.new_zeros((mesh.nface, q.shape[1]))
        denominator = q.new_zeros(mesh.nface)
        for size, faces, indices, operator in batches:
            values = q[indices]
            if size == 1:
                reconstructed = values[:, 0]
                beta = q.new_full((faces.numel(),), 1e-6)
            else:
                differences = values[:, 1:] - values[:, :1]
                reconstructed = values[:, 0] + apply_local_matrix(operator, differences).squeeze(1)
                beta = values[:, :, 0].var(dim=1) + 1e-10
            weight = (beta + 1e-6).pow(-2)
            numerator = numerator.index_add(0, faces, weight[:, None] * reconstructed)
            denominator = denominator.index_add(0, faces, weight)
        active = denominator > 0
        safe = torch.where(active, denominator, torch.ones_like(denominator))
        result = torch.where(active[:, None], numerator / safe[:, None], q[cells.to(q.device)])
        return result


# ---------------------------------------------------------------------------
# 4. Numerical flux functions
# ---------------------------------------------------------------------------

def _primitive_to_conservative(rho, u, v, p, gamma: float = 1.4):
    """Convert primitive to conservative variables."""
    if not isinstance(rho, torch.Tensor):
        rho = torch.tensor(rho, dtype=torch.float64)
        u = torch.tensor(u, dtype=torch.float64)
        v = torch.tensor(v, dtype=torch.float64)
        p = torch.tensor(p, dtype=torch.float64)
    E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2)
    return torch.stack([rho, rho * u, rho * v, E])


def _conservative_to_primitive(U, gamma: float = 1.4):
    """Convert conservative to primitive variables."""
    rho = U[0]
    u = U[1] / rho
    v = U[2] / rho
    E = U[3]
    p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2))
    return rho, u, v, p


def _euler_flux(U, n, gamma: float = 1.4):
    """Physical Euler flux in direction n."""
    rho, u, v, p = _conservative_to_primitive(U, gamma)
    un = u * n[0] + v * n[1]
    E = U[3]
    return torch.stack([
        rho * un,
        rho * u * un + p * n[0],
        rho * v * un + p * n[1],
        (E + p) * un,
    ])


def roe_flux(UL, UR, n, gamma: float = 1.4):
    """Roe approximate Riemann solver flux."""
    rhoL, uL, vL, pL = _conservative_to_primitive(UL, gamma)
    rhoR, uR, vR, pR = _conservative_to_primitive(UR, gamma)

    sqrt_rhoL = torch.sqrt(rhoL)
    sqrt_rhoR = torch.sqrt(rhoR)
    u_tilde = (sqrt_rhoL * uL + sqrt_rhoR * uR) / (sqrt_rhoL + sqrt_rhoR)
    v_tilde = (sqrt_rhoL * vL + sqrt_rhoR * vR) / (sqrt_rhoL + sqrt_rhoR)
    H_tilde = ((sqrt_rhoL * (UL[3] + pL) / rhoL + sqrt_rhoR * (UR[3] + pR) / rhoR)
               / (sqrt_rhoL + sqrt_rhoR))
    c_tilde = torch.sqrt((gamma - 1) * (H_tilde - 0.5 * (u_tilde**2 + v_tilde**2)))
    un_tilde = u_tilde * n[0] + v_tilde * n[1]

    FL = _euler_flux(UL, n, gamma)
    FR = _euler_flux(UR, n, gamma)

    # Decompose the conservative jump in the normal acoustic, contact and
    # tangential shear eigenvectors. Eigenvalues do not index conserved fields.
    d = UR - UL
    u, v, H, c, q = u_tilde, v_tilde, H_tilde, c_tilde, un_tilde
    k = 0.5 * (u*u + v*v)
    t = torch.stack((-n[1], n[0]))
    qt = u*t[0] + v*t[1]
    dp = (gamma - 1) * (d[3] - u*d[1] - v*d[2] + k*d[0])
    dm = d[1]*n[0] + d[2]*n[1] - q*d[0]
    ds = d[1]*t[0] + d[2]*t[1] - qt*d[0]
    am = (dp - c*dm) / (2*c*c)
    ap = (dp + c*dm) / (2*c*c)
    ac = d[0] - dp/(c*c)
    one, zero = torch.ones_like(q), torch.zeros_like(q)
    rm = torch.stack((one, u-c*n[0], v-c*n[1], H-c*q))
    rp = torch.stack((one, u+c*n[0], v+c*n[1], H+c*q))
    rc = torch.stack((one, u, v, k))
    rs = torch.stack((zero, t[0], t[1], qt))
    diss = abs(q-c)*am*rm + abs(q)*(ac*rc + ds*rs) + abs(q+c)*ap*rp
    # Classical Roe flux: no entropy or positivity fix is implied.
    return 0.5 * (FL + FR - diss)


def hllc_flux(UL, UR, n, gamma: float = 1.4):
    """HLLC approximate Riemann solver flux."""
    rhoL, uL, vL, pL = _conservative_to_primitive(UL, gamma)
    rhoR, uR, vR, pR = _conservative_to_primitive(UR, gamma)

    unL = uL * n[0] + vL * n[1]
    unR = uR * n[0] + vR * n[1]
    cL = torch.sqrt(gamma * pL / rhoL)
    cR = torch.sqrt(gamma * pR / rhoR)

    S_L = torch.minimum(unL - cL, unR - cR)
    S_R = torch.maximum(unL + cL, unR + cR)
    FL = _euler_flux(UL, n, gamma)
    FR = _euler_flux(UR, n, gamma)
    active = (S_L < 0) & (S_R > 0)
    aL = rhoL * (S_L - unL)
    aR = rhoR * (S_R - unR)
    denom = torch.where(active, aL - aR, torch.ones_like(aL))
    S_star = (pR - pL + aL * unL - aR * unR) / denom
    left = S_star >= 0
    U = torch.where(left, UL, UR)
    F = torch.where(left, FL, FR)
    rho, u, v, p, un, S = (
        torch.where(left, l, r) for l, r in
        ((rhoL, rhoR), (uL, uR), (vL, vR), (pL, pR),
         (unL, unR), (S_L, S_R)))
    denom_star = torch.where(active, S - S_star, torch.ones_like(S))
    rho_star = rho * (S - un) / denom_star
    u_star = u + (S_star - un) * n[0]
    v_star = v + (S_star - un) * n[1]
    p_star = p + rho * (S - un) * (S_star - un)
    E_star = ((S - un) * U[3] - p * un + p_star * S_star) / denom_star
    U_star = torch.stack([rho_star, rho_star * u_star, rho_star * v_star, E_star])
    middle = F + S * (U_star - U)
    return torch.where(S_L >= 0, FL, torch.where(S_R <= 0, FR, middle))


def ausm_plus_flux(UL, UR, n, gamma: float = 1.4):
    """AUSM+ flux splitting scheme."""
    rhoL, uL, vL, pL = _conservative_to_primitive(UL, gamma)
    rhoR, uR, vR, pR = _conservative_to_primitive(UR, gamma)

    unL = uL * n[0] + vL * n[1]
    unR = uR * n[0] + vR * n[1]
    cL = torch.sqrt(gamma * pL / rhoL)
    cR = torch.sqrt(gamma * pR / rhoR)
    c_hat = (cL**2 + cR**2) / (cL + cR + 1e-30)

    ML = unL / (c_hat + 1e-30)
    MR = unR / (c_hat + 1e-30)

    M_plus = torch.where(abs(ML) <= 1, 0.25 * (ML + 1)**2,
                         0.5 * (ML + abs(ML)))
    M_minus = torch.where(abs(MR) <= 1, -0.25 * (MR - 1)**2,
                          0.5 * (MR - abs(MR)))
    M_hat = M_plus + M_minus
    p_plus = torch.where(abs(ML) <= 1, 0.25 * pL * (ML + 1)**2 * (2 - ML),
                         pL * 0.5 * (1 + torch.sign(ML)))
    p_minus = torch.where(abs(MR) <= 1, 0.25 * pR * (MR - 1)**2 * (2 + MR),
                          pR * 0.5 * (1 - torch.sign(MR)))
    p_hat = p_plus + p_minus
    left = M_hat >= 0
    mdot = c_hat * M_hat * torch.where(left, rhoL, rhoR)
    u_conv = torch.where(left, uL, uR)
    v_conv = torch.where(left, vL, vR)
    H_conv = torch.where(left, (UL[3] + pL) / rhoL, (UR[3] + pR) / rhoR)

    F = torch.stack([
        mdot,
        mdot * u_conv + p_hat * n[0],
        mdot * v_conv + p_hat * n[1],
        mdot * H_conv,
    ])
    return F


# ---------------------------------------------------------------------------
# 5. Time integration
# ---------------------------------------------------------------------------

class RKTimeIntegrator:
    """Explicit SSP Runge-Kutta time integrator."""

    def __init__(self, method: str = "rk3"):
        assert method in ("rk2", "rk3")
        self.method = method

    def compute_local_dt(self, mesh, q, gamma: float = 1.4, cfl: float = 0.5):
        ncell = mesh.ncell
        dt = torch.full((ncell,), float("inf"), dtype=q.dtype, device=q.device)

        for f in range(mesh.nface):
            o = int(mesh.owner[f])
            n_idx = int(mesh.neighbor[f])
            rho, u, v, p = _conservative_to_primitive(q[o], gamma)
            c = torch.sqrt(gamma * p / rho)
            un = abs(u * mesh.face_normals[f, 0] + v * mesh.face_normals[f, 1])
            speed = un + c
            if speed > 0:
                dt[o] = min(dt[o], cfl * mesh.cell_volumes[o] / (speed * mesh.face_lengths[f] + 1e-30))
            if n_idx >= 0:
                rho, u, v, p = _conservative_to_primitive(q[n_idx], gamma)
                c = torch.sqrt(gamma * p / rho)
                un = abs(u * mesh.face_normals[f, 0] + v * mesh.face_normals[f, 1])
                speed = un + c
                if speed > 0:
                    dt[n_idx] = min(dt[n_idx], cfl * mesh.cell_volumes[n_idx] / (speed * mesh.face_lengths[f] + 1e-30))
        return dt

    def step(self, mesh, q, rhs_fn, dt_global):
        if self.method == "rk2":
            rhs1 = rhs_fn(q)
            q1 = q + dt_global * rhs1
            rhs2 = rhs_fn(q1)
            return 0.5 * (q + q1 + dt_global * rhs2)
        else:
            rhs1 = rhs_fn(q)
            q1 = q + dt_global * rhs1
            rhs2 = rhs_fn(q1)
            q2 = 0.75 * q + 0.25 * (q1 + dt_global * rhs2)
            rhs3 = rhs_fn(q2)
            return (1/3) * q + (2/3) * (q2 + dt_global * rhs3)


# ---------------------------------------------------------------------------
# 6. Full Euler solver
# ---------------------------------------------------------------------------

class EulerSolver:
    """Compressible Euler solver on unstructured 2-D meshes."""

    def __init__(self, mesh, gamma: float = 1.4,
                 reconstruction: str = "muscl", weno_order: int = 3,
                 flux_scheme: str = "roe", limiter: str = "venkatakrishnan",
                 time_method: str = "rk3"):
        self.mesh = mesh
        self.gamma = gamma
        self.reconstruction = reconstruction.lower()
        self.flux_scheme = flux_scheme.lower()
        assert self.flux_scheme in ("roe", "hllc", "ausm_plus")

        if self.reconstruction == "muscl":
            self.reconstructor = MUSCLReconstructor(mesh, limiter=limiter)
        elif self.reconstruction.startswith("weno"):
            self.reconstructor = WENOReconstructor(mesh, order=weno_order)
        else:
            raise ValueError(f"Unknown reconstruction: {reconstruction}")

        self.time_integrator = RKTimeIntegrator(time_method)

    def _compute_flux(self, qL, qR, n):
        if self.flux_scheme == "roe":
            return roe_flux(qL, qR, n, self.gamma)
        elif self.flux_scheme == "hllc":
            return hllc_flux(qL, qR, n, self.gamma)
        else:
            return ausm_plus_flux(qL, qR, n, self.gamma)

    def compute_rhs(self, q):
        mesh = self.mesh
        ncell = mesh.ncell
        nvar = q.shape[1]
        rhs = torch.zeros_like(q)

        if self.reconstruction == "muscl":
            grad = self.reconstructor.compute_gradients(q)
            qL = self.reconstructor.reconstruct_faces_vectorized(q, grad, "owner")
            qR = torch.zeros_like(qL)
            interior = mesh.interior
            qR[interior] = self.reconstructor.reconstruct_faces_vectorized(q, grad, "neighbor")[interior]
            qR[~interior] = qL[~interior]
        else:
            interior = mesh.interior
            qL = self.reconstructor.reconstruct_faces_vectorized(q, "owner")
            qR = torch.zeros_like(qL)
            qR[interior] = self.reconstructor.reconstruct_faces_vectorized(q, "neighbor")[interior]
            qR[~interior] = qL[~interior]

        n = mesh.face_normals
        fl = mesh.face_lengths
        F = self._compute_flux_vectorized(qL, qR, n)

        owner = mesh.owner
        neighbor = mesh.neighbor
        flux_scaled = F * fl[:, None]
        rhs.index_add_(0, owner, -flux_scaled)
        interior_faces = interior.nonzero(as_tuple=True)[0]
        if len(interior_faces) > 0:
            rhs.index_add_(0, neighbor[interior_faces], flux_scaled[interior_faces])

        # q stores cell averages; convert integrated face balance to a time derivative.
        return rhs / mesh.cell_volumes[:, None]

    def _compute_flux_vectorized(self, qL, qR, n):
        """Vectorized flux computation over all faces."""
        if self.flux_scheme == "roe":
            return roe_flux(qL.T, qR.T, n.T, self.gamma).T
        if self.flux_scheme == "ausm_plus":
            return ausm_plus_flux(qL.T, qR.T, n.T, self.gamma).T
        return hllc_flux(qL.T, qR.T, n.T, self.gamma).T

    def step(self, q, dt=None, cfl: float = 0.5):
        if dt is None:
            local_dt = self.time_integrator.compute_local_dt(self.mesh, q, self.gamma, cfl)
            dt = float(local_dt.min().item())
        q_new = self.time_integrator.step(self.mesh, q, self.compute_rhs, dt)
        return q_new, dt

    def run(self, q0, n_steps, cfl: float = 0.5, report_interval: int = 100):
        q = q0.clone()
        history = []
        t0 = time.perf_counter()

        for step in range(n_steps):
            q, dt = self.step(q, cfl=cfl)
            if step % report_interval == 0 or step == n_steps - 1:
                mass = float((q[:, 0] * self.mesh.cell_volumes).sum().item())
                history.append({"step": step, "dt": dt, "mass": mass})

        cpu_time = time.perf_counter() - t0
        return {"q": q, "history": history, "cpu_time": cpu_time}


# ---------------------------------------------------------------------------
# 7. Conservation verification
# ---------------------------------------------------------------------------

def conservation_check(q_initial, q_final, mesh, tol: float = 1e-12):
    """Strict conservation check: mass, momentum, energy."""
    vol = mesh.cell_volumes[:, None]
    Q_initial = (q_initial * vol).sum(dim=0)
    Q_final = (q_final * vol).sum(dim=0)

    residuals = {}
    names = ["mass", "momentum_x", "momentum_y", "energy"]
    nvar = q_initial.shape[1]
    for i, name in enumerate(names[:nvar]):
        res = float(abs(Q_final[i] - Q_initial[i]).item())
        residuals[name] = res

    residuals["max_residual"] = max(residuals.values())
    residuals["passed"] = residuals["max_residual"] < tol
    return residuals


# ---------------------------------------------------------------------------
# 8. Test case initial conditions
# ---------------------------------------------------------------------------

def uniform_flow(rho: float = 1.0, u: float = 1.0, v: float = 0.0,
                 p: float = 1.0, ncell: int = 1, gamma: float = 1.4):
    """Uniform flow initial condition."""
    U = _primitive_to_conservative(
        torch.tensor(rho, dtype=torch.float64),
        torch.tensor(u, dtype=torch.float64),
        torch.tensor(v, dtype=torch.float64),
        torch.tensor(p, dtype=torch.float64), gamma)
    return U[None, :].expand(ncell, -1).clone()


def sod_shocktube_1d(nx: int, gamma: float = 1.4,
                     dtype: torch.dtype = torch.float64):
    """Sod shock tube initial condition."""
    q = torch.zeros(nx, 4, dtype=dtype)
    mid = nx // 2
    UL = _primitive_to_conservative(
        torch.tensor(1.0, dtype=dtype), torch.tensor(0.0, dtype=dtype),
        torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype), gamma)
    UR = _primitive_to_conservative(
        torch.tensor(0.125, dtype=dtype), torch.tensor(0.0, dtype=dtype),
        torch.tensor(0.0, dtype=dtype), torch.tensor(0.1, dtype=dtype), gamma)
    q[:mid] = UL
    q[mid:] = UR
    return q


def isentropic_vortex_2d(mesh, M: float = 0.5, beta: float = 5.0,
                         gamma: float = 1.4):
    """Isentropic vortex initial condition."""
    ncell = mesh.ncell
    q = torch.zeros(ncell, 4, dtype=mesh.cell_centers.dtype)
    x = mesh.cell_centers[:, 0]
    y = mesh.cell_centers[:, 1]
    xc, yc = 5.0, 0.0

    r2 = (x - xc)**2 + (y - yc)**2
    T_inf = 1.0
    rho_inf = 1.0
    u_inf = M * math.sqrt(gamma)

    T = T_inf - (gamma - 1) * beta**2 / (8 * gamma * torch.pi**2) * torch.exp(1 - r2)
    rho = rho_inf * (T / T_inf) ** (1 / (gamma - 1))
    u = u_inf - beta / (2 * torch.pi) * torch.exp(0.5 * (1 - r2)) * (y - yc)
    v = beta / (2 * torch.pi) * torch.exp(0.5 * (1 - r2)) * (x - xc)
    p = rho * T

    for i in range(ncell):
        q[i] = _primitive_to_conservative(rho[i], u[i], v[i], p[i], gamma)
    return q
