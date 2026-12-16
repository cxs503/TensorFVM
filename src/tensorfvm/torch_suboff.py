"""Experimental PyTorch SUBOFF kernel. Host preprocessing, device-only FV math.

Every face has a single oriented flux. Bounded-degree cell stencils replace
sparse-library calls and atomic scatter reductions with gather and dense
reductions. Only the optional pressure initial guess uses ring topology.
"""
import math
import numpy as np
import torch

from .standalone_mesh import PATCH
from .standalone_audit import AREA, RE
from .torch_device import resolve_device


K_IN = 3.75e-5
W_IN = .22360679774997896


def dot(a, b):
    return (a*b).sum(-1)


def norm(x):
    return dot(x, x).sqrt()


def take(x, index):
    return x.index_select(0, index.reshape(-1)).reshape(*index.shape, *x.shape[1:])


def scale(a, x):
    return a.reshape(*a.shape, *([1]*(x.ndim-a.ndim)))*x


def apply(t, v):
    return (t*v[:, None, :]).sum(-1)


def trace(t):
    return t[:, 0, 0]+t[:, 1, 1]+t[:, 2, 2]


def stress(t, s):
    return apply(t.transpose(1, 2), s)-scale(2/3*trace(t), s)


def strain(t):
    return .5*(t+t.transpose(1, 2)).square().sum((1, 2))


def _stencil(owner, neighbor, n):
    """Host-only integer topology. Padded slots have zero sign and weight."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    internal = np.flatnonzero(neighbor >= 0)
    graph = csr_matrix((np.ones(len(internal), dtype=bool),
                        (owner[internal], neighbor[internal])), shape=(n, n))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError('disconnected mesh')
    ids = np.concatenate((owner, neighbor[internal]))
    degree = np.bincount(ids, minlength=n)
    if degree.min() < 4 or degree.max() > 64:
        raise ValueError('expected 4..64 faces per cell')
    start = degree.cumsum()-degree
    order = np.argsort(ids, kind='stable')
    slot = np.arange(len(order))-start[ids[order]]
    faces = np.zeros((n, int(degree.max())), dtype=np.int64)
    signs = np.zeros_like(faces)
    faces[ids[order], slot] = np.r_[np.arange(len(owner)), internal][order]
    signs[ids[order], slot] = np.where(order < len(owner), 1, -1)
    return faces, signs


class Grid:
    """Static TFVM1 data. All geometry factors and field operations use torch."""

    def __init__(self, mesh, device='cpu', dtype=torch.float64, *,
                 pressure_kernel='eager', ring_shape=None):
        self.device = resolve_device(device, dtype=dtype)
        self.dtype = dtype
        self.tiny = torch.finfo(dtype).tiny
        if pressure_kernel not in ('eager', 'compiled'):
            raise ValueError('expected eager or compiled pressure kernel')
        self.pressure_kernel = pressure_kernel
        # Only compile on request. Reuse one callable as the coefficients change.
        self.pcg_step = (_pcg_step if pressure_kernel == 'eager' else
                         torch.compile(_pcg_step, fullgraph=True, dynamic=False))
        self.n = len(mesh['volumes'])
        self.nf = len(mesh['owner'])
        owner, neighbor = mesh['owner'], mesh['neighbor']
        faces, signs = _stencil(owner, neighbor, self.n)

        def index(x):
            return torch.as_tensor(x, dtype=torch.long, device=self.device)

        self.rings = None
        if ring_shape is not None:
            if dtype != torch.float64:
                raise ValueError('ring correction requires float64')
            self.rings = _RingTopology(owner, neighbor, self.n, ring_shape, index)
        self.a = index(owner)
        self.b = index(np.where(neighbor >= 0, neighbor, owner))
        self.face = index(faces)
        self.sign = self.tensor(signs)
        labels = index(neighbor)
        self.internal = labels >= 0
        self.wall = labels == PATCH['wall']
        self.outlet = labels == PATCH['outlet']
        self.wall_ids = index(np.flatnonzero(neighbor == PATCH['wall']))
        # Padding and boundary edges have zero coefficients but still need a
        # valid index for devices that check every gather unconditionally.
        self.adj = index(np.where(signs > 0, neighbor[faces], owner[faces]).clip(min=0))
        self.near_wall = take(self.wall, self.face).logical_and(self.sign != 0).any(1)
        self.c = self.tensor(mesh['cells'])
        self.vol = self.tensor(mesh['volumes'])
        self.dist = self.tensor(mesh['distance'])
        self.fc = self.tensor(mesh['centers'])
        self.s = self.tensor(mesh['area'])
        self.size = norm(self.s)
        self.normal = self.s/self.size[:, None]
        da = self.fc-take(self.c, self.a)
        db = take(self.c, self.b)-self.fc
        d = torch.where(self.internal[:, None], da+db, da)
        h = dot(d, self.normal)
        if not bool(((h > 0) & torch.isfinite(h)).all()):
            raise ValueError('bad face projection in selected precision')
        l, r = dot(da, self.s).abs(), dot(db, self.s).abs()
        self.weight = torch.where(self.internal, l/(l+r), 0.)
        self.coeff = self.size/torch.where(self.internal, torch.maximum(h, .05*norm(d)), h)
        self.tangent = torch.where(self.internal[:, None], self.s-scale(self.coeff, d), 0.)
        self.offset = take(self.fc, self.face)-self.c[:, None, :]
        closure = norm(self.integrate(self.s))/self.sum_faces(self.size)
        if not bool((closure < (1e-9 if dtype == torch.float64 else 1e-5)).all()):
            raise ValueError('open control volume')
        self.wall_area = self.sum_faces(self.size*self.wall)
        self.inlet = self.tensor([1., 0., 0.])

    def tensor(self, x):
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def sum_faces(self, value):
        return scale(self.sign.abs(), take(value, self.face)).sum(1)

    def integrate(self, flux):
        return scale(self.sign, take(flux, self.face)).sum(1)

    def interp(self, x):
        a = take(x, self.a)
        return a+scale(self.weight, take(x, self.b)-a)

    def grad_scalar(self, x, phi, fixed=None):
        if fixed is None:
            value = torch.where(self.outlet, 0., self.interp(x))
        else:
            copy = self.internal | self.wall | (self.outlet & (phi >= 0))
            value = torch.where(copy, self.interp(x), fixed)
        return self.integrate(scale(value, self.s))/self.vol[:, None]

    def velocity_gradient(self, u, phi):
        upstream = take(u, self.a)
        bc = torch.where((self.outlet & (phi >= 0))[:, None], upstream, self.inlet)
        bc = torch.where(self.wall[:, None], 0., bc)
        val = torch.where(self.internal[:, None], self.interp(u), bc)
        grad = self.integrate(val[:, :, None]*self.s[:, None, :])/self.vol[:, None, None]
        valid = self.sign != 0
        other = torch.where(take(self.internal, self.face)[:, :, None],
                            take(u, self.adj), take(bc, self.face))
        jump = torch.where(valid[:, :, None], other-u[:, None, :], 0.)
        hi = jump.amax(1).clamp_min(0.)
        lo = jump.amin(1).clamp_max(0.)
        diff = (grad[:, None, :, :]*self.offset[:, :, None, :]).sum(-1)
        bound = torch.where(diff > 0, hi[:, None, :], lo[:, None, :])
        active = valid[:, :, None] & (diff.abs() > 1e-15)
        factor = torch.where(active, bound/torch.where(active, diff, 1.), 1.).amin(1).clamp_max(1.)
        return grad*factor[:, :, None], bc

    def boundary_grad(self, grad, bc, u):
        g = take(grad, self.a)
        sn = scale(self.coeff/self.size, bc-take(u, self.a))
        return g+(sn-apply(g, self.normal))[:, :, None]*self.normal[:, None, :]

    def limited(self, x, dx):
        bound = self.coeff*(take(x, self.b)-take(x, self.a)).abs()
        return torch.clamp(dot(self.interp(dx), self.tangent), -bound, bound)


class Transport:
    """Relaxed upwind transport with parallel Jacobi instead of ordered sweeps."""

    def __init__(self, g, x, phi, diffusion, correction, bc, source, sink, *, omega=False):
        self.g = g
        velocity = x.ndim == 2
        sign = g.sign
        w = take(diffusion, g.face)+(-sign*take(phi, g.face)).clamp_min(0.)
        self.edge = torch.where(take(g.internal, g.face) & (sign != 0), w, 0.)
        self.total = self.edge.sum(1)
        fixed = ~g.internal & (~g.outlet | (phi < 0))
        if not velocity:
            fixed = fixed & ~g.wall
        boundary = torch.where(fixed, diffusion-phi, 0.)
        raw = self.total+sink+g.sum_faces(boundary)
        self.diag = 2*torch.maximum(raw.abs(), self.total)
        self.rhs = (source+g.integrate(correction)+g.sum_faces(scale(boundary, bc))
                    +scale(self.diag-raw, x))
        if omega:
            self.edge = torch.where(g.near_wall[:, None], 0., self.edge)
            self.total = torch.where(g.near_wall, 0., self.total)
            self.diag = torch.where(g.near_wall, 1., self.diag)
            self.rhs = torch.where(g.near_wall, x, self.rhs)
        self.omega = omega

    def neighbors(self, x):
        return scale(self.edge, take(x, self.g.adj)).sum(1)

    def solve(self, x):
        ax = scale(self.diag, x)-self.neighbors(x)
        if self.omega:
            free = ~self.g.near_wall
            mean = (x*free).sum()/free.sum()
        else:
            mean = x.mean(0)
        base = scale(self.diag-self.total, mean.expand_as(x))
        normal = (ax-base).abs()+(self.rhs-base).abs()
        if self.omega:
            normal = normal*free
        norm0 = normal.sum().clamp_min(1e-28)
        initial = (self.rhs-ax).abs().sum()
        # The relaxed rows have an absolute off-diagonal sum <= 1/2 diagonal.
        inv = self.diag.reciprocal()
        for _ in range(8):
            x = scale(inv, self.rhs+self.neighbors(x))
        final = (self.rhs+self.neighbors(x)-scale(self.diag, x)).abs().sum()
        floor = 1e-11 if x.dtype == torch.float64 else 2e-5
        if not bool(final <= torch.maximum(.05*initial, floor*norm0)):
            raise RuntimeError('transport true residual failed')
        return x, initial/norm0


class _RingTopology:
    """Verify body_grid numbering before using cell blocks (layer, axial, sector)."""

    def __init__(self, owner, neighbor, n, shape, index):
        nx, ns, nz = shape
        if (not all(isinstance(v, int) for v in shape) or min(shape) < 3
                or nx*ns*nz != n or nx > 512 or nz*nx*nx > 32_000_000):
            raise ValueError('invalid or oversized ring shape')
        self.shape = tuple(shape)
        cells = np.arange(n).reshape(nz, nx, ns)

        def faces(delta, expected):
            ids = np.flatnonzero((neighbor >= 0) & (neighbor-owner == delta))
            if not np.array_equal(owner[ids], expected.ravel()):
                raise ValueError('ring shape does not match face ordering')
            return ids

        axial = faces(ns, cells[:, :-1])
        radial = faces(nx*ns, cells[:-1])
        faces(1, cells[:, :, :-1])
        faces(1-ns, cells[:, :, -1])
        if np.count_nonzero(neighbor >= 0) != len(axial)+len(radial)+n:
            raise ValueError('unexpected connections across rings')
        self.axial = index(axial)
        self.radial = index(radial)


class _RingCorrection:
    """One Galerkin correction P (P^T A P)^-1 P^T r, P constant per ring.

    Circumferential edges cancel exactly. The remaining system is block
    tridiagonal; factor once per outer sweep, not once per pressure RHS.
    """

    def __init__(self, rings, d, anchor):
        nx, ns, nz = self.shape = rings.shape
        east = take(d, rings.axial).view(nz, nx-1, ns).sum(-1)
        up = take(d, rings.radial).view(nz-1, nx, ns).sum(-1)
        diag = anchor.view(nz, nx, ns).sum(-1)
        diag[:, :-1] += east
        diag[:, 1:] += east
        diag[:-1] += up
        diag[1:] += up
        blocks = diag.diag_embed()-east.diag_embed(1)-east.diag_embed(-1)
        self.up = up
        self.inverse = []
        for i in range(nz):
            block = blocks[i]
            if i:
                block = block-up[i-1, :, None]*self.inverse[-1]*up[i-1, None, :]
            self.inverse.append(torch.cholesky_inverse(torch.linalg.cholesky(block)))

    def __call__(self, residual):
        nx, ns, nz = self.shape
        rhs = residual.view(nz, nx, ns).sum(-1)
        x = []
        for i, inv in enumerate(self.inverse):
            b = rhs[i] if not i else rhs[i]+self.up[i-1]*x[-1]
            x.append(inv@b)
        for i in reversed(range(nz-1)):
            x[i] = x[i]+self.inverse[i]@(self.up[i]*x[i+1])
        return torch.stack(x)[:, :, None].expand(nz, nx, ns).reshape(-1)


def _laplacian(x, anchor, edges, adj):
    return anchor*x+(edges*(x[:, None]-take(x, adj))).sum(1)


def _pcg_step(x, r, p, rz, anchor, edges, adj, inv, tiny):
    """One tensor-only step; stopping and true-residual checks stay outside."""
    ap = _laplacian(p, anchor, edges, adj)
    alpha = rz/(p*ap).sum().clamp_min(tiny)
    x = x+alpha*p
    r = r-alpha*ap
    z = r*inv
    next_rz = (r*z).sum()
    p = z+(next_rz/rz.clamp_min(tiny))*p
    return x, r, p, next_rz


class Pressure:
    """Matrix-free outlet-anchored Laplacian; no dense matrix or host solve."""

    def __init__(self, g, d):
        self.g = g
        self.anchor = g.sum_faces(torch.where(g.outlet, d, 0.))
        self.edges = take(d*g.internal, g.face)*g.sign.abs()
        self.diag = self.edges.sum(1)+self.anchor
        self.inv = self.diag.reciprocal()
        self.single = g.dtype == torch.float32
        self.correction = _RingCorrection(g.rings, d, self.anchor) if g.rings else None

    def matvec(self, x):
        return _laplacian(x, self.anchor, self.edges, self.g.adj)

    def solve(self, x, source, max_steps=2000):
        ax = self.matvec(x)
        r = source-ax
        base = self.anchor*x.mean()
        normal = ((source-base).abs()+(ax-base).abs()).sum().clamp_min(1e-28)
        first = r.abs().sum()
        absolute = (8e-7 if self.single else 1e-10)*normal
        # A small unsolved azimuthal component can grow in the next SST sweep.
        # Use the original, uncorrected residual with a tighter ring target.
        relative = 1e-5 if self.correction is not None else .001
        goal = torch.maximum(absolute, relative*first)
        # Accumulate the small correction independently in single precision.
        # Repeatedly adding it to a large existing field loses low bits.
        if self.single:
            previous = x
            x = torch.zeros_like(x)
        if self.correction is not None and max_steps > 0 and bool(first > goal):
            # Never reset the stopping tolerance to the corrected residual.
            x = x+self.correction(r)
            r = source-self.matvec(x)
        z = r*self.inv
        rz = (r*z).sum()
        p = z
        it = 0
        step = self.g.pcg_step
        coefficients = (self.anchor, self.edges, self.g.adj, self.inv, self.g.tiny)
        # Check in short blocks so accelerators need not synchronize each dot.
        while it < max_steps and not bool(r.abs().sum() <= goal):
            for _ in range(min(8, max_steps-it)):
                x, r, p, rz = step(x, r, p, rz, *coefficients)
                it += 1
            if not bool(torch.isfinite(rz)):
                raise RuntimeError('PCG breakdown')
        if self.single:
            x = previous+x
        check = (source-self.matvec(x)).abs().sum()
        if not bool(check <= torch.maximum(10*absolute, (10*relative)*first)+1e-22):
            raise RuntimeError(f'pressure true residual failed after {it} iterations')
        return x, first/normal, it


class Flow:
    """Unit inlet speed, no slip hull, steady SIMPLEC/SST cold start."""

    def __init__(self, grid):
        g = self.g = grid
        self.nu = 1/RE
        self.u = g.inlet.expand(g.n, 3).clone()
        self.p = g.vol.new_zeros(g.n)
        self.k = torch.full_like(self.p, K_IN)
        self.omega = torch.full_like(self.p, W_IN)
        self.phi = torch.where(g.wall, 0., g.s[:, 0])
        self.nutw = torch.zeros_like(self.phi)
        self.grad, self.bc = g.velocity_gradient(self.u, self.phi)
        y, w = g.dist, self.omega
        a = torch.maximum(2*self.k.sqrt()/(.09*w*y), 500*self.nu/(y*y*w))
        self.nut = .31*self.k/torch.maximum(.31*w, a.square().tanh()*strain(self.grad).sqrt())
        self.wall_viscosity()

    def wall_viscosity(self):
        g, nu = self.g, self.nu
        y = take(g.dist, g.a)
        speed = norm(take(self.u, g.a))
        du = speed*g.coeff/g.size
        ut = ((nu+self.nutw)*du).sqrt()
        active = g.wall & (ut > 0)
        for _ in range(10):
            t = torch.where(active, ut, 1.)
            z = (.41*speed/t).clamp_max(50.)
            exp2 = z.expm1()-z-.5*z*z
            value = speed/t+(exp2-z*z*z/6)/9.8-y*t/nu
            change = value/(y/nu+speed/(t*t)+z*exp2/(9.8*t))
            ut = torch.where(active, t+change, ut)
            active = active & (change.abs() >= .01*t) & (ut > 0)
        self.nutw = torch.where(g.wall, (ut.square()/du.clamp_min(g.tiny)-nu).clamp_min(0.), 0.)
        self.yp = torch.where(g.wall, ut*y/nu, 0.)

    def forces(self):
        g = self.g
        t = g.boundary_grad(self.grad, self.bc, self.u)
        cp = (take(self.p, g.a)*g.s[:, 0]*g.wall).sum()
        cv = -((self.nu+self.nutw)*(apply(t, g.s)+stress(t, g.s))[:, 0]*g.wall).sum()
        return cp*(2/AREA), cv*(2/AREA)

    def momentum(self, dp):
        g, u, phi = self.g, self.u, self.phi
        mu = self.nu+self.nut
        mu_f = torch.where(g.wall, self.nu+self.nutw, g.interp(mu))
        ga = g.interp(self.grad)
        skew = apply(ga, g.tangent)
        jump = take(u, g.b)-take(u, g.a)
        factor = (g.coeff*norm(jump)/norm(skew).clamp_min(g.tiny)).clamp_max(1.)
        weighted = g.interp(scale(mu, self.grad))
        up = torch.where(phi > 0, g.a, g.b)
        corr = apply(take(self.grad, up), g.fc-take(g.c, up))
        cap = scale(torch.where(phi > 0, g.weight, g.weight-1), jump)
        fraction = (dot(corr, cap)/dot(corr, corr).clamp_min(g.tiny)).clamp(0., 1.)
        interior = stress(weighted, g.s)+scale(factor*mu_f, skew)-scale(fraction*phi, corr)
        gb = g.boundary_grad(self.grad, self.bc, u)
        deferred = torch.where(g.internal[:, None], interior, scale(mu_f, stress(gb, g.s)))
        return Transport(g, u, phi, mu_f*g.coeff, deferred, self.bc,
                         scale(-g.vol, dp), torch.zeros_like(self.p))

    def pressure_velocity(self):
        g, old = self.g, self.p
        dp = g.grad_scalar(old, self.phi)
        m = self.momentum(dp)
        u, res_u = m.solve(self.u)
        r = g.vol/m.diag
        rt = g.vol/torch.maximum(m.diag-m.total, .1*m.diag)
        h = (m.rhs+m.neighbors(u))/m.diag[:, None]+scale(r, dp)
        mt = g.interp(rt)
        old_a = take(old, g.a)
        delta = (take(old, g.b)-old_a)*g.coeff+g.limited(old, dp)
        predicted = dot(g.interp(h), g.s)+(mt-g.interp(r))*delta
        outlet = dot(take(h, g.a), g.s)-take(rt-r, g.a)*old_a*g.coeff
        predicted = torch.where(g.internal, predicted, torch.where(g.outlet, outlet, dot(self.bc, g.s)))
        h = h+scale(rt-r, dp)
        d = torch.where(g.internal | g.outlet, mt*g.coeff, 0.)
        projection = Pressure(g, d)
        p, it = old, 0
        for j in range(3):
            if j:
                dp = g.grad_scalar(p, self.phi)
            q = predicted-mt*g.limited(p, dp)
            p, initial, steps = projection.solve(p, -g.integrate(q))
            it += steps
            if j == 0:
                res_p = initial
        self.phi = q+d*(take(p, g.a)-torch.where(g.internal, take(p, g.b), 0.))
        self.p = .7*old+.3*p
        self.u = h-scale(rt, g.grad_scalar(self.p, self.phi))
        self.grad, self.bc = g.velocity_gradient(self.u, self.phi)
        return res_u, res_p, it

    def wall_sources(self, production):
        g, nu = self.g, self.nu
        y, k = take(g.dist, g.a), take(self.k, g.a)
        du = norm(take(self.u, g.a))*g.coeff/g.size
        rey = y*k.sqrt()/nu
        lam = (-rey/11).exp()
        turb = 1-lam
        yp = math.sqrt(.3)*rey
        up = (9.8*yp).log()/.41
        us = (lam*nu*du+turb*.3*k).sqrt()
        prod = us*du*y/up
        generation = lam*take(production, g.a)+turb*prod.square()/(nu*.41*yp)
        frequency = lam*80*nu/y.square()+turb*us/(.3*.41*y)

        def reduce(x, default):
            wall_sum = g.sum_faces(torch.where(g.wall, x*g.size, 0.))
            return torch.where(g.near_wall, wall_sum/g.wall_area.clamp_min(g.tiny), default)

        self.omega = reduce(frequency, self.omega)
        return reduce(generation, production)

    def turbulence(self, div):
        g, nu, y = self.g, self.nu, self.g.dist
        strain2 = strain(self.grad)
        rate = strain2-2/3*trace(self.grad).square()
        prod = self.wall_sources(self.nut*rate)
        k, w = self.k, self.omega
        dk = g.grad_scalar(k, self.phi, K_IN)
        dw = g.grad_scalar(w, self.phi, W_IN)
        cd = 2*.856*dot(dk, dw)/w
        a, b = k.sqrt()/(.09*w*y), 500*nu/(y*y*w)
        arg = torch.minimum(torch.maximum(a, b), 4*.856*k/(cd.clamp_min(1e-10)*y*y)).clamp_max(10.)
        f1 = arg.square().square().tanh()
        f2 = torch.maximum(2*a, b).square().tanh()
        gamma = .44+(5/9-.44)*f1
        beta = .0828+(.075-.0828)*f1
        limit = .9/.31*w*torch.maximum(.31*w, f2*strain2.sqrt())
        cross = (f1-1)*cd/w*g.vol
        for omega in (True, False):
            if omega:
                x, dx, inlet = w, dw, W_IN
                ratio = .856+(.5-.856)*f1
                src = g.vol*gamma*torch.minimum(rate, limit)-cross.clamp_max(0.)*w
                sink = g.vol*beta*w+cross.clamp_min(0.)
            else:
                x, dx, inlet = k, dk, K_IN
                ratio = 1-.15*f1
                src = g.vol*torch.minimum(prod, .9*k*self.omega)
                sink = g.vol*.09*self.omega
            dilate = 2/3*div*(gamma if omega else 1.)
            src = src-dilate.clamp_max(0.)*x
            sink = sink+dilate.clamp_min(0.)
            mu = g.interp(nu+self.nut*ratio)
            eq = Transport(g, x, self.phi, mu*g.coeff, mu*g.limited(x, dx),
                           torch.full_like(self.phi, inlet), src, sink, omega=omega)
            value, residual = eq.solve(x)
            if omega:
                self.omega, res_w = value, residual
            else:
                self.k, res_k = value, residual
            self.omega = torch.maximum(self.omega, self.k/(1e5*nu))
        self.nut = .31*self.k/torch.maximum(.31*self.omega, f2*strain2.sqrt())
        self.wall_viscosity()
        return res_k, res_w

    def step(self):
        g = self.g
        ru, rp, it = self.pressure_velocity()
        div = g.integrate(self.phi)
        rk, rw = self.turbulence(div)
        cp, cv = self.forces()
        yp = take(self.yp, g.wall_ids)
        totals = torch.stack([cp+cv, cp, cv, ru, rp, rk, rw, div.abs().sum()/g.vol.sum(),
                              div.sum()/g.vol.sum(), (div.abs()/g.vol).amax(), norm(self.u).amax(),
                              yp.amin(), yp.amax(), self.k.amin(), self.omega.amin(), self.nut.amax()])
        if totals.device != g.device or totals.dtype != g.dtype:
            raise RuntimeError('unexpected output device or precision')
        values = totals.detach().cpu().tolist()
        if not all(map(math.isfinite, values)) or values[10] > 100 or min(values[13:15]) <= 0:
            raise RuntimeError('divergent flow or invalid SST state')
        return (*values[:13], it)
