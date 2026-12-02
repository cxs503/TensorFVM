"""A continuous solenoidal velocity interpolant for a planar MAC field."""
import numpy as np


class MACStreamfunction:
    """Bicubic Hermite streamfunction with the MAC normal flux on each face.

    The input must be discretely divergence-free. The top-minus-bottom
    streamfunction difference is constructed from u. The residual on v faces
    is reported so the effect of projection tolerance can be checked.
    """
    def __init__(self, u, v, dx, dy, *, no_slip_lids=True):
        self.dx, self.dy = dx, dy
        self.ny, self.nx = u.shape[0], v.shape[1]
        if min(self.nx,self.ny) < 2 or u.shape != (self.ny,self.nx+1) or v.shape != (self.ny+1,self.nx):
            raise ValueError("use a two-dimensional MAC grid with at least two cells per axis")
        psi = np.empty((self.ny+1,self.nx+1),dtype=np.float64)
        psi[0,0] = 0.
        psi[0,1:] = -np.cumsum(v[0],dtype=np.float64)*dx
        psi[1:] = psi[0]+np.cumsum(u,axis=0,dtype=np.float64)*dy
        self.max_face_mismatch = float(np.abs(-np.diff(psi,axis=1)/dx-v).max())
        # Derivatives in local cell coordinates. With uniform spacing each
        # shared node has the same first and mixed derivatives for all patches.
        gx = np.gradient(psi,axis=1,edge_order=2)
        gy = np.gradient(psi,axis=0,edge_order=2)
        if no_slip_lids:
            gy[[0,-1]] = 0.
        gxy = np.gradient(gy,axis=1,edge_order=2)

        # Rows encode low/high values and derivatives in y. Within each
        # row the four columns encode the same constraints in x.
        low, high = slice(None,-1), slice(1,None)
        def row(values, derivatives, ys):
            return np.stack((values[ys,:-1], values[ys,1:], derivatives[ys,:-1], derivatives[ys,1:]), axis=-1)
        data = np.stack((row(psi,gx,low),row(psi,gx,high),row(gy,gxy,low),row(gy,gxy,high)),axis=-2)
        hermite = np.array([[1,0,0,0],[0,0,1,0],[-3,3,-2,-1],[2,-2,1,1]])
        self.coefficients = hermite@data@hermite.T

    def __call__(self, points):
        x = points[:,0]/self.dx
        y = points[:,1]/self.dy
        i = np.clip(np.floor(x).astype(int),0,self.nx-1)
        j = np.clip(np.floor(y).astype(int),0,self.ny-1)
        x, y = x-i, y-j
        c = self.coefficients[j,i]
        # Horner evaluation first along x and then along y, including both
        # derivatives of the same polynomial to preserve zero divergence.
        along_x = ((c[:,:,3]*x[:,None]+c[:,:,2])*x[:,None]+c[:,:,1])*x[:,None]+c[:,:,0]
        dx_poly = (3.*c[:,:,3]*x[:,None]+2.*c[:,:,2])*x[:,None]+c[:,:,1]
        u = ((3.*along_x[:,3]*y+2.*along_x[:,2])*y+along_x[:,1])/self.dy
        v = -(((dx_poly[:,3]*y+dx_poly[:,2])*y+dx_poly[:,1])*y+dx_poly[:,0])/self.dx
        return np.column_stack((u,v))
