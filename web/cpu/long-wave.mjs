// SPDX-License-Identifier: MIT
// Derived from the MIT TensorShip ice-water.mjs, f27fe6e. Original notice:
// MIT License
//
// Copyright (c) 2026 cxs503
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// TensorFVM linear long-wave model. Staggered face velocities, cell-average
// elevation. The moving displaced-volume field is a continuity source.
// SI, +Z up, closed external faces with a velocity sponge inside the rim.
export const waterVersion='tensorfvm.long-wave-cpu/2';
export function basinGrid({nx=192,ny=84,dx=3,dt=.02,depth=20,g=9.80665,
  x0=-261,y0=-126,sponge=12,drag=.035,obstruction=false,auditDensity=null}={}){
  if(![nx,ny,sponge].every(Number.isInteger)||Math.min(nx,ny)<4||
    ![dx,dt,depth,g,x0,y0,drag].every(Number.isFinite)||drag<0||
    Math.min(dx,dt,depth,g)<=0||sponge<0||2*sponge>Math.min(nx,ny))throw RangeError('water grid');
  const c=Math.sqrt(g*depth),cfl=Math.SQRT2*c*dt/dx;
  if(cfl>=1)throw RangeError('water CFL');
  const N=nx*ny,field=()=>new Float64Array(N);
  const eta=field(),u=field(),v=field(),damp=field(),current=field(),prior=field();
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const r=sponge?Math.max(0,1-Math.min(i,j,nx-i-1,ny-j-1)/sponge):0;
    damp[j*nx+i]=Math.exp(-(drag+3*r*r)*dt);
  }
  // Compact cubic B-spline deposit. Its partition of unity preserves volume
  // across cell crossings. No point sources are clamped to the domain edge.
  const qx=field(),qy=field();
  const bx=new Float64Array(4),by=new Float64Array(4);
  function weights(t,a){
    a[0]=(1-t)**3/6;a[1]=(4-6*t*t+3*t*t*t)/6;
    a[2]=(1+3*t+3*t*t-3*t*t*t)/6;a[3]=t**3/6;
  }
  function deposit(x,y,volume){
    const I=(x-x0)/dx-.5,J=(y-y0)/dx-.5,i=Math.floor(I),j=Math.floor(J);
    if(!Number.isFinite(I+J+volume)||volume<0||i<1||i+2>=nx||j<1||j+2>=ny)throw RangeError('水域边界超限，请重置航次');
    weights(I-i,bx);weights(J-j,by);
    for(let r=0;r<4;r++)for(let q=0;q<4;q++)
      current[(j+r-1)*nx+i+q-1]+=volume*bx[q]*by[r]/(dx*dx);
  }
  // Derivative of the same compact volume basis, in world metres. This
  // transposed scatter is the force operator, independent of probe sampling.
  const gx=new Float64Array(4),gy=new Float64Array(4);
  function derivative(t,a){
    a[0]=-.5*(1-t)**2/dx;a[1]=(1.5*t*t-2*t)/dx;
    a[2]=(.5+t-1.5*t*t)/dx;a[3]=.5*t*t/dx;
  }
  function pressure(x,y,V,area,rho=1000,out={}){
    const I=(x-x0)/dx-.5,J=(y-y0)/dx-.5,i=Math.floor(I),j=Math.floor(J);
    if(!Number.isFinite(I+J+V+area+rho)||V<0||area<0||rho<=0||i<1||i+2>=nx||j<1||j+2>=ny)
      throw RangeError('pressure footprint');
    weights(I-i,bx);weights(J-j,by);derivative(I-i,gx);derivative(J-j,gy);
    let h=0,sx=0,sy=0;
    for(let l=0;l<4;l++)for(let k=0;k<4;k++){
      const z=eta[(j+l-1)*nx+i+k-1];
      h+=z*bx[k]*by[l];sx+=z*gx[k]*by[l];sy+=z*bx[k]*gy[l];
    }
    out.p=rho*g*h;out.fx=-rho*g*V*sx;out.fy=-rho*g*V*sy;out.fz=area*out.p;
    return out;
  }
  function sample(x,y){
    const a=(x-x0)/dx-.5,b=(y-y0)/dx-.5,i=Math.floor(a),j=Math.floor(b);
    if(i<0||i+1>=nx||j<0||j+1>=ny)throw RangeError('water sample bounds');
    const k=i+j*nx,p=a-i,q=b-j;
    return (1-q)*((1-p)*eta[k]+p*eta[k+1])+q*((1-p)*eta[k+nx]+p*eta[k+nx+1]);
  }
  // Optional discrete work audit in J. Face apertures are frozen over
  // the kick and drift, then updated to the new displaced volume.
  if(auditDensity!==null&&!(Number.isFinite(auditDensity)&&auditDensity>0))
    throw RangeError('water audit density');
  const ledger=auditDensity===null?null:{},unit=auditDensity*dx*dx;
  const aperture=(k,l,D)=>obstruction ? .5*(depth-D[k]+depth-D[l]):depth;
  function energy(D){
    let sum=0;
    for(let k=0;k<N;k++){
      sum+=g*eta[k]*eta[k];
      if(k%nx!==nx-1)sum+=aperture(k,k+1,D)*u[k]**2;
      if(k+nx<N)sum+=aperture(k,k+nx,D)*v[k]**2;
    }
    return .5*unit*sum;
  }
  let steps=0,ref=0;
  function initialize(){
    steps=0;ref=0;
    for(let k=0;k<N;k++)ref+=(eta[k]-current[k])*dx*dx;
    if(obstruction)for(let k=0;k<N;k++)if(current[k]>=depth)throw RangeError('blocked water column');
    if(ledger){
      for(let k=0;k<N;k++)if((k%nx===nx-1&&u[k]!==0)||(k>=N-nx&&v[k]!==0))
        throw RangeError('open velocity boundary');
      const initial_J=energy(current);
      Object.assign(ledger,{initial_J,energy_J:initial_J,source_J:0,aperture_J:0,damping_J:0,
        integration_J:0,residual_J:0,maxResidual_J:0});
    }
    prior.set(current);current.fill(0);
  }
  function advance(){
    const kick=g*dt/dx,drift=depth*dt/dx;
    let source=0,geometry=0,damping=0,split=0;
    function face(k,l,old){
      const dv=-kick*(eta[l]-eta[k]),free=old+dv,next=damp[k]*free,H=aperture(k,l,prior);
      damping+=.5*H*(free-next)*(free+next);
      geometry+=.5*(aperture(k,l,current)-H)*next*next;
      // The drift uses the damped velocity, the kick the old elevation.
      split+=H*dv*(free-next-.5*dv);
      return next;
    }
    if(ledger){
      for(let k=0;k<N;k++){
        if(k%nx!==nx-1)u[k]=face(k,k+1,u[k]);
        if(k+nx<N)v[k]=face(k,k+nx,v[k]);
      }
    }else for(let j=0,k=0;j<ny;j++)for(let i=0;i<nx;i++,k++){
      if(i+1<nx)u[k]=damp[k]*(u[k]-kick*(eta[k+1]-eta[k]));
      if(j+1<ny)v[k]=damp[k]*(v[k]-kick*(eta[k+nx]-eta[k]));
    }
    // Frozen face area for each flux step, using the previous immersion.
    // Fluxes are computed once per face and used with opposite signs.
    let minDepth=depth;
    if(obstruction)for(let j=0,k=0;j<ny;j++)for(let i=0;i<nx;i++,k++){
      const h=depth-prior[k];
      minDepth=Math.min(minDepth,h);
      if(i+1<nx)qx[k]=u[k]*.5*(h+depth-prior[k+1]);
      if(j+1<ny)qy[k]=v[k]*.5*(h+depth-prior[k+nx]);
    }
    if(minDepth<=0)throw RangeError('blocked water column');
    let volume=0,crest=-Infinity,trough=Infinity,speed=0,sum=0;
    for(let j=0,k=0;j<ny;j++)for(let i=0;i<nx;i++,k++){
      const flux=obstruction?dt/dx*(qx[k]-(i?qx[k-1]:0)+qy[k]-(j?qy[k-nx]:0))
        :drift*(u[k]-(i?u[k-1]:0)+v[k]-(j?v[k-nx]:0));
      if(ledger){
        const d=current[k]-prior[k];
        source+=g*eta[k]*d;
        split+=.5*g*(d-flux)**2;
      }
      eta[k]+=current[k]-prior[k]-flux;
      volume+=(eta[k]-current[k])*dx*dx;
      const vv=u[k]**2+v[k]**2;
      speed=Math.max(speed,vv);sum+=g*eta[k]**2+(obstruction?u[k]*qx[k]+v[k]*qy[k]:depth*vv);
      crest=Math.max(crest,eta[k]);trough=Math.min(trough,eta[k]);
    }
    if(!Number.isFinite(sum+volume))throw Error('water divergence');
    if(obstruction)for(let k=0;k<N;k++)if(current[k]>=depth)throw RangeError('blocked water column');
    if(ledger){
      const a=ledger;
      a.source_J+=source*unit;a.aperture_J+=geometry*unit;
      a.damping_J+=damping*unit;a.integration_J+=split*unit;
      a.energy_J=energy(current);
      a.residual_J=a.initial_J+a.source_J+a.aperture_J+a.integration_J-a.damping_J-a.energy_J;
      if(!Number.isFinite(a.residual_J))throw Error('nonfinite water balance');
      a.maxResidual_J=Math.max(a.maxResidual_J,Math.abs(a.residual_J));
    }
    prior.set(current);current.fill(0);
    return {time:++steps*dt,minDepth,crest,trough,speed:Math.sqrt(speed),volumeError:volume-ref,energyPerDensity:.5*sum*dx*dx};
  }
  return {nx,ny,dx,dt,x0,y0,depth,cfl,c,eta,u,v,initialize,advance,sample,deposit,pressure,obstruction,ledger};
}
