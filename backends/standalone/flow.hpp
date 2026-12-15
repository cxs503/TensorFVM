// SPDX-License-Identifier: GPL-3.0-or-later
// Incompressible, unit-speed, constant-viscosity SUBOFF benchmark kernel.
// Algorithm conventions: Foundation 12 SIMPLEC, bounded linear upwind,
// cell-limited Gauss gradient, SST and blended near-wall production.
#pragma once
#include "linear.hpp"

namespace tfvm {
constexpr double kIn=3.75e-5, omegaIn=.22360679774997896;
constexpr double Aref=.010681729202398342;
constexpr V inlet{1,0,0};
struct History {
    double U=0,p=0,k=0,omega=0,local=0,global=0,divMax=0,speed=0;
    double pressure=0,viscous=0,ypMin=1e30,ypMax=0;
    int iterations=0;
};
struct Flow {
    const Grid& g;
    const double nu;
    Transport<V> momentum;
    Transport<double> scalar;
    Pressure projection;
    Vectors u,bc,guP;
    Field p,k,omega,nut,phi,nutw,yp;
    vector<G> grad;
    History record;
    explicit Flow(const Grid& mesh,double re):
        g(mesh),nu(1/re),momentum(mesh),scalar(mesh),projection(mesh),
        u(g.n,inlet),bc(g.nf),guP(g.n),p(g.n),k(g.n,kIn),omega(g.n,omegaIn),
        nut(g.n,kIn/omegaIn),phi(g.nf),nutw(g.nf),yp(g.nf),grad(g.n){
        for(int f=0;f<g.nf;f++)phi[f]=g.face[f].b==Wall?0:g.s[f].x;
        gradientU();
        // Startup strain is large near a stationary wall even for uniform U.
        for(int i=0;i<g.n;i++){
            double y=g.dist[i],w=omega[i];
            double arg=max(2*std::sqrt(k[i])/(.09*w*y),500*nu/(y*y*w));
            nut[i]=.31*k[i]/max(.31*w,std::tanh(arg*arg)*std::sqrt(grad[i].strain2()));
        }
        wall_viscosity();
    }
    V boundaryVelocity(int f) const {
        auto [a,b]=g.face[f];
        if(b==Wall)return {};
        return b==Outlet && phi[f]>=0?u[a]:inlet;
    }
    // Gauss face interpolation followed by one component-wise cell limiter.
    void gradientU(){
        Vectors lo=u,hi=u,limit(g.n,V{1,1,1});
        std::fill(grad.begin(),grad.end(),G{});
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            V val;
            if(b>=0){
                val=g.interp(u,f);
                grad[b].add(val,g.s[f]*(-1));
                hi[b]=upper(hi[b],u[a]); lo[b]=lower(lo[b],u[a]);
            }else val=bc[f]=boundaryVelocity(f);
            grad[a].add(val,g.s[f]);
            hi[a]=upper(hi[a],b>=0?u[b]:val); lo[a]=lower(lo[a],b>=0?u[b]:val);
        }
        for(int i=0;i<g.n;i++){
            auto& t=grad[i];
            t.x=t.x/g.vol[i]; t.y=t.y/g.vol[i]; t.z=t.z/g.vol[i];
        }
        auto restrict_cell=[&](int i,int f){
            V diff=grad[i].apply(g.fc[f]-g.c[i]),up=hi[i]-u[i],dn=lo[i]-u[i];
            auto bound=[](double v,double a,double b){return v>1e-15?a/v:(v< -1e-15?b/v:1.);};
            limit[i]=lower(limit[i],{bound(diff.x,up.x,dn.x),bound(diff.y,up.y,dn.y),bound(diff.z,up.z,dn.z)});
        };
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            restrict_cell(a,f);
            if(b>=0)restrict_cell(b,f);
        }
        for(int i=0;i<g.n;i++){
            grad[i].x=grad[i].x*limit[i].x;
            grad[i].y=grad[i].y*limit[i].y;
            grad[i].z=grad[i].z*limit[i].z;
        }
    }
    G boundaryGradient(int f) const {
        int i=g.face[f].a;
        V n=g.s[f]/g.area[f];
        G t=grad[i];
        t.add((bc[f]-u[i])*(g.coeff[f]/g.area[f])-t.apply(n),n);
        return t;
    }
    void gradient(const Field& x,Vectors& res,double value,bool pressure=false) const {
        std::fill(res.begin(),res.end(),V{});
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            double val;
            if(b>=0)val=g.interp(x,f);
            else if(pressure)val=b==Outlet?0:x[a];
            else val=b==Wall||(b==Outlet && phi[f]>=0)?x[a]:value;
            V flux=g.s[f]*val;
            res[a]+=flux;
            if(b>=0)res[b]-=flux;
        }
        for(int i=0;i<g.n;i++)res[i]=res[i]/g.vol[i];
    }
    void assembleMomentum(){
        Field diffusion(g.nf);
        Vectors deferred(g.nf),src(g.n);
        #pragma omp parallel for schedule(static)
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            if(b>=0){
                double t=g.weight[f];
                double va=nu+nut[a],vb=nu+nut[b];
                double mu=va*(1-t)+vb*t;
                diffusion[f]=mu*g.coeff[f];
                V skew=grad[a].apply(g.tangent[f])*(1-t)+grad[b].apply(g.tangent[f])*t;
                double norm=mag(skew);
                if(norm>0)skew=skew*min(1.,g.coeff[f]*mag(u[b]-u[a])/norm);
                V stress=grad[a].stressCorrection(g.s[f])*(va*(1-t))
                        +grad[b].stressCorrection(g.s[f])*(vb*t);
                int up=phi[f]>0?a:b;
                V corr=grad[up].apply(g.fc[f]-g.c[up]);
                V cap=(u[b]-u[a])*(up==a?t:t-1);
                double factor=std::clamp(dot(corr,cap)/max(dot(corr,corr),1e-300),0.,1.);
                deferred[f]=stress+skew*mu-corr*(factor*phi[f]);
            }else{
                double mu=nu+(b==Wall?nutw[f]:nut[a]);
                diffusion[f]=mu*g.coeff[f];
                deferred[f]=boundaryGradient(f).stressCorrection(g.s[f])*mu;
            }
        }
        for(int i=0;i<g.n;i++)src[i]=guP[i]*(-g.vol[i]);
        momentum.assemble(phi,diffusion,deferred,bc,src,Field(g.n),u,true);
    }

    double limitedCorrection(int f,const Field& x,const Vectors& dx) const {
        auto [a,b]=g.face[f];
        double bound=mag(x[b]-x[a])*g.coeff[f];
        return std::clamp(dot(g.interp(dx,f),g.tangent[f]),-bound,bound);
    }
    void pressureVelocity(){
        gradient(p,guP,0,true);
        assembleMomentum();
        record.U=momentum.solve(u);
        Field r(g.n),rt(g.n),d(g.nf),pred(g.nf),source(g.n);
        Vectors h(g.n);
        #pragma omp parallel for schedule(static)
        for(int i=0;i<g.n;i++){
            double ap=momentum.diag[i];
            r[i]=g.vol[i]/ap;
            rt[i]=g.vol[i]/max(ap-momentum.sum[i],.1*ap);
            h[i]=(momentum.rhs[i]+momentum.neighbors(i,u))/ap+guP[i]*r[i];
        }
        #pragma omp parallel for schedule(static)
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            if(b>=0){
                double mt=g.interp(rt,f);
                pred[f]=dot(g.interp(h,f),g.s[f])+(mt-g.interp(r,f))*(
                     (p[b]-p[a])*g.coeff[f]+limitedCorrection(f,p,guP));
                d[f]=mt*g.coeff[f];
            }else if(b==Outlet){
                pred[f]=dot(h[a],g.s[f])-(rt[a]-r[a])*p[a]*g.coeff[f];
                d[f]=rt[a]*g.coeff[f];
            }else pred[f]=dot(bc[f],g.s[f]);
        }
        for(int i=0;i<g.n;i++)h[i]+=guP[i]*(rt[i]-r[i]);
        projection.update(d);
        Field old=p;
        for(int solve=0;solve<3;solve++){
            if(solve)gradient(p,guP,0,true);
            std::fill(source.begin(),source.end(),0.);
            for(int f=0;f<g.nf;f++){
                auto [a,b]=g.face[f];
                double q=pred[f];
                if(b>=0){
                    q-=g.interp(rt,f)*limitedCorrection(f,p,guP);
                    source[b]+=q;
                }
                source[a]-=q;
                phi[f]=q;
            }
            double initial=projection.solve(p,source,record.iterations);
            if(!solve)record.p=initial;
        }
        std::fill(source.begin(),source.end(),0.);
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            phi[f]+=d[f]*(p[a]-(b>=0?p[b]:0.));
            source[a]+=phi[f];
            if(b>=0)source[b]-=phi[f];
        }
        double volume=0;
        for(int i=0;i<g.n;i++){
            p[i]=.7*old[i]+.3*p[i];
            record.local+=mag(source[i]); record.global+=source[i];volume+=g.vol[i];
            record.divMax=max(record.divMax,mag(source[i])/g.vol[i]);
        }
        record.local/=volume; record.global/=volume;
        gradient(p,guP,0,true);
        for(int i=0;i<g.n;i++){
            u[i]=h[i]-guP[i]*rt[i];
            record.speed=max(record.speed,mag(u[i]));
        }
        gradientU();
    }
    void wall_viscosity(){
        for(int f:g.wall){
            int i=g.face[f].a;
            double y=g.dist[i],speed=mag(u[i]),du=speed*g.coeff[f]/g.area[f];
            double ut=std::sqrt((nu+nutw[f])*du);
            for(int step=0;step<10 && ut>1e-150;step++){
                double z=min(50.,.41*speed/ut);
                double exp2=std::expm1(z)-z-.5*z*z;
                double value=speed/ut+(exp2-z*z*z/6)/9.8-y*ut/nu;
                double change=value/(y/nu+speed/(ut*ut)+z*exp2/(9.8*ut));
                ut+=change;
                if(mag(change)<.01*mag(ut-change))break;
            }
            nutw[f]=max(0.,ut*ut/max(du,1e-150)-nu);
            yp[f]=ut*y/nu;
        }
    }
    void forces(){
        for(int f:g.wall){
            int a=g.face[f].a;
            auto t=boundaryGradient(f);
            record.pressure+=p[a]*g.s[f].x;
            record.viscous-=(nu+nutw[f])*(t.apply(g.s[f])+t.stressCorrection(g.s[f])).x;
            record.ypMin=min(record.ypMin,yp[f]);record.ypMax=max(record.ypMax,yp[f]);
        }
        record.pressure*=2/Aref;
        record.viscous*=2/Aref;
    }

    void wall_sources(Field& production){
        Field weights(g.n),generation(g.n),frequency(g.n);
        for(int f:g.wall){
            int i=g.face[f].a;
            double y=g.dist[i],du=mag(u[i])*g.coeff[f]/g.area[f];
            double rey=y*std::sqrt(k[i])/nu;
            double lam=std::exp(-rey/11),turb=1-lam;
            double yplus=std::sqrt(.3)*rey;
            double uplus=std::log(9.8*yplus)/.41;
            double us=std::sqrt(lam*nu*du+turb*.3*k[i]);
            double prod=us*du*y/uplus;
            weights[i]+=g.area[f];
            generation[i]+=g.area[f]*(lam*production[i]+turb*prod*prod/(nu*.41*yplus));
            frequency[i]+=g.area[f]*(lam*80*nu/(y*y)+turb*us/(.3*.41*y));
        }
        for(int i=0;i<g.n;i++)if(weights[i]>0){
            omega[i]=frequency[i]/weights[i];
            production[i]=generation[i]/weights[i];
        }
    }
    void turbulentTransport(){
        Field strain(g.n),production(g.n),f1(g.n),f2(g.n),crossDiff(g.n),div(g.n);
        for(int i=0;i<g.n;i++){
            strain[i]=grad[i].strain2();
            production[i]=nut[i]*(strain[i]-2./3*grad[i].trace()*grad[i].trace());
        }
        wall_sources(production);
        Vectors dk(g.n),dw(g.n);
        gradient(k,dk,kIn); gradient(omega,dw,omegaIn);
        #pragma omp parallel for schedule(static)
        for(int i=0;i<g.n;i++){
            double y=g.dist[i],w=omega[i];
            double cd=2*.856*dot(dk[i],dw[i])/w;
            crossDiff[i]=cd;
            double a=std::sqrt(k[i])/(.09*w*y),b=500*nu/(y*y*w);
            double x=min({max(a,b),4*.856*k[i]/(max(cd,1e-10)*y*y),10.});
            f1[i]=std::tanh(x*x*x*x);
            double v=max(2*a,b);
            f2[i]=std::tanh(v*v);
        }
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            div[a]+=phi[f];
            if(b>=0)div[b]-=phi[f];
        }
        Field diffusion(g.nf),corr(g.nf),coeff(g.n),source(g.n),sink(g.n);
        for(bool wEq:{true,false}){
            Field& x=wEq?omega:k;
            const auto& dx=wEq?dw:dk;
            #pragma omp parallel for schedule(static)
            for(int i=0;i<g.n;i++){
                double w=omega[i],blend=f1[i],vol=g.vol[i];
                double ratio=wEq?.856+(.5-.856)*blend:1-.15*blend;
                coeff[i]=nu+nut[i]*ratio;
                if(wEq){
                    double gamma=.44+(5./9-.44)*blend;
                    double beta=.0828+(.075-.0828)*blend;
                    double rate=strain[i]-2./3*grad[i].trace()*grad[i].trace();
                    double limit=.9/.31*w*max(.31*w,f2[i]*std::sqrt(strain[i]));
                    source[i]=vol*gamma*min(rate,limit);
                    sink[i]=vol*beta*w;
                    double cd=(blend-1)*crossDiff[i]/w*vol;
                    source[i]-=min(0.,cd)*w; sink[i]+=max(0.,cd);
                }else{
                    source[i]=vol*min(production[i],.9*k[i]*w);
                    sink[i]=vol*.09*w;
                }
                double dilate=2./3*div[i]*(wEq?.44+(5./9-.44)*blend:1.);
                source[i]-=min(0.,dilate)*x[i]; sink[i]+=max(0.,dilate);
            }
            #pragma omp parallel for schedule(static)
            for(int f=0;f<g.nf;f++){
                auto [a,b]=g.face[f];
                double d=b>=0?g.interp(coeff,f):coeff[a];
                diffusion[f]=d*g.coeff[f];
                corr[f]=b>=0?d*limitedCorrection(f,x,dx):0;
            }
            scalar.assemble(phi,diffusion,corr,Field(g.nf,wEq?omegaIn:kIn),source,sink,x,false);
            if(wEq){
                for(int f:g.wall){
                    int i=g.face[f].a;
                    scalar.rhs[i]=x[i];scalar.diag[i]=1;scalar.sum[i]=0;
                    for(int l=g.row[i];l<g.row[i+1];l++)scalar.edge[l]=0;
                }
                record.omega=scalar.solve(x,true);
            }else record.k=scalar.solve(x);
            for(int i=0;i<g.n;i++){
                if(!(k[i]>0 && std::isfinite(omega[i]+k[i])))
                    throw std::runtime_error("invalid SST state");
                omega[i]=max(omega[i],k[i]/(1e5*nu));
            }
        }
        for(int i=0;i<g.n;i++)nut[i]=.31*k[i]/max(.31*omega[i],f2[i]*std::sqrt(strain[i]));
        wall_viscosity();
    }
    void step(){
        record={};
        pressureVelocity();
        turbulentTransport();
        forces();
        if(!std::isfinite(record.pressure+record.viscous+record.speed+record.local)
            ||record.speed>100)throw std::runtime_error("divergent flow");
    }
};
} // namespace tfvm
