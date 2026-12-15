// SPDX-License-Identifier: GPL-3.0-or-later
// Discrete manufactured solution (not a test of continuum convergence order).
#include "linear.hpp"
#include <iomanip>

using namespace tfvm;
int main(int argc, char** argv) {
    if(argc!=2)return 1;
    Grid g(argv[1]);
    Pressure p(g);
    Field exact(g.n), d(g.nf), phi(g.nf), source(g.n);
    for(int i=0;i<g.n;i++)
        exact[i]=std::sin(g.c[i].x)+.4*g.c[i].y-.7*g.c[i].z;
    for(int f=0;f<g.nf;f++) phi[f]=g.face[f].b==Wall?0:g.s[f].x;
    Transport<double> t(g);
    Field unit(g.n,1.), boundary(g.nf,1.);
    t.assemble(phi,g.coeff,Field(g.nf),boundary,Field(g.n),Field(g.n),unit,false);
    double constant=0;
    for(int i=0;i<g.n;i++)
        constant=max(constant,mag(t.diag[i]-t.neighbors(i,unit)-t.rhs[i])/t.diag[i]);
    std::cout<<std::setprecision(16)<<constant;
    // Change coefficients without rebuilding the aggregates. RHS is built
    // independently, by accumulating a flux on each oriented face.
    for(double scale:{0.,.3}){
        Field x(g.n);
        std::fill(source.begin(),source.end(),0.);
        for(int f=0;f<g.nf;f++){
            auto [a,b]=g.face[f];
            if(b<0 && b!=Outlet)continue;
            d[f]=g.coeff[f]*(1+scale*std::sin(3*g.fc[f].x));
            double flux=d[f]*(exact[a]-(b<0?0.:exact[b]));
            source[a]+=flux;
            if(b>=0)source[b]-=flux;
        }
        p.update(d);
        int its=0;
        for(int k=0;k<8;k++) p.solve(x,source,its);
        double error=0, norm=0;
        for(int i=0;i<g.n;i++){
            double e=x[i]-exact[i];
            error+=e*e;
            norm+=exact[i]*exact[i];
        }
        std::cout<<" "<<std::sqrt(error/norm);
    }
    std::cout<<std::endl;
}
