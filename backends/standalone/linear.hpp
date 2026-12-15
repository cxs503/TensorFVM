// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "grid.hpp"

namespace tfvm {
// Matrix form: diagonal*x - sum(weight_ij*x_j) = source. A separate
// equation diagonal is necessary for the relaxed SIMPLEC H1 correction.
template<class T> struct Transport {
    const Grid& g;
    Field diag, edge, sum;
    vector<T> rhs;
    explicit Transport(const Grid& mesh):g(mesh),diag(g.n),edge(g.links.size()),sum(g.n),rhs(g.n){}
    void assemble(const Field& phi,const Field& diffusion,const vector<T>& deferred,
                  const vector<T>& bc,const vector<T>& sources,const Field& sink,
                  const vector<T>& x,bool velocity){
        #pragma omp parallel for schedule(static)
        for(int i=0;i<g.n;i++){
            double d=0;
            T h=sources[i];
            for(int l=g.row[i];l<g.row[i+1];l++){
                int f=g.links[l].f;
                int sign=g.face[f].a==i?1:-1;
                // Upwind minus Sp(div phi): flux imbalance cancels locally.
                double w=diffusion[f]+max(0.,-phi[f]*sign);
                d+=w; edge[l]=w;
                h+=deferred[f]*sign;
            }
            sum[i]=d; diag[i]=d+sink[i]; rhs[i]=h;
        }
        for(int f:g.boundary){
            auto [i,b]=g.face[f];
            bool fixed=b==Wall?velocity:(b!=Outlet||phi[f]<0);
            double w=(fixed?diffusion[f]:0)-phi[f];
            if(!fixed && b==Outlet) w=0;
            // Convection on prescribed velocities is boundary flux, not
            // an internal upwind stencil (including far-field outflow).
            diag[i]+=w;
            rhs[i]+=bc[f]*w+deferred[f];
        }
        for(int i=0;i<g.n;i++){
            double relaxed=2*max(std::abs(diag[i]),sum[i]);
            rhs[i]+=x[i]*(relaxed-diag[i]);
            diag[i]=relaxed;
        }
    }
    T neighbors(int i,const vector<T>& x) const {
        T y{};
        for(int l=g.row[i];l<g.row[i+1];l++) y+=x[g.links[l].j]*edge[l];
        return y;
    }
    double solve(vector<T>& x, bool constrained=false){
        T mean=std::accumulate(x.begin(),x.end(),T{})/g.n;
        // The identity rows of prescribed wall omega must not dominate the
        // reported normalization. Keep the inner solve's stopping rule intact.
        vector<char> prescribed;
        T freeMean=mean;
        if(constrained){
            prescribed.resize(g.n);
            for(int f:g.wall)prescribed[g.face[f].a]=1;
            T total{};
            int count=0;
            for(int i=0;i<g.n;i++)if(!prescribed[i]){total+=x[i];count++;}
            if(!count)throw std::runtime_error("no free transport cells");
            freeMean=total/count;
        }
        double freeScale=0;
        double scale=0, first=0;
        for(int i=0;i<g.n;i++){
            T ax=x[i]*diag[i]-neighbors(i,x);
            T base=mean*(diag[i]-sum[i]);
            scale+=l1(ax-base)+l1(rhs[i]-base);
            if(constrained && !prescribed[i]){
                T ref=freeMean*(diag[i]-sum[i]);
                freeScale+=l1(ax-ref)+l1(rhs[i]-ref);
            }
            first+=l1(rhs[i]-ax);
        }
        double final=first;
        for(int sweep=0;sweep<24 && final>max(1e-12*scale,.012*first);sweep++){
            for(int i=0;i<g.n;i++)x[i]=(rhs[i]+neighbors(i,x))/diag[i];
            for(int i=g.n-1;i>=0;i--)x[i]=(rhs[i]+neighbors(i,x))/diag[i];
            final=0;
            for(int i=0;i<g.n;i++)final+=l1(rhs[i]+neighbors(i,x)-x[i]*diag[i]);
        }
        if(!std::isfinite(final)||final>max(1e-11*scale,.05*first))
            throw std::runtime_error("transport linear residual failure");
        return first/max(constrained?freeScale:scale,1e-28);
    }
};


// Piecewise constant Galerkin hierarchy on the positive pressure Laplacian.
// Aggregate the strongest available edges, preserving the outlet anchor.
// Connectivity is reused; all coarse operators are updated on each sweep.
struct Level {
    int n;
    vector<int> row, col, parent, transfer;
    Field edge,diag,anchor,inv,b,x;
    explicit Level(int size):n(size),row(n+1),diag(n),anchor(n),inv(n),b(n),x(n){}
    double neighbors(int i,const Field& u) const {
        double a=0;
        for(int l=row[i];l<row[i+1];l++) a+=edge[l]*u[col[l]];
        return a;
    }
    void diagonal(){
        for(int i=0;i<n;i++){
            double a=anchor[i];
            for(int l=row[i];l<row[i+1];l++) a+=edge[l];
            diag[i]=a; inv[i]=1/a;
        }
    }
    void restrict_matrix(Level& coarse){
        std::fill(coarse.anchor.begin(),coarse.anchor.end(),0.);
        std::fill(coarse.edge.begin(),coarse.edge.end(),0.);
        for(int i=0;i<n;i++) coarse.anchor[parent[i]]+=anchor[i];
        for(size_t l=0;l<edge.size();l++) if(transfer[l]>=0) coarse.edge[transfer[l]]+=edge[l];
        coarse.diagonal();
    }
    Level aggregate(){
        parent.assign(n,-1);
        int count=0;
        for(int i=0;i<n;i++)if(parent[i]<0){
            int mate=-1;
            double largest=0;
            for(int l=row[i];l<row[i+1];l++)if(parent[col[l]]<0 && edge[l]>largest){
                mate=col[l]; largest=edge[l];
            }
            parent[i]=count++;
            if(mate>=0)parent[mate]=parent[i];
        }
        Level out(count);
        vector<int> head(count,-1),next(n),seen(count,-1);
        for(int i=n-1;i>=0;i--){next[i]=head[parent[i]];head[parent[i]]=i;}
        transfer.assign(edge.size(),-1);
        for(int a=0;a<count;a++){
            for(int i=head[a];i>=0;i=next[i]){
                for(int l=row[i];l<row[i+1];l++){
                    int other=parent[col[l]];
                    if(other==a) continue;
                    if(seen[other]<out.row[a]){
                        seen[other]=out.col.size();
                        out.col.push_back(other);
                    }
                    transfer[l]=seen[other];
                }
            }
            out.row[a+1]=out.col.size();
        }
        out.edge.resize(out.col.size());
        restrict_matrix(out);
        return out;
    }
    void matvec(const Field& u,Field& r) const {
        #pragma omp parallel for if(n>20000) schedule(static)
        for(int i=0;i<n;i++)r[i]=diag[i]*u[i]-neighbors(i,u);
    }
    void forward(){
        for(int i=0;i<n;i++) x[i]=(b[i]+neighbors(i,x))*inv[i];
    }
    void backward(){
        for(int i=n-1;i>=0;i--) x[i]=(b[i]+neighbors(i,x))*inv[i];
    }
};

struct Pressure {
    vector<Level> levels;
    const Grid& g;
    Field r,d,ad;
    explicit Pressure(const Grid& mesh):g(mesh),r(g.n),d(g.n),ad(g.n){
        auto& top=levels.emplace_back(g.n);
        top.row=g.row;
        top.edge.resize(g.links.size());
        for(auto link:g.links)top.col.push_back(link.j);
    }
    void update(const Field& conductance){
        auto& a=levels[0];
        std::fill(a.anchor.begin(),a.anchor.end(),0.);
        for(int f:g.boundary)if(g.face[f].b==Outlet)a.anchor[g.face[f].a]+=conductance[f];
        for(size_t l=0;l<g.links.size();l++)a.edge[l]=conductance[g.links[l].f];
        a.diagonal();
        if(levels.size()>1){
            for(size_t j=1;j<levels.size();j++)levels[j-1].restrict_matrix(levels[j]);
        }else{
            while(levels.back().n>16){
                Level next=levels.back().aggregate();
                if(next.n>=levels.back().n)throw std::runtime_error("disconnected pressure grid");
                levels.push_back(std::move(next));
            }
        }
    }
    void cycle(size_t k){
        auto& a=levels[k];
        std::fill(a.x.begin(),a.x.end(),0.);
        if(k+1==levels.size()){
            for(int i=0;i<12;i++){a.forward();a.backward();}
            return;
        }
        a.forward();
        auto& s=levels[k+1];
        std::fill(s.b.begin(),s.b.end(),0.);
        for(int i=0;i<a.n;i++)s.b[a.parent[i]]+=a.b[i]+a.neighbors(i,a.x)-a.diag[i]*a.x[i];
        cycle(k+1);
        for(int i=0;i<a.n;i++)a.x[i]+=s.x[a.parent[i]];
        a.backward();
    }
    double solve(Field& x,const Field& source,int& iterations){
        auto& a=levels.front();
        double base=std::accumulate(x.begin(),x.end(),0.)/a.n;
        a.matvec(x,ad);
        double first=0,scale=0;
        for(int i=0;i<a.n;i++){
            r[i]=source[i]-ad[i];
            first+=mag(r[i]);
            scale+=mag(ad[i]-a.anchor[i]*base)+mag(source[i]-a.anchor[i]*base);
        }
        const double goal=max(1e-10*scale,.009*first);
        double err=first,old=0;
        for(int it=0;it<120 && err>goal;it++){
            a.b=r; cycle(0);
            double rz=std::inner_product(r.begin(),r.end(),a.x.begin(),0.);
            if(!(rz>0))throw std::runtime_error("pressure preconditioner breakdown");
            double ratio=it?rz/old:0.;
            for(int i=0;i<a.n;i++)d[i]=a.x[i]+ratio*d[i];
            a.matvec(d,ad);
            double alpha=rz/std::inner_product(d.begin(),d.end(),ad.begin(),0.);
            err=0;
            for(int i=0;i<a.n;i++){x[i]+=alpha*d[i];r[i]-=alpha*ad[i];err+=mag(r[i]);}
            old=rz; iterations++;
        }
        a.matvec(x,ad);
        double check=0;
        for(int i=0;i<a.n;i++)check+=mag(source[i]-ad[i]);
        if(!std::isfinite(check)||check>max(1e-9*scale,.01*first)+1e-22)
            throw std::runtime_error("pressure true residual failure");
        return first/max(scale,1e-28);
    }
};
} // namespace tfvm
