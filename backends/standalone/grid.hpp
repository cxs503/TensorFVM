// SPDX-License-Identifier: GPL-3.0-or-later
// TFVM1: fixed, three-dimensional, oriented polyhedral finite-volume grid.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <omp.h>

namespace tfvm {
using std::vector;
using std::max;
using std::min;
using Field = vector<double>;
struct V {
    double x=0, y=0, z=0;
    V& operator+=(V b) { x+=b.x; y+=b.y; z+=b.z; return *this; }
    V& operator-=(V b) { x-=b.x; y-=b.y; z-=b.z; return *this; }
};
inline V operator+(V a,V b){return a+=b;}
inline V operator-(V a,V b){return a-=b;}
inline V operator*(V a,double w){return {a.x*w,a.y*w,a.z*w};}
inline V operator/(V a,double w){return a*(1/w);}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline double mag(V a){return std::sqrt(dot(a,a));}
inline double mag(double x){return std::abs(x);}
inline double l1(V a){return mag(a.x)+mag(a.y)+mag(a.z);}
inline double l1(double x){return mag(x);}
inline V product(V a,V b){return {a.x*b.x,a.y*b.y,a.z*b.z};}
inline V lower(V a,V b){return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)};}
inline V upper(V a,V b){return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)};}
using Vectors=vector<V>;
struct G {
    V x,y,z; // rows: derivatives of each velocity component
    V apply(V v) const {return {dot(x,v),dot(y,v),dot(z,v)};}
    V transposed(V v) const {return x*v.x+y*v.y+z*v.z;}
    double trace() const {return x.x+y.y+z.z;}
    V stressCorrection(V s) const {return transposed(s)-s*(2./3*trace());}
    void add(V u,V s){x+=s*u.x;y+=s*u.y;z+=s*u.z;}
    double strain2() const {
        auto sq=[](double t){return t*t;};
        return 2*(sq(x.x)+sq(y.y)+sq(z.z))+sq(x.y+y.x)+sq(x.z+z.x)+sq(y.z+z.y);
    }
};
enum Patch {Inlet=-1, Outlet=-2, Far=-3, Wall=-4};
struct Face {int a,b;};
struct Link {int j,f;}; // cell neighbor and corresponding face, interior only
template<class T> void read(std::istream& in,vector<T>& values,int n){
    values.resize(n);
    if(!in.read(reinterpret_cast<char*>(values.data()),sizeof(T)*n))
        throw std::runtime_error("truncated grid or checkpoint");
}
struct Grid {
    int n,nf;
    Vectors c,fc,s,tangent;
    Field vol,dist,weight,area,coeff;
    vector<Face> face;
    vector<int> row, boundary, wall;
    vector<Link> links;
    explicit Grid(const char* path){
        static_assert(sizeof(V)==24 && sizeof(Face)==8);
        std::ifstream in(path,std::ios::binary);
        char magic[8];
        if(!in.read(magic,8)||std::string(magic,8)!=std::string("TFVM1\0\0\0",8)
            ||!in.read((char*)&n,4)||!in.read((char*)&nf,4)||n<=0||nf<=0
            ||n>10000000||nf>60000000) throw std::runtime_error("bad TFVM1 header");
        read(in,c,n); read(in,vol,n); read(in,dist,n);
        read(in,fc,nf); read(in,s,nf); read(in,face,nf);
        if(in.peek()!=EOF) throw std::runtime_error("trailing grid data");
        row.resize(n+1); weight.resize(nf); area.resize(nf); coeff.resize(nf); tangent.resize(nf);
        Vectors closure(n);
        Field total(n);
        std::array<bool,4> patches{};
        for(int f=0;f<nf;f++){
            const auto [a,b]=face[f];
            if(a<0||a>=n||b<Wall||b>=n||a==b)throw std::runtime_error("invalid connectivity");
            area[f]=mag(s[f]);
            V d=fc[f]-c[a];
            closure[a]+=s[f]; total[a]+=area[f];
            if(b>=0){
                closure[b]-=s[f]; total[b]+=area[f];
                row[a+1]++; row[b+1]++;
                double l=mag(dot(d,s[f])),r=mag(dot(c[b]-fc[f],s[f]));
                weight[f]=l/(l+r);
                if(!std::isfinite(weight[f]))throw std::runtime_error("invalid interpolation");
                d=c[b]-c[a];
            }else{
                patches[-b-1]=true;
                boundary.push_back(f);
                if(b==Wall)wall.push_back(f);
            }
            double h=dot(d,s[f])/area[f];
            if(!(h>0 && std::isfinite(h)))throw std::runtime_error("invalid face metric");
            coeff[f]=area[f]/(b<0?h:max(h,.05*mag(d)));
            if(b>=0)tangent[f]=s[f]-d*coeff[f];
        }
        for(bool present:patches)if(!present)throw std::runtime_error("missing boundary patch");
        for(int i=0;i<n;i++){
            if(!(vol[i]>0 && dist[i]>0 && std::isfinite(vol[i]+dist[i])
                 && mag(closure[i])<1e-10*total[i]))throw std::runtime_error("bad cell metric");
        }
        std::partial_sum(row.begin(),row.end(),row.begin());
        links.resize(row.back());
        auto ptr=row;
        for(int f=0;f<nf;f++){
            auto [a,b]=face[f];
            if(b>=0){links[ptr[a]++]={b,f};links[ptr[b]++]={a,f};}
        }
        vector<char> seen(n);
        vector<int> todo{0};
        seen[0]=1;
        for(size_t k=0;k<todo.size();k++){
            int i=todo[k];
            for(int l=row[i];l<row[i+1];l++){
                int j=links[l].j;
                if(!seen[j]){seen[j]=1;todo.push_back(j);}
            }
        }
        if(todo.size()!=size_t(n))throw std::runtime_error("disconnected mesh");
    }
    template<class T> T interp(const vector<T>& x,int f) const {
        auto [a,b]=face[f];
        return x[a]+(x[b]-x[a])*weight[f];
    }
};
} // namespace tfvm
