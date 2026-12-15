// SPDX-License-Identifier: GPL-3.0-or-later
#include "flow.hpp"
#include <filesystem>
#include <iomanip>
using namespace tfvm;
namespace fs=std::filesystem;

void save(const Flow& s,const fs::path& dir,int it){
    std::ofstream out(dir/"state.tmp",std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(&it),4);
    auto put=[&](const auto& a){
        out.write(reinterpret_cast<const char*>(a.data()),sizeof(a[0])*a.size());
    };
    put(s.u);put(s.p);put(s.k);put(s.omega);put(s.nut);put(s.phi);put(s.nutw);put(s.yp);
    out.close();
    fs::rename(dir/"state.tmp",dir/"state.bin");
}

int restore(Flow& s,const fs::path& path){
    std::ifstream in(path,std::ios::binary);
    int step=0;
    if(!in.read(reinterpret_cast<char*>(&step),4)||step<=0)
        throw std::runtime_error("bad checkpoint step");
    auto get=[&](auto& a){read(in,a,a.size());};
    get(s.u);get(s.p);get(s.k);get(s.omega);get(s.nut);get(s.phi);get(s.nutw);get(s.yp);
    if(in.peek()!=EOF)throw std::runtime_error("trailing checkpoint data");
    for(int i=0;i<s.g.n;i++){
        if(!(s.k[i]>0 && s.omega[i]>0 && s.nut[i]>=0 &&
            std::isfinite(mag(s.u[i])+s.k[i]+s.omega[i]+s.nut[i]+s.p[i])))
            throw std::runtime_error("invalid checkpoint cell");
    }
    for(int f=0;f<s.g.nf;f++){
        if(!(s.nutw[f]>=0 && s.yp[f]>=0 && std::isfinite(s.phi[f]+s.nutw[f]+s.yp[f]))
            ||(s.g.face[f].b==Wall && s.phi[f]!=0))
            throw std::runtime_error("invalid checkpoint face");
    }
    s.gradientU();
    return step;
}

int main(int argc,char** argv) try {
    if(argc!=5 && argc!=6)throw std::runtime_error("usage: steady grid output-directory iterations Re [checkpoint]");
    int end=std::stoi(argv[3]);
    double re=std::stod(argv[4]);
    if(end<1||!std::isfinite(re)||re<=0)throw std::runtime_error("invalid iterations or Re");
    fs::path dir(argv[2]);
    if(!fs::create_directory(dir))throw std::runtime_error("use a new directory");
    Grid grid(argv[1]);
    Flow s(grid,re);
    int first=argc==6?restore(s,argv[5]):0;
    if(end<=first)throw std::runtime_error("end step must follow checkpoint");
    std::ofstream log(dir/"history.csv");
    log.exceptions(std::ios::badbit|std::ios::failbit);
    log<<"step,Cd,Cp_drag,Cv_drag,U,p,k,omega,local,global,maxDiv,maxU,yMin,yMax,pcg,elapsed\n";
    log<<std::setprecision(15);
    auto start=omp_get_wtime();
    for(int it=first+1;it<=end;it++){
        s.step();
        const auto& r=s.record;
        log<<it<<','<<r.pressure+r.viscous<<','<<r.pressure<<','<<r.viscous<<','
           <<r.U<<','<<r.p<<','<<r.k<<','<<r.omega<<','<<r.local<<','<<r.global<<','
           <<r.divMax<<','<<r.speed<<','<<r.ypMin<<','<<r.ypMax<<','<<r.iterations<<','
           <<omp_get_wtime()-start<<std::endl;
        if(it%100==0||it==end)save(s,dir,it);
    }
    std::cout<<"Reached step "<<end<<", numerical convergence requires separate audit\n";
    return 0;
}catch(const std::exception& e){
    std::cerr<<e.what()<<'\n';
    return 1;
}
