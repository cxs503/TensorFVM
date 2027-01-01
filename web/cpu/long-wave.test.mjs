import test from 'node:test';
import assert from 'node:assert/strict';
import {basinGrid} from './long-wave.mjs';
const make=()=>basinGrid({nx:48,ny:24,x0:-24,y0:-12,dx:1,dt:.01,depth:10,sponge:0,drag:0,obstruction:true});
test('uneven immersion preserves still water and a moving source conserves volume',()=>{
  const w=make();w.deposit(0,0,8);w.initialize();w.deposit(0,0,8);
  assert.equal(w.advance().speed,0);
  for(let i=1;i<=150;i++){
    w.deposit(.03*i,0,8);
    const r=w.advance();
    if(i===1)assert.ok(w.pressure(.03,0,8,3).fx<0);
    assert.ok(r.minDepth<10&&Math.abs(r.volumeError)<1e-11);
  }
  assert.ok(Math.abs(w.pressure(4.5,0,8,3).fy)<1e-9);
  assert.throws(()=>w.pressure(100,0,1,1));
});
test('pressure work cancels displacement work on arbitrary field including heave',()=>{
  const x=-2.37,y=1.19,z=.4,area=3,V=area*(2-z),rho=989,g=9.80665;
  const profile=k=>.1*Math.sin(.17*k)+.2*Math.cos(k%48);
  const w=make();
  for(let k=0;k<w.eta.length;k++)w.eta[k]=profile(k);
  const f=w.pressure(x,y,V,area,rho);
  function work(a){
    const m=make();m.initialize();
    m.deposit(x+a*.32,y-a*.45,V-a*.28*area);
    m.advance();
    return m.eta.reduce((s,e,k)=>s+rho*g*e*profile(k),0);
  }
  const rate=(work(1e-5)-work(-1e-5))/2e-5;
  assert.ok(Math.abs(rate+.32*f.fx-.45*f.fy+.28*f.fz)<2e-6);
});
test('standing wave converges under refinement, CFL and wet-column guards',()=>{
  function error(n){
    const w=basinGrid({nx:n,ny:6,x0:0,y0:0,dx:100/n,g:10,depth:10,dt:2/n,sponge:0,drag:0,obstruction:true});
    for(let i=0;i<w.eta.length;i++)w.eta[i]=.05*Math.cos(2*Math.PI*(i%n+.5)/n);
    w.initialize();
    for(let i=0;i<1.25*n;i++)w.advance();
    return Math.max(...w.eta.map(Math.abs))/.05;
  }
  const a=error(40),b=error(160);console.log({a,b});assert.ok(b<a*.4&&b<.005);
  const w=make();w.deposit(0,0,100);assert.throws(()=>w.initialize());
  assert.throws(()=>basinGrid({dt:1}));
});
test('moving-aperture energy ledger with and without damping preserves the same solver path',()=>{
  for(const obstruction of [false,true])for(const drag of [0,.3]){
    const cfg={nx:48,ny:24,x0:-24,y0:-12,dx:1,dt:.01,depth:10,sponge:0,drag,obstruction};
    const a=basinGrid(cfg),b=basinGrid({...cfg,auditDensity:989});
    for(const w of [a,b]){
      w.eta[550]=.1;w.u[555]=-.04;w.deposit(0,0,8);w.initialize();
    }
    for(let k=0;k<200;k++){
      for(const w of [a,b]){w.deposit(.02*k,.03*k,8+.2*Math.sin(k*.1));w.advance();}
    }
    for(const key of ['eta','u','v'])assert.deepEqual(a[key],b[key]);
    const z=b.ledger;
    assert.ok(z.maxResidual_J<1e-7&&z.source_J!==0);
    assert.equal(z.damping_J>0,!!drag);assert.equal(z.aperture_J!==0,obstruction);
    const prior=z.energy_J;
    b.deposit(3.98,5.97,8+.2*Math.sin(19.9));b.initialize();
    assert.ok(Math.abs(z.initial_J-prior)<1e-8);assert.equal(z.source_J,0);
  }
});
test('uniform depth increment has known source and exact quadratic change at zero velocity',()=>{
  const cfg={nx:8,ny:8,x0:0,y0:0,dx:1,dt:.01,depth:10,sponge:0,drag:0,obstruction:true};
  assert.throws(()=>basinGrid({...cfg,auditDensity:-1}));
  const w=basinGrid({...cfg,auditDensity:1000,g:10});
  w.eta.fill(.2);w.initialize();w.deposit(3.5,3.5,2);w.advance();
  assert.ok(Math.abs(w.ledger.source_J-4000)<1e-8);
  assert.ok(Math.abs(w.ledger.integration_J-5000)<1e-8);
  assert.ok(w.ledger.maxResidual_J<1e-7);
  w.u[7]=1;assert.throws(()=>w.initialize());
});
