/* Daisyworld for WP0288: one model file for the page, its background runs and the batch tests. No dependencies.
   Revision 6, 25 December 2026. mutationSize() reads the mutation size of the living daisies, which the page can now let evolve. The rules and
   the histories are those of revision 5. The manual lists the revisions.

   One update (a "tick" on the page) is 0.1 lifetime. Parameters are in lifetimes unless stated.

   model 'paper'   Main model of WP0288 (Algorithm 1). Exactly N/10 distinct sites are replaced at each update by offspring of parents
                   drawn in proportion to their weight w before the replacement. If the total weight is below 1e-9 the history stops
                   there (pause 'stop'), which is not extinction, or the adults wait (pause 'wait'). A separate array, probeHealth, records
                   the health each daisy would have. It starts at 1 and acts on nothing.
   model 'health'  The demographic extension (Supplement S8) and its variants.
                     health              E dh/dt = w(1-h) - (1-w), solved for constant w within the update. E is the endurance
                     risk of death       min(1, 0.1/h^deathLink) with h at the start of the update, and certain at h = 0
                     seeds               Poisson with mean  seeds * sum(h w). Parents are chosen before deaths. One seed fills at most one bare site
                     lifespan 'fixed'    death at a chronological age instead of the random risk
                     recruitment 'unlimited'   every bare site is filled while any daisy can reproduce

   communication   true: the temperature and albedo of the planet act on every daisy. false: those of a gray planet act on births, health and
                   death alike, and the real temperature acts on nobody (the climate that ignores the daisies in Table S21).
                   'births': gray acts on births only. T in the records is always the real temperature; felt is the one that acts on health.
                   An object { parents, seeds, health } sets the three separately, true where the real temperature is NOT felt: the choice
                   of parents, the number of seeds, and health with death. With parents alone, health decides when a gray planet would suit none. false is all three, 'births' the first two. The main model has
                   only the first.
   lethal          null, or a time in lifetimes. The whole population dies (the main model stops) once the real temperature has suited no
                   living daisy (w = 0 for all) for longer than this, whatever the daisies feel. 0 acts at the first such update.
   mutation        standard deviation of the change of shade at a birth. It is the size in the founders if evolve is above 0
   evolve          0, or the standard deviation of the change of the logarithm of the mutation size at a birth. An offspring's shade changes by
                   its parent's mutation size, and it inherits that size with a random change, kept between 0.001 and 0.2. A planet is made with
                   or without this. With mutation 0 nothing evolves.
   competition     false: a seed takes the shade of the last daisy on its site. In the main model births then go on at every temperature.
   Scores sample the start of each update over a fixed window. An extinct planet keeps adding zeros. A stopped one has no score.
*/
function daisyworldFactory() {
  'use strict';
  const VERSION = '2026-12-25-r6';
  const SB = 5.67e-8, S = 917, L0 = 1.26, TOPT = 295.5, K = 0.003265, Q = 20, PER = 10, RISK = 1 / PER;
  const GRAY = 1 - SB * TOPT ** 4 / (S * L0);
  const temperature = (A, L) => (S * L * (1 - A) / SB) ** 0.25;
  // where the real temperature is not felt
  const disrupted = c => c === true ? { parents: false, seeds: false, health: false } : c === false ? { parents: true, seeds: true, health: true } : c === 'births' ? { parents: true, seeds: true, health: false } : c;
  const weight = t => { const d = t - TOPT, w = 1 - K * d * d; return w > 0 ? w : 0; };

  const PLANET = { model: 'health', N: 8000, seeds: 6, seedsPer: 'tick', seedsFollow: 'both', recruitment: 'finite', endurance: 3, deathLink: 1, lifespan: 'random', fixedLifetime: 1, founderAge: 'new', newborn: 1, mutation: 0.008, evolve: 0,
    founders: 'gray', ground: GRAY, communication: true, lethal: null, competition: true, health: true, passive: true, pause: 'stop' };
  const LIGHT = { mean: 1, amplitude: 0.5, period: 3, wave: 'sine', start: 0, rise: 84, noise: 0.03, memory: -1 / Math.log(14 / 15) / PER, noiseMode: 'paper', trend: 0 };

  // Exact constant-w solution over dt lifetimes; reserve exhaustion is distinct from stochastic death.
  function healthNext(h, w, endurance, dt = 1 / PER) {
    const a = dt / endurance, z = w * a;        // f = (1 - exp(-z)) / w, by its series for small z (relative error below 2e-9)
    const f = z < 0.25 ? a * (1 - z * (0.5 - z * (1 / 6 - z * (1 / 24 - z * (1 / 120 - z * (1 / 720 - z / 5040)))))) : -Math.expm1(-z) / w;
    const next = h + (2 * w - 1 - w * h) * f;
    return next <= 16 * Number.EPSILON ? 0 : Math.min(1, next);
  }
  function deathProbability(h, link, enabled = true) {
    if (h <= 0) return 1;
    return !enabled || link === 0 ? RISK : Math.min(1, RISK / Math.pow(h, link));
  }
  const finite = (v, name, lo, hi = Infinity) => {
    if (!Number.isFinite(v) || v < lo || v > hi) throw new RangeError(name + ' outside valid range');
  };
  function validatePlanet(settings) {
    const p = Object.assign({}, PLANET, settings);
    finite(p.N, 'N', 1, 10000000);
    if (!Number.isInteger(p.N)) throw new RangeError('N must be an integer');
    if (!['paper', 'health'].includes(p.model)) throw new RangeError('Unknown model');
    if (p.model === 'paper' && p.N % PER) throw new RangeError('Paper N must be divisible by 10');
    for (const k of ['seeds', 'mutation', 'evolve', 'deathLink']) finite(p[k], k, 0);
    for (const k of ['endurance', 'fixedLifetime']) finite(p[k], k, Number.MIN_VALUE);
    if (p.newborn !== 'parent') finite(p.newborn, 'newborn', Number.MIN_VALUE, 1); finite(p.ground, 'ground', 0, 1);
    for (const [k, values] of Object.entries({seedsPer:['tick','lifetime'], seedsFollow:['both','health'], recruitment:['finite','unlimited'], lifespan:['random','fixed'], founderAge:['new','staggered'], founders:['gray','two','narrow','uniform'], pause:['stop','wait']}))
      if (!values.includes(p[k])) throw new RangeError('Unknown ' + k);
    const c = p.communication; if (![true,false,'births'].includes(c) && !(c && typeof c === 'object' && ['parents','seeds','health'].every(k => typeof c[k] === 'boolean'))) throw new RangeError('Unknown communication mode');
    if (p.lethal !== null) finite(p.lethal, 'lethal', 0);
    return p;
  }
  function validateLight(settings) {
    const p = Object.assign({}, LIGHT, settings);
    finite(p.mean, 'mean', 0); finite(p.amplitude, 'amplitude', 0, 1);
    finite(p.period, 'period', Number.MIN_VALUE); finite(p.rise, 'rise', 0);
    finite(p.noise, 'noise', 0); finite(p.memory, 'memory', 0);
    if (!Number.isFinite(p.start) || !Number.isFinite(p.trend)) throw new RangeError('Nonfinite light setting');
    if (!['sine','square','triangle','random','steady'].includes(p.wave)) throw new RangeError('Unknown waveform');
    if (!['paper','stationary'].includes(p.noiseMode)) throw new RangeError('Unknown noise mode');
    return p;
  }

  function random(seed, stream) {               // sfc32, seeded by splitmix32
    let z = (Math.imul(seed + 1, 0x9E3779B1) ^ Math.imul(stream + 1, 0x85EBCA6B)) >>> 0;
    const sm = () => { z = (z + 0x9E3779B9) >>> 0; let t = z ^ (z >>> 16); t = Math.imul(t, 0x21F0AAAD); t ^= t >>> 15; t = Math.imul(t, 0x735A2D97); return (t ^ (t >>> 15)) >>> 0; };
    let a = sm(), b = sm(), c = sm(), d = 1, spare = NaN;
    const u = () => { const t = (a + b | 0) + d | 0; d = d + 1 | 0; a = b ^ b >>> 9; b = c + (c << 3) | 0; c = c << 21 | c >>> 11; c = c + t | 0; return (t >>> 0) / 4294967296; };
    for (let i = 0; i < 20; i++) u();
    const normal = () => { if (spare === spare) { const s = spare; spare = NaN; return s; } const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); spare = r * Math.sin(p); return r * Math.cos(p); };
    const lf = k => { if(k<256){let v=0; for(let j=2;j<=k;j++)v+=Math.log(j);return v;}const z=1/k,z2=z*z;return (k+.5)*Math.log(k)-k+.9189385332046727+z*(1/12+z2*(-1/360+z2*(1/1260-z2/1680))); };
    const poisson = m => {
      if(!Number.isFinite(m)||m<0||m>1e12)throw new RangeError('Invalid Poisson mean');
      if(m===0)return 0;
      if(m<30){const e=Math.exp(-m);let k=0,v=1;do{k++;v*=u();}while(v>e);return k-1;}
      // PTRS transformed rejection: exact Poisson law, no normal approximation.
      const b0=.931+2.53*Math.sqrt(m),a0=-.059+.02483*b0,ia=1.1239+1.1328/(b0-3.4),vr=.9277-3.6224/(b0-2),lm=Math.log(m);
      for(;;){const U=u()-.5,V=u(),us=.5-Math.abs(U);if(us<=0)continue;const k=Math.floor((2*a0/us+b0)*U+m+.43);if(k<0)continue;if(us>=.07&&V<=vr)return k;if(us<.013&&V>us)continue;if(Math.log(V*ia/(a0/(us*us)+b0))<=-m+k*lm-lf(k))return k;}
    };
    return { u, normal, poisson, snapshot:()=>({a,b,c,d,spare:Number.isFinite(spare)?spare:null}), restore:v=>{a=v.a|0;b=v.b|0;c=v.c|0;d=v.d|0;spare=v.spare===null?NaN:v.spare;} };
  }

  /* Mean relative to L0; amplitude is a fraction of the current mean, including trend.
     paper noise uses sigma*sqrt(2*(1-rho)); stationary mode uses sigma*sqrt(1-rho^2).
     The first noise sample is zero. Nonpositive irradiance is floored at 1e-6. */
  function createLight(settings, seed) {
    const p = validateLight(settings), noise = random(seed, 11), coin = random(seed, 12);
    let t = 0, phase = 0, e = 0, half = -1, level = 1;
    return { p, get time() { return t / PER; },
      next() {
        const life = t / PER, up = p.rise > 0 ? Math.min(1, Math.max(0, (life - p.start) / p.rise)) : +(life >= p.start), f = phase - Math.floor(phase); let s = 0;
        if (p.wave === 'sine') s = Math.sin(2 * Math.PI * f); else if (p.wave === 'square') s = f < 0.5 ? 1 : -1;
        else if (p.wave === 'triangle') s = f < 0.25 ? 4 * f : f < 0.75 ? 2 - 4 * f : 4 * f - 4;
        else if (p.wave === 'random') { const k = Math.floor(2 * phase); if (k !== half) { half = k; level = coin.u() < 0.5 ? 1 : -1; } s = level; }
        const L = L0 * (p.mean + p.trend / 1e4 * life) * (1 + p.amplitude * up * s) * (1 + e);
        const rho = p.memory > 0 ? Math.exp(-1 / (p.memory * PER)) : 0;
        e = rho * e + p.noise * Math.sqrt(p.noiseMode === 'paper' ? 2 * (1 - rho) : 1 - rho * rho) * noise.normal(); phase += 1 / (p.period * PER); t++;
        return Math.max(1e-6, L);
      } };
  }

  /* Two groups by the rule of WP0288: 30 bins, smoothing (1/4, 1/2, 1/4), trough between the two highest peaks more than 35% below the lower. */
  function trough(x, h) {
    const c = new Float64Array(30), s = new Float64Array(30); let top = 0;
    for (let i = 0; i < x.length; i++) if (!h || h[i] > 0) c[Math.min(29, x[i] * 30 | 0)]++;
    for (let i = 0; i < 30; i++) { s[i] = 0.25 * c[Math.max(0, i - 1)] + 0.5 * c[i] + 0.25 * c[Math.min(29, i + 1)]; top = Math.max(top, s[i]); }
    const pk = []; for (let i = 0; i < 30; i++) if ((i === 0 || s[i] > s[i - 1]) && (i === 29 || s[i] >= s[i + 1]) && s[i] > 0.05 * top) pk.push(i);
    if (pk.length < 2) return 0;
    const [i, j] = pk.sort((a, b) => s[a] - s[b]).slice(-2).sort((a, b) => a - b); let m = Infinity;
    for (let k = i; k <= j; k++) m = Math.min(m, s[k]);
    return 1 - m / Math.min(s[i], s[j]);
  }

  function createPlanet(settings, seed = 1, from) {
    const p = validatePlanet(settings), N = p.N, r = random(seed, 21), u = r.u;
    const x = new Float64Array(N), h = new Float64Array(N), age = new Float64Array(N), probeHealth = new Float64Array(N).fill(1);
    const cum = new Float64Array(N), site = new Int32Array(N), child = new Float64Array(N), start = new Float64Array(N), kid = new Float64Array(N);
    const born = new Int32Array(N), kids = new Int32Array(N), shed = new Float64Array(N), lost = new Int32Array(N);
    const evolving = p.evolve > 0, size = evolving ? new Float64Array(N).fill(p.mutation) : null, childSize = evolving ? new Float64Array(N) : null;   // evolve: sd of the log change of the inherited mutation size
    let updates = 0, stopped = false, stopAt = null, stopReason = null, extinctAt = null, hostile = 0;
    let genealogyAvailable = !!p.competition, pendingLives = null, pendingDeaths = 0;
    const emptyLives = () => ({n:0,life:0,kids:0,shed:0,none:0,dark:0,darkLife:0,darkKids:0});
    const mergeLives = (a,b) => { if (!a) return b; if (!b) return a; for (const k in a) a[k] += b[k]; return a; };
    for (let i=0;i<N;i++) site[i]=i;
    if (from) {
      if (from.x.length !== N) throw new RangeError('Snapshot and planet sizes differ');
      for (const [a,b] of [[x,from.x],[h,from.h],[age,from.age],[born,from.born],[kids,from.kids],[shed,from.shed]]) a.set(b);
      if (from.site) site.set(from.site);
      if (from.probeHealth) probeHealth.set(from.probeHealth);
      if (evolving && from.size) size.set(from.size);
      updates=from.updates||0; stopped=!!from.stopped; stopAt=from.stopAt??null; stopReason=from.stopReason??null;
      extinctAt=from.extinctAt??null; hostile=from.hostile||0; genealogyAvailable=from.genealogyAvailable!==false&&!!p.competition;
      pendingLives=from.pendingLives?Object.assign({},from.pendingLives):null; pendingDeaths=from.pendingDeaths||0;
      if (from.rng) r.restore(from.rng);
    } else {
      h.fill(1);
      for (let i=0;i<N;i++) {
        age[i]=p.founderAge==='staggered'?Math.floor(PER*p.fixedLifetime*u()):0; born[i]=-age[i];
        x[i]=p.founders==='two'?(i%2?.25:.75):p.founders==='narrow'?Math.min(1,Math.max(0,GRAY+.02*r.normal())):p.founders==='uniform'?u():GRAY;
      }
    }
    const each = f => { for (let i=0;i<N;i++) if (h[i]>0) f(i); };
    const alive = () => { for (let i=0;i<N;i++) if(h[i]>0) return true; return false; };
    const pick = sum => { const y=u()*sum;let lo=0,hi=N-1;while(lo<hi){const m=(lo+hi)>>1;if(cum[m]>y)hi=m;else lo=m+1;}return lo; };
    const inherit = (a,q,k) => { let m=p.mutation; if(evolving&&m>0){m=size[q];childSize[k]=Math.min(.2,Math.max(.001,m*Math.exp(p.evolve*r.normal())));} return Math.min(1,Math.max(0,a+(m>0?m*r.normal():0))); };
    function ended(count) {
      const o=emptyLives();o.n=count;
      for(let a=0;a<count;a++){const i=lost[a],l=age[i],k=kids[i];o.life+=l;o.kids+=k;o.shed+=shed[i];if(!k)o.none++;if(x[i]<.5){o.dark++;o.darkLife+=l;o.darkKids+=k;}}
      if(!genealogyAvailable){o.kids=NaN;o.none=NaN;o.darkKids=NaN;}
      if(p.model==='paper')o.shed=NaN;
      return o;
    }
    function finish(out) {
      let count=0,stock=0; each(i=>{count++;stock+=h[i];});
      out.postCover=count/N;out.postHealthyStock=stock/N;
      if(!count&&extinctAt===null)extinctAt=(updates+1)/PER;
      updates++; out.status=count?'alive':'extinct';out.extinct=!count;return out;
    }
    function markStopped(out, reason) {
      stopped=true;stopAt=updates/PER;stopReason=reason;
      out.valid=false;out.censored=true;out.status='stopped';out.stopReason=reason;out.waiting=true;return out;
    }
    // Records sample the beginning of each dt interval. Births and deaths describe its transition.
    /* given: optional climate from outside the planet, for tests. planet = albedo that sets the real temperature (two regions), felt = temperature that
       acts on the daisies, ref = albedo in the local term q(ref - a). Each replaces the planet's own value. */
    function step(L, given) {
      finite(L,'irradiance',0);
      if(p.N!==N)throw new RangeError('Changing N requires a new planet');
      if(!p.competition)genealogyAvailable=false;
      const paper=p.model==='paper',full=!p.health||paper,passive=paper&&p.passive;let n=0,sa=0,B=0,probe=0;
      for(let i=0;i<N;i++)if(h[i]>0){if(full)h[i]=1;n++;sa+=x[i];B+=h[i];if(passive)probe+=probeHealth[i];}
      const own=(sa+(N-n)*p.ground)/N, A=given&&given.planet!==undefined?given.planet:own, T=temperature(A,L), gap=disrupted(p.communication), cut=gap.health;
      const ref=given&&given.ref!==undefined?given.ref:cut?GRAY:own, felt=given&&given.felt!==undefined?given.felt:cut?temperature(GRAY,L):T;
      const out={L,T,felt,A,time:updates/PER,cover:n/N,health:n?B/n:NaN,score:B/N,healthProxy:passive?probe/N:NaN,
        births:0,deaths:0,externalDeaths:pendingDeaths/N,starved:0,fertile:0,weight:0,waiting:false,seeds:0,expectedSeeds:0,
        lives:pendingLives,valid:true,censored:false,status:n?'alive':'extinct',extinct:!n,stopReason:null,
        postCover:n/N,postHealthyStock:B/N,genealogyAvailable};
      pendingLives=null;pendingDeaths=0;
      if(stopped){out.valid=false;out.censored=true;out.status='stopped';out.stopReason=stopReason;out.waiting=true;return out;}
      if(!n){if(extinctAt===null)extinctAt=updates/PER;updates++;return out;}
      const base=felt-TOPT+Q*ref,mute=temperature(GRAY,L)-TOPT+Q*GRAY,real=T-TOPT+Q*own;
      if(p.lethal!==null){                       // does the real temperature suit any living daisy?
        let any=false;for(let i=0;i<N&&!any;i++)if(h[i]>0){const d=real-Q*x[i];any=K*d*d<1;}
        hostile=any?0:hostile+1;
        if(hostile>Math.round(p.lethal*PER)){
          if(paper)return markStopped(out,'The planet has been too hot or too cold for every daisy');
          let k=0;for(let i=0;i<N;i++)if(h[i]>0){lost[k++]=i;age[i]++;h[i]=0;}
          out.deaths=n/N;out.killed=true;out.waiting=true;out.lives=mergeLives(out.lives,ended(k));return finish(out);
        }
      }
      let sum=0,m=0,fertile=0,sw=0;
      if(p.model==='paper') {
        out.seeds=NaN;out.expectedSeeds=NaN;
        if(n!==N)return markStopped(out,'Paper model requires full cover');
        const advanceProbe=()=>{const E=p.endurance;for(let i=0;i<N;i++){age[i]++;if(passive){const d=base-Q*x[i],c=1-K*d*d;probeHealth[i]=healthNext(probeHealth[i],c>0?c:0,E);}}};
        const b=gap.parents===cut?base:cut?real:mute;
        for(let i=0;i<N;i++){const d=b-Q*x[i],c=1-K*d*d;if(c>0){sum+=c;fertile++;}cum[i]=sum;}
        out.weight=sum/N;out.fertile=fertile/N;
        if(sum<1e-9&&p.competition){out.waiting=true;if(p.pause==='stop')return markStopped(out,'Total reproductive weight below 1e-9');advanceProbe();return finish(out);}
        advanceProbe();m=N/PER;
        for(let a=0;a<m;a++){const t=a+Math.floor(u()*(N-a)),v=site[a];site[a]=site[t];site[t]=v;}
        for(let a=0;a<m;a++){const q=p.competition?pick(sum):site[a];if(genealogyAvailable)kids[q]++;child[a]=inherit(x[q],q,a);lost[a]=site[a];}
        out.lives=mergeLives(out.lives,ended(m));
        for(let a=0;a<m;a++){const i=site[a];x[i]=child[a];if(evolving&&p.mutation>0)size[i]=childSize[a];h[i]=1;probeHealth[i]=1;age[i]=0;born[i]=updates+1;kids[i]=0;shed[i]=0;}
        out.births=out.deaths=m/N;return finish(out);
      }
      const fertility=p.seedsPer==='lifetime'?p.seeds/PER:p.seeds,fixed=p.lifespan==='fixed',muted=gap.parents,mutedSeeds=gap.seeds,split=gap.parents!==gap.seeds,alone=p.seedsFollow==='health',finiteSeeds=p.recruitment==='finite',hurt=p.health,E=p.endurance,link=p.deathLink,oldest=PER*p.fixedLifetime;
      let dead=0,starved=0,supply=0;
      for(let i=0;i<N;i++) {
        const y=start[i]=h[i];
        if(y>0){
          const d=base-Q*x[i];let c=1-K*d*d;if(c<0)c=0;sw+=c;
          let v=c,g=c;if(muted!==cut||mutedSeeds!==cut){const z=(cut?real:mute)-Q*x[i];let o=1-K*z*z;if(o<0)o=0;if(muted!==cut)v=o;if(mutedSeeds!==cut)g=o;}if(alone)v=g=1;supply+=g*y;
          const reproductive=v*y;sum+=reproductive;if(reproductive>0)fertile++;
          if(!finiteSeeds)shed[i]=NaN;else if(!split)shed[i]+=fertility*reproductive;
          const next=hurt?healthNext(y,c,E):1;age[i]++;
          // Stochastic hazard uses health at interval start. Fixed age is chronological and ignores deathLink.
          const gone=fixed?age[i]>=oldest:u()<(!hurt||link===0?RISK:link===1?RISK/y:RISK/Math.pow(y,link));   // the same as deathProbability(), which the tests use
          if(gone||next===0){lost[dead++]=i;site[m++]=i;h[i]=0;if(next===0)starved++;}else h[i]=next;
        }else site[m++]=i;
        cum[i]=sum;
      }
      // The real climate sets the number of seeds. If a gray planet would suit none of the living, parents are drawn by health alone.
      if(split&&!mutedSeeds&&sum===0&&supply>0)for(let i=0;i<N;i++){sum+=start[i];cum[i]=sum;}
      if(split&&finiteSeeds&&sum>0)for(let i=0,was=0;i<N;i++){shed[i]+=fertility*supply*(cum[i]-was)/sum;was=cum[i];}
      out.weight=sw/n;out.fertile=fertile/N;out.deaths=dead/N;out.starved=starved/N;
      if(sum>0){
        const unlimited=p.recruitment==='unlimited',all=unlimited?m:r.poisson(fertility*supply),count=Math.min(m,all);
        out.seeds=unlimited?NaN:all/N;out.expectedSeeds=unlimited?NaN:fertility*supply/N;
        for(let a=0;a<count;a++){const t=a+Math.floor(u()*(m-a)),v=site[a];site[a]=site[t];site[t]=v;const q=pick(sum);if(genealogyAvailable)kids[q]++;{const source=p.competition?q:site[a];child[a]=inherit(x[source],source,a);}kid[a]=p.newborn==='parent'?start[q]:p.newborn;}
        out.lives=mergeLives(out.lives,ended(dead));
        for(let a=0;a<count;a++){const i=site[a];x[i]=child[a];if(evolving&&p.mutation>0)size[i]=childSize[a];h[i]=p.health?kid[a]:1;age[i]=0;born[i]=updates+1;kids[i]=0;shed[i]=0;}
        out.births=count/N;
      }else{out.waiting=true;out.lives=mergeLives(out.lives,ended(dead));}
      return finish(out);
    }
    function snapshot() {
      return {x:x.slice(),h:h.slice(),probeHealth:probeHealth.slice(),age:age.slice(),born:born.slice(),kids:kids.slice(),shed:shed.slice(),site:site.slice(),size:size?size.slice():null,updates,stopped,stopAt,stopReason,extinctAt,genealogyAvailable,hostile,pendingLives:pendingLives?Object.assign({},pendingLives):null,pendingDeaths,rng:r.snapshot()};
    }
    function killFraction(fraction,eventSeed=1) {
      finite(fraction,'fraction',0,1);
      if(p.model==='paper')throw new Error('Population removal requires the demographic model');
      const candidates=[];each(i=>candidates.push(i));const count=Math.round(fraction*candidates.length),rand=random(eventSeed,97);let removedHealth=0;
      for(let a=0;a<count;a++){const t=a+Math.floor(rand.u()*(candidates.length-a)),v=candidates[a];candidates[a]=candidates[t];candidates[t]=v;const i=candidates[a];lost[a]=i;removedHealth+=h[i];h[i]=0;}
      pendingLives=mergeLives(pendingLives,ended(count));pendingDeaths+=count;
      if(!alive()&&extinctAt===null)extinctAt=updates/PER;
      return {type:'remove',update:updates,time:updates/PER,seed:eventSeed,fraction,removed:count,removedHealth};
    }
    return {p,x,h,size,probeHealth,age,born,kids,shed,expectedSeeds:shed,step,snapshot,killFraction,
      get updates(){return updates;},get stopped(){return stopped;},get stopAt(){return stopAt;},get stopReason(){return stopReason;},get extinctAt(){return extinctAt;},get genealogyAvailable(){return genealogyAvailable;},get status(){return stopped?'stopped':alive()?'alive':'extinct';},
      alive,going:()=>!stopped&&alive(),albedo:()=>{let a=0;for(let i=0;i<N;i++)a+=h[i]>0?x[i]:p.ground;return a/N;},trough:()=>trough(x,h),
      population:bins=>{let n=0,dark=0,old=0,k=0;const health=new Float64Array(bins||20);each(i=>{n++;if(x[i]<.5)dark++;old+=age[i];k+=kids[i];health[Math.min(health.length-1,Math.floor(h[i]*health.length))]+=1/N;});return {living:n,bare:N-n,dark,light:n-dark,age:n?old/n/PER:NaN,children:genealogyAvailable?k:NaN,health};},
      histogram:bins=>{if(!Number.isInteger(bins)||bins<1)throw new RangeError('Invalid bins');const c=new Float64Array(bins);each(i=>c[Math.min(bins-1,Math.floor(x[i]*bins))]+=1/N);return c;},
      polarization:()=>{let n=0,l=0,sl=0,sd=0;each(i=>{n++;if(x[i]>=.5){l++;sl+=x[i];}else sd+=x[i];});if(!l||l===n)return 0;const q=l/n;return 2*Math.sqrt(q*(1-q))*(sl/l-sd/(n-l));},
      // geometric mean of the mutation size over the living daisies: that of the setting if it does not evolve, NaN if none lives or no shade changes
      mutationSize:()=>{if(!(p.mutation>0)||!alive())return NaN;if(!evolving)return p.mutation;let n=0,s=0;each(i=>{n++;s+=Math.log(size[i]);});return Math.exp(s/n);},
      matchMean:target=>{finite(target,'target',0,1);let n=0,a=0;each(i=>{n++;a+=x[i];});if(!n)return false;a/=n;each(i=>{x[i]=target<=a?(a?x[i]*target/a:target):(a<1?1-(1-x[i])*(1-target)/(1-a):target);});return true;},
      copy:(changes,newSeed)=>{const state=snapshot();if(newSeed!==undefined)delete state.rng;return createPlanet(Object.assign({},p,changes),newSeed===undefined?seed:newSeed,state);}
    };
  }

  // Fixed dt, left-endpoint history average. A stopped paper run is censored, never an extinction tail.
  // When the last daisy dies the planet has collapsed and its persistence score is 0, the limit of a run without end. meanHealth keeps the average over the period.
  function createScore() {
    let n=0,attemptedN=0,censored=false,P=0,HP=0,E=0,F=0,G=0,C=0,H=0,low=1,wait=0,births=0,seeds=0,expected=0,genealogy=true,status=null;
    const v={n:0,life:0,kids:0,shed:0,none:0,dark:0,darkLife:0,darkKids:0};
    const ratio=(a,b)=>b>0?a/b:NaN;
    return {
      add(o){
        attemptedN++;status=o.status;genealogy=genealogy&&o.genealogyAvailable!==false;
        if(o.valid===false||o.censored){censored=true;return;}
        n++;P+=o.score;HP+=o.healthProxy??NaN;E+=(o.T-TOPT)**2;F+=(o.felt-TOPT)**2;G+=(temperature(GRAY,o.L)-TOPT)**2;
        C+=o.cover;H+=o.score;low=Math.min(low,o.cover,o.postCover??o.cover);wait+=+o.waiting;births+=o.births;seeds+=o.seeds;expected+=o.expectedSeeds??0;
        if(o.lives)for(const k in v)v[k]+=o.lives[k];
      },
      get(){
        const valid=!censored&&n>0,keep=x=>valid?x:NaN,partialPersistence=ratio(P,n),partialRms=Math.sqrt(ratio(E,n));
        return {n,validN:n,attemptedN,valid,censored,status,genealogyAvailable:genealogy,
          persistence:keep(status==='extinct'?0:partialPersistence),meanHealth:keep(partialPersistence),healthProxy:keep(ratio(HP,n)),rms:keep(partialRms),rmsFelt:keep(Math.sqrt(ratio(F,n))),rmsGray:keep(Math.sqrt(ratio(G,n))),
          partialPersistence,partialRms,cover:keep(ratio(C,n)),health:keep(ratio(H,C)),lowestCover:keep(n?low:NaN),waiting:keep(ratio(wait,n)),
          deaths:v.n,life:keep(ratio(v.life,v.n)/PER),children:genealogy?keep(ratio(v.kids,v.n)):NaN,
          expectedSeedsPerLife:keep(ratio(v.shed,v.n)),seedsPerLife:keep(ratio(v.shed,v.n)),childless:genealogy?keep(ratio(v.none,v.n)):NaN,
          seedsPerUpdate:keep(ratio(seeds,C)),expectedSeedsPerUpdate:keep(ratio(expected,C)),birthRate:keep(ratio(births,n)*PER),
          darkLife:keep(ratio(v.darkLife,v.dark)/PER),lightLife:keep(ratio(v.life-v.darkLife,v.n-v.dark)/PER),
          darkChildren:genealogy?keep(ratio(v.darkKids,v.dark)):NaN,lightChildren:genealogy?keep(ratio(v.kids-v.darkKids,v.n-v.dark)):NaN};
      }
    };
  }
  function simulate(planet, light, seed=1, lifetimes=100, from=0) {
    finite(lifetimes,'lifetimes',Number.MIN_VALUE);finite(from,'from',0,lifetimes);
    const count=Math.round(lifetimes*PER),start=Math.round(from*PER);
    if(count<1||start>=count||Math.abs(lifetimes*PER-count)>1e-8||Math.abs(from*PER-start)>1e-8)throw new RangeError('Horizon and scoring start must lie on updates, with a nonempty window');
    const g=createPlanet(planet,seed),star=createLight(light,seed),score=createScore(),full=createScore();let first=null;
    for(let j=0;j<count;j++){
      const o=g.step(star.next());full.add(o);if(j>=start)score.add(o);
      if(o.waiting&&first===null)first=j/PER;
    }
    return Object.assign(score.get(),{full:full.get(),alive:g.alive(),going:g.going(),extinct:!g.alive(),stopped:g.stopped,completed:!g.stopped,
      status:g.status,died:g.extinctAt,stopAt:g.stopAt,stopReason:g.stopReason,firstPause:first,
      seed,horizon:lifetimes,from,trough:g.trough(),polarization:g.polarization(),planet:g,star,version:VERSION});
  }

  return { VERSION, healthNext, deathProbability, validatePlanet, validateLight, SB, S, L0, TOPT, K, Q, PER, GRAY, PLANET, LIGHT, temperature, weight, random, createLight, createPlanet, createScore, simulate, trough, disrupted };
}
if (typeof module !== 'undefined') module.exports = daisyworldFactory(); else globalThis.Daisyworld = daisyworldFactory();
