// Independent checks of the rules and of the file served to the browser.  node tests/independent_checks.js
'use strict';
/* Small independent semantic checks, not a WP0288 rerun or archived-seed validation. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const D = require('../daisyworld.js');
const checks = [];
const close = (actual, expected, tolerance = 1e-12) => {
  assert(Number.isFinite(actual), `Expected a finite value, got ${actual}`);
  assert(Math.abs(actual - expected) <= tolerance,
    `${actual} differs from ${expected} by more than ${tolerance}`);
};
const live = p => Array.from(p.h).filter(h => h > 0).length;
const countBorn = (p, value) => Array.from(p.born).filter(v => v === value).length;
function check(name, run) {
  try { checks.push({ name, passed: true, details: run() }); }
  catch (error) { checks.push({ name, passed: false, error: error.stack }); }
}
const healthy = extra => ({ model: 'health', N: 100, seeds: 0,
  mutation: 0, founders: 'gray', founderAge: 'new', lifespan: 'fixed',
  fixedLifetime: 1, endurance: 3, health: true, ...extra });

check('Paper rule replaces exactly one tenth of the sites', () => {
  const p = D.createPlanet({ model: 'paper', N: 100, mutation: 0,
    founders: 'gray', pause: 'stop' }, 12);
  const records = [];
  for (let tick = 0; tick < 5; tick++) {
    const o = p.step(D.L0);
    close(o.births, .1); close(o.deaths, .1);
    assert.equal(countBorn(p, tick + 1), 10);
    assert.equal(live(p), 100);
    assert.equal(o.valid, true);
    records.push({ tick, births: o.births, deaths: o.deaths, living: live(p) });
  }
  return records;
});

check('Paper offspring can come from the sole fertile parent selected for death', () => {
  const N = 10, focal = 0, A = 1 / N;
  const targetT = D.TOPT + D.Q * (1 - A);
  const L = D.SB * targetT ** 4 / (D.S * (1 - A));
  let result = null;
  for (let seed = 0; seed < 100; seed++) {
    const p = D.createPlanet({ model: 'paper', N, mutation: 0,
      founders: 'gray', pause: 'stop' }, seed);
    p.x.fill(0); p.x[focal] = 1;
    const o = p.step(L);
    close(o.fertile, .1); close(o.births, .1);
    if (p.born[focal] === 1) {
      close(p.x[focal], 1); assert.equal(live(p), N);
      result = { seed, focalReplaced: true, focalChildShade: p.x[focal],
        living: live(p), fertileFraction: o.fertile };
      break;
    }
  }
  assert(result, 'No seed in the small deterministic search replaced the focal parent');
  return result;
});

check('Strict paper stop is censored, not biological extinction', () => {
  const p = D.createPlanet({ model: 'paper', N: 100,
    mutation: 0, pause: 'stop' }, 2);
  const s = D.createScore(), records = [];
  s.add(p.step(D.L0));
  for (let tick = 0; tick < 3; tick++) {
    const o = p.step(1e-6); s.add(o); records.push(o);
  }
  assert.equal(p.stopped, true); assert.equal(p.alive(), true);
  assert.equal(live(p), 100);
  assert(records.every(o => o.valid === false && o.censored === true));
  const score = s.get();
  assert(!Number.isFinite(score.persistence)); assert(!Number.isFinite(score.rms));
  assert.equal(score.validN, 1); close(score.partialPersistence, 1);
  const run = D.simulate({ model: 'paper', N: 100, pause: 'stop' },
    { mean: 0, amplitude: 0, noise: 0 }, 3, 1, 0);
  assert.equal(run.stopped, true); assert.equal(run.alive, true);
  assert.equal(run.died, null); assert.equal(run.completed, false);
  return { stopped: p.stopped, biologicallyAlive: p.alive(), living: live(p),
    statuses: records.map(o => o.status),
    validPrefixSamples: score.validN, validPrefixPersistence: score.partialPersistence,
    simulationExtinctionTime: run.died,
    fullPersistenceAvailable: Number.isFinite(score.persistence),
    fullRmsAvailable: Number.isFinite(score.rms) };
});

check('Inverse-health mortality caps at one and extinction has a zero-score tail', () => {
  const p = D.createPlanet(healthy({ lifespan: 'random', deathLink: 1 }), 7);
  p.h.fill(.05);
  const s = D.createScore(), records = [];
  for (let tick = 0; tick < 10; tick++) {
    const o = p.step(D.L0); s.add(o); records.push(o);
  }
  close(records[0].deaths, 1); assert.equal(live(p), 0);
  assert.equal(p.alive(), false); assert.equal(p.stopped, false);
  assert(records.every(o => o.valid === true && o.censored === false));
  for (const o of records.slice(1)) {
    close(o.score, 0); close(o.cover, 0); close(o.births, 0);
    close(o.T, D.temperature(p.p.ground, D.L0));
  }
  const result = s.get();
  close(result.persistence, 0); close(result.meanHealth, .005); close(result.cover, .1);
  return { initialScore: records[0].score, scoreConvention: 'pre-update state',
    postFirstUpdateLiving: records[0].postCover * p.p.N,
    persistenceOverTenUpdates: result.persistence,
    livingAtEnd: live(p), extinctTailUpdates: 9 };
});

check('Fixed lifespan advances by chronological updates despite poor health', () => {
  const p = D.createPlanet(healthy({ deathLink: 2 }), 31);
  p.h.fill(.2); p.age.fill(0);
  const livingCounts = [];
  for (let tick = 0; tick < 10; tick++) {
    p.step(D.L0); livingCounts.push(live(p));
    if (tick < 9) assert.equal(live(p), 100);
  }
  assert.equal(live(p), 0);
  return { initialHealth: .2, fixedMaximumAgeLifetimes: 1,
    mortalityLink: 2, livingAfterEachUpdate: livingCounts };
});

check('Exact health update agrees with the constant-suitability solution', () => {
  const p = D.createPlanet(healthy({ fixedLifetime: 100 }), 1);
  p.h.fill(.7);
  const T = D.TOPT + 10;
  const L = D.SB * T ** 4 / (D.S * (1 - D.GRAY));
  p.step(L);
  const w = 1 - D.K * 100, hEq = (2 * w - 1) / w;
  const expected = hEq + (.7 - hEq) * Math.exp(-w / (3 * D.PER));
  for (const h of p.h) close(h, expected, 1e-12);
  return { suitability: w, expectedHealth: expected, actualHealth: p.h[0] };
});

check('Communication-off physiology ignores other daisies but physical climate does not', () => {
  function make(otherShade, communication) {
    const p = D.createPlanet(healthy({ communication, fixedLifetime: 100 }), 10);
    p.x.fill(otherShade); p.x[0] = .6; p.h.fill(.8);
    const o = p.step(D.L0);
    return { h: p.h[0], T: o.T, felt: o.felt };
  }
  const offA = make(.58, false), offB = make(.66, false);
  close(offA.h, offB.h); assert(Math.abs(offA.T - offB.T) > 1);
  const onA = make(.58, true), onB = make(.66, true);
  assert(Math.abs(onA.h - onB.h) > 1e-5);
  const birthsA = make(.58, 'births'); close(birthsA.h, onA.h);
  return { communicationOff: [offA, offB], communicationOn: [onA, onB],
    reproductiveCueOnlyOff: birthsA };
});

check('Population accounting and score bounds hold in six explicit small regimes', () => {
  const regimes = [
    { seeds: 0, lifespan: 'random', endurance: .5, ground: .3 },
    { seeds: 3, lifespan: 'random', endurance: 3, ground: D.GRAY },
    { seeds: 3, lifespan: 'fixed', endurance: 2, ground: .8 },
    { seeds: 0, recruitment: 'unlimited', lifespan: 'random', endurance: 3 },
    { seeds: 3, health: false, lifespan: 'random', endurance: 3 },
    { seeds: 3, competition: false, lifespan: 'random', endurance: 3 }
  ];
  const output = [];
  for (const [index, settings] of regimes.entries()) {
    const p = D.createPlanet(healthy(settings), 100 + index);
    const light = D.createLight({ amplitude: .5, period: 3, rise: 0, noise: 0 }, 3);
    const s = D.createScore();
    for (let tick = 0; tick < 50; tick++) {
      const before = live(p), o = p.step(light.next()), after = live(p);
      close(after, before + 100 * (o.births - o.deaths), 1e-9);
      close(o.postCover, after / 100, 1e-12);
      assert(o.score >= 0 && o.score <= 1 + 1e-12);
      assert(Number.isFinite(o.T));
      for (let i = 0; i < p.h.length; i++) {
        assert(p.h[i] >= 0 && p.h[i] <= 1); assert(p.x[i] >= 0 && p.x[i] <= 1);
      }
      s.add(o);
    }
    const result = s.get();
    assert(result.persistence >= 0 && result.persistence <= 1 + 1e-12);
    output.push({ settings, livingAtEnd: live(p), persistence: result.persistence });
  }
  return output;
});

check('Copied state preserves random stream and event order for exact continuation', () => {
  const p = D.createPlanet(healthy({ seeds: 3, lifespan: 'random',
    founders: 'two', mutation: .008 }), 77);
  for (let tick = 0; tick < 7; tick++) p.step(D.L0);
  const q = p.copy({});
  for (let tick = 0; tick < 5; tick++) {
    const L = D.L0 * (1 + .1 * Math.sin(tick));
    assert.deepEqual(p.step(L), q.step(L));
    for (const key of ['x', 'h', 'age', 'born', 'kids', 'shed'])
      assert.deepEqual(p[key], q[key]);
  }
  return { copiedAfterUpdates: 7, identicalContinuationUpdates: 5 };
});

check('Paper and stationary-SD weather conventions use documented innovations', () => {
  const seed = 123, rho = 14 / 15, noise = .03;
  const z = D.random(seed, 11).normal(), records = [];
  for (const noiseMode of ['paper', 'stationary']) {
    const light = D.createLight({ amplitude: 0, noise, noiseMode,
      memory: -1 / Math.log(rho) / D.PER }, seed);
    close(light.next(), D.L0);
    const innovation = noise * Math.sqrt(noiseMode === 'paper' ? 2 * (1 - rho) : 1 - rho * rho);
    const second = light.next();
    close(second, D.L0 * (1 + innovation * z));
    records.push({ noiseMode, innovationStandardDeviation: innovation,
      secondIrradiance: second });
  }
  return records;
});

check('Passive paper health changes with endurance without changing paper dynamics', () => {
  const settings = { model: 'paper', N: 100, founders: 'gray', mutation: .008,
    pause: 'stop', health: true };
  const fast = D.createPlanet({ ...settings, endurance: .1 }, 310);
  const slow = D.createPlanet({ ...settings, endurance: 3 }, 310);
  const fastScore = D.createScore(), slowScore = D.createScore();
  let replacementResets = 0;
  assert(fast.probeHealth instanceof Float64Array);
  for (let tick = 0; tick < 36; tick++) {
    const L = D.L0 * (1 + .12 * Math.sin(2 * Math.PI * tick / 12));
    const a = fast.step(L), b = slow.step(L);
    for (const key of ['T', 'A', 'felt', 'cover', 'score', 'births', 'deaths',
      'fertile', 'weight', 'status', 'valid', 'censored']) assert.deepEqual(a[key], b[key]);
    for (const key of ['x', 'h', 'age', 'born', 'kids', 'shed'])
      assert.deepEqual(fast[key], slow[key]);
    assert.deepEqual(fast.snapshot().rng, slow.snapshot().rng);
    assert.equal(fast.stopped, slow.stopped);
    for (const planet of [fast, slow]) {
      for (let i = 0; i < planet.p.N; i++) {
        assert(planet.probeHealth[i] >= 0 && planet.probeHealth[i] <= 1);
        if (planet.born[i] === tick + 1) {
          close(planet.probeHealth[i], 1); replacementResets++;
        }
      }
    }
    fastScore.add(a); slowScore.add(b);
  }
  const a = fastScore.get(), b = slowScore.get();
  close(a.persistence, 1); close(b.persistence, 1);
  assert(Math.abs(a.healthProxy - b.healthProxy) > .01);
  assert.equal(fast.stopped, false);
  const stressedA = fast.step(1e-6), stressedB = slow.step(1e-6);
  assert.equal(fast.stopped, true); assert.equal(slow.stopped, true);
  assert.equal(stressedA.valid, false); assert.equal(stressedB.valid, false);
  assert.equal(fast.stopAt, slow.stopAt);
  return { pairedUpdates: 36, identicalPhysicalAndDemographicState: true,
    enduranceLifetimes: [.1, 3], healthProxy: [a.healthProxy, b.healthProxy],
    nominalPersistence: [a.persistence, b.persistence], replacementResets,
    sameStrictStopTime: fast.stopAt };
});

check('Zero passive paper health does not cause a demographic death', () => {
  const p = D.createPlanet({ model: 'paper', N: 100,
    founders: 'gray', mutation: 0, pause: 'stop', endurance: 3 }, 55);
  p.probeHealth.fill(0);
  const o = p.step(D.L0);
  close(o.healthProxy, 0); close(o.score, 1); close(o.deaths, .1);
  close(o.births, .1); assert.equal(live(p), 100);
  assert.equal(p.alive(), true); assert.equal(p.stopped, false);
  assert.equal(p.extinctAt, null);
  return { preUpdateDiagnosticHealth: o.healthProxy,
    nominalPersistence: o.score, livingAfterUpdate: live(p),
    paperReplacementFraction: o.deaths, actualExtinctionTime: p.extinctAt };
});

check('Newborns can inherit the health of their parents', () => {
  const p = D.createPlanet({ N: 100, newborn: 'parent', deathLink: 0, mutation: 0 }, 4); p.h.fill(.4);
  const before = p.population().living; p.step(D.L0); let babies = 0;
  for (let i = 0; i < 100; i++) if (p.age[i] === 0 && p.h[i] > 0) { babies++; close(p.h[i], .4); }
  assert(babies > 0 && before === 100); return { babies };
});

const result = {
  coreVersion: D.VERSION || null,
  coreSha256: crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, '../daisyworld.js'))).digest('hex'),
  scope: 'Independent small deterministic and invariant checks. No paper-wide rerun; no archived-seed validation.',
  passed: checks.filter(c => c.passed).length,
  failed: checks.filter(c => !c.passed).length,
  checks
};
console.log(JSON.stringify({ passed: result.passed, failed: result.failed,
  failures: checks.filter(c => !c.passed).map(c => ({ name: c.name, error: c.error })) }, null, 2));
if (result.failed) process.exitCode = 1;
