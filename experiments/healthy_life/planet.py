"""The demographic extension of Supplement S8 and passive health along the main model.

`demographic` lets heat and cold kill daisies and leaves ground bare where births
fall short. A daisy at local temperature T_i grows at the rate
w = max(0, 1 - k (T_i - T*)^2). Its health h obeys tau dh/dt = w (1 - h) - (1 - w)
and it dies at h = 0. Every daisy also dies with probability 0.1 per update. The
living daisies produce a Poisson number of seeds with mean h w each. A seed needs a
bare site. Bare ground reflects as much light as the gray founders.

`main_model` is Algorithm 1 with adults waiting when none can reproduce. Health is
recorded along the way and changes nothing.

Rules, with the names used in Table S21:
  both            Both interactions
  gray births     Births follow a gray planet. The actual temperature acts on health.
  no competition  A seed takes the shade of the last occupant of its site.
  gray climate    Climate ignores the daisies. Births and health follow a gray planet.
  one shade       One fixed shade. There is no mutation.
"""
import numpy as np

RULES = ("both", "gray births", "no competition", "gray climate", "one shade")
N, VACANCIES = 8000, 800        # sites, sites renewed per update
SOLAR, SIGMA = 917., 5.67e-8    # W/m^2, W/m^2/K^4
GROWTH, HEATING, OPTIMUM = .003265, 20., 295.5  # 1/K^2, K, K
MUTATION, MEAN_LIGHT = .008, 1.26
GRAY = 1 - SIGMA * OPTIMUM**4 / (SOLAR * MEAN_LIGHT)
PERIOD, RAMP, UPDATES = 30, 840, 3600  # ten updates are one mean lifetime

STATE = ("T_felt", "T_surface", "cover", "health", "dark", "weight", "growing",
         "deaths_random", "deaths_health", "births", "change_living", "change_births", "change_deaths")
READOUT = ("T_felt", "T_surface", "weight", "E2_local", "E2_planet", "spread", "clip", "paused")


def temperature(albedo, light):
    return (SOLAR * light * (1 - albedo) / SIGMA)**.25


def weight(local):
    return np.maximum(0, 1 - GROWTH * (local - OPTIMUM)**2)


def fluctuations(rng, n, sd=.03, rho=14 / 15):
    """First-order autoregressive series with standard deviation sd."""
    series = np.zeros(n)
    x = rng.normal(0, sd)
    for j in range(n):
        series[j] = x
        x = rho * x + np.sqrt(1 - rho**2) * sd * rng.normal()
    return series


def sunlight(seed, amplitude, period=PERIOD, ramp=RAMP, n=UPDATES):
    """Irradiance in units of the solar constant. The amplitude is a fraction of the mean."""
    j = np.arange(n)
    base = MEAN_LIGHT * (1 + fluctuations(np.random.default_rng([288, 2700, seed]), n))
    return base * (1 + amplitude * np.minimum(1, j / ramp) * np.sin(2 * np.pi * j / period))


def after_update(health, w, tau):
    """Exact solution of the health law over one update at constant w, without limits."""
    with np.errstate(divide="ignore", invalid="ignore"):
        limit = 2 - 1 / w
        return np.where(w > 0, limit + (health - limit) * np.exp(-w / tau), health - 1 / tau)


def demographic(seed, light, rule, tau, seeds=1., newborn=1.):
    """One row per update, recorded before replacement. Counts are fractions of N.

    tau is the endurance in updates. `newborn` is the health at birth, or "parent".
    """
    rng = np.random.default_rng([288, 2701, seed])
    shade, health = np.full(N, GRAY), np.ones(N)
    out = np.zeros((len(light), len(STATE)))
    sites = np.arange(N)
    sd = 0 if rule == "one shade" else MUTATION
    for j, level in enumerate(light):
        alive = health > 0
        n = alive.sum()
        albedo = shade[alive].sum() / N + (1 - n / N) * GRAY
        reference = GRAY if rule == "gray climate" else albedo
        T = temperature(reference, level)
        out[j, :2] = T, temperature(albedo, level)
        if n == 0:
            out[j:, 0] = out[j:, 1] = temperature(GRAY, light[j:])
            break
        w = np.where(alive, weight(T + HEATING * (reference - shade)), 0)
        dark = (alive & (shade < .6)).sum() / N
        if rule == "gray births":
            chance = np.where(alive, weight(temperature(GRAY, level) + HEATING * (GRAY - shade)), 0)
        else:
            chance = w
        chance = chance * health
        after = np.where(alive, np.minimum(1, after_update(health, w, tau)), 1)
        random = alive & (rng.random(N) < VACANCIES / N)
        exhausted = alive & ~random & (after <= 1e-9)
        dead = random | exhausted
        total = chance.sum()
        bare = sites[dead | ~alive]
        before = health
        health = np.where(alive & ~dead, np.maximum(after, 1e-9), 0)
        births = min(len(bare), rng.poisson(seeds * total)) if total > 0 else 0
        born = 0.
        if births:
            i = rng.permutation(bare)[:births]
            parent = np.searchsorted(np.cumsum(chance) / total, rng.random(births), side="right").clip(max=N - 1)
            source = i if rule == "no competition" else parent
            shade[i] = np.clip(shade[source] + rng.normal(0, sd, births), 0, 1)
            health[i] = before[parent] if newborn == "parent" else newborn
            born = health[i].sum()
        last = np.maximum(after, 0)
        out[j, 2:] = (n / N, before.sum() / N, dark, w.sum() / n, (w > 0).sum() / N,
                      random.sum() / N, exhausted.sum() / N, births / N,
                      (last[alive] - before[alive]).sum() / N, born / N, -last[dead].sum() / N)
    return out


def main_model(seed, light, rule, taus=(10, 20, 30), exact=False):
    """Algorithm 1 with passive health for each endurance in `taus`.

    Returns the readouts and, for each endurance, the mean health and the fraction of
    daisies whose health reaches zero in the update. Health takes one Euler step per
    update, or the exact step when `exact` is set.
    """
    rng = np.random.default_rng([288, 2702, seed])
    shade = np.full(N, GRAY)
    tau = np.array(taus, float)[:, None]
    health = np.ones((len(taus), N))
    out = np.empty((len(light), len(READOUT)))
    passive = np.empty((len(light), len(taus), 2))
    sd = 0 if rule == "one shade" else MUTATION
    for j, level in enumerate(light):
        albedo = shade.mean()
        reference = GRAY if rule == "gray climate" else albedo
        T = temperature(reference, level)
        local = T + HEATING * (reference - shade)
        w = weight(local)
        chance = weight(temperature(GRAY, level) + HEATING * (GRAY - shade)) if rule == "gray births" else w
        square = (local - OPTIMUM)**2
        total = chance.sum()
        out[j] = (T, temperature(albedo, level), w.mean(), square.mean(), (T - OPTIMUM)**2,
                  square.mean() - (T - OPTIMUM)**2, np.maximum(0, GROWTH * square - 1).mean(), total == 0)
        after = after_update(health, w, tau) if exact else health + (w * (1 - health) - (1 - w)) / tau
        passive[j] = np.c_[health.mean(1), ((after <= 0) & (health > 0)).sum(1) / N]
        health = np.clip(after, 0, 1)
        if total == 0:
            continue
        i = rng.choice(N, VACANCIES, replace=False)
        source = i if rule == "no competition" else np.searchsorted(
            np.cumsum(chance) / total, rng.random(VACANCIES), side="right").clip(max=N - 1)
        shade[i] = np.clip(shade[source] + rng.normal(0, sd, VACANCIES), 0, 1)
        health[:, i] = 1
    return out, passive
