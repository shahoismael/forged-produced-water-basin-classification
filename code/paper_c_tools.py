"""
Paper C - shared rules: chemistry, forging, search, detectors, minerals.
Used by scripts 4b to 10. It is not run on its own.
"""
import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier

IONS = ["Na", "Ca", "Mg", "Cl", "SO4", "HCO3"]
SEVEN = IONS + ["TDS"]
W = np.array([22.990, 20.039, 12.153, 35.453, 48.03, 61.017])
SIGN = np.array([1, 1, 1, -1, -1, -1.0])
LIMIT = np.log(1.1 / 0.9)                                        # 20% relative percent difference
LAB = 0.054                                                      # log error of one laboratory result
STEP = 0.2                                                       # widest change tried, as a log
OTHERS = {0: np.array([1, 2, 3, 4, 5]), 3: np.array([0, 1, 2, 4, 5])}


# ------------------------------------------------------------------ chemistry
def digits(X):
    """Significant figures of every value, trailing zeros not counted, at most 7."""
    f = lambda v: max(1, len(f"{v:.6e}".split("e")[0].replace(".", "").rstrip("0")))
    return np.vectorize(f, otypes=[int])(X)


def round_to(X, k):
    """Round to k significant figures without creating a trailing zero, so the count of figures stays k."""
    with np.errstate(all="ignore"):
        u = 10.0 ** (np.floor(np.log10(X)) - (k - 1))
        q = X / u
        n = np.round(q)
        zero = (np.mod(n, 10) == 0) & (k > 1)
        n = np.where(zero, n + np.where((q < n) | (n >= 10.0 ** k), -1, 1), n)
        return n * u


def unit(X, k):
    with np.errstate(all="ignore"):
        return 10.0 ** (np.floor(np.log10(X)) - (k - 1))


def charge(X, extra=None):
    """Charge balance error in %, with the six ions, or also K, Sr, Ba and CO3 (extra = net and sum in meq/L)."""
    m = X[..., :6] / W
    net, total = (m * SIGN).sum(-1), m.sum(-1)
    if extra is not None:
        net, total = net + extra[..., 0], total + extra[..., 1]
    return 100 * net / total


def standard_check(X):
    s = X[..., :6].sum(-1)
    s2 = s - X[..., 5] * (1 - .4917)
    t = X[..., 6]
    return (np.abs(charge(X)) <= 5) & ((np.abs(t / s - 1) <= .1) | (np.abs(t / s2 - 1) <= .1))


def survival(A, B):
    """Chance that a re-test agrees with the report on all six ions."""
    d, s = np.log(B[..., :6] / A[..., :6]), LAB * np.sqrt(2)
    return (ndtr((LIMIT - d) / s) - ndtr((-LIMIT - d) / s)).prod(-1)


def inputs(X):
    v = np.log(X[..., :6])
    return np.concatenate([v - v.mean(-1, keepdims=True), np.log(X[..., 6:7])], -1).astype(np.float32)


# ------------------------------------------------------------------ forging
class Reports:
    """Original reports with everything a forged copy has to keep."""

    def __init__(self, X, extra):
        self.X, self.extra = np.asarray(X, float), np.asarray(extra, float)
        self.k = digits(self.X)
        self.net = ((self.X[:, :6] / W) * SIGN).sum(1)
        step = unit(self.X, self.k)[:, :6] / W
        self.close = np.where(step[:, 0] < step[:, 3], 0, 3)     # the ion (Na or Cl) reported in finer steps closes the balance
        self.even = np.abs(charge(self.X)) <= .1
        self.even_all = np.abs(charge(self.X, self.extra)) <= .1

    def __len__(self):
        return len(self.X)

    def part(self, i):
        r = object.__new__(Reports)
        for n, v in self.__dict__.items():
            setattr(r, n, v[i])
        return r


def _closed(R, X, c):
    """Set the closing ion so that cations minus anions, in meq/L, is the same as in the original."""
    m = X[..., :6] / W
    if c == 0:
        v = (R.net[:, None] - (m[..., 1:] * SIGN[1:]).sum(-1)) * W[0]
    else:
        v = (m[..., :3].sum(-1) - m[..., 4] - m[..., 5] - R.net[:, None]) * W[3]
    X[..., c] = np.where(v > 0, v, np.nan)
    return X


def forge(R, d, level, review=False):
    """d: log changes of the five free ions, shape (reports, attempts, 5). Returns the forged reports and which are allowed.
    review: the reviewer's own search. It needs no rounding and no standard check, only the re-test limit."""
    out, good = np.empty(d.shape[:2] + (7,)), np.zeros(d.shape[:2], bool)
    for c in (0, 3):
        i = np.flatnonzero(R.close == c)
        if not len(i):
            continue
        r, e, o = R.part(i), d[i], OTHERS[c]
        X0 = r.X[:, None, :]
        wide = np.broadcast_to(X0, e.shape[:2] + (7,))

        def build(f):
            X = wide.copy()
            X[..., o] *= np.exp(e * f[..., None])
            return _closed(r, X, c)
        with np.errstate(all="ignore"):
            full = survival(X0, build(np.ones(e.shape[:2]))) >= level + .005
            lo, hi = np.zeros(e.shape[:2]), np.ones(e.shape[:2])
            for _ in range(7):                                   # shrink all changes together until the report survives
                mid = (lo + hi) / 2
                ok = survival(X0, build(mid)) >= level + .005
                lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
            X = build(np.where(full, 1, lo))
            if review:
                X[..., 6] = X0[..., 6] + (X[..., :6] - X0[..., :6]).sum(-1)
                out[i], good[i] = X, np.isfinite(X).all(-1) & (X > 0).all(-1) & (survival(X0, X) >= level)
                continue
            k = r.k[:, None, :]
            X[..., o] = round_to(X[..., o], k[..., o])
            X = _closed(r, X, c)
            X[..., c] = round_to(X[..., c], k[..., c])
            X[..., 6] = round_to(X0[..., 6] + (X[..., :6] - X0[..., :6]).sum(-1), k[..., 6])
            net = ((X[..., :6] / W) * SIGN).sum(-1)
            room = .5 * unit(X[..., c], k[..., c]) / W[c]
            g = np.isfinite(X).all(-1) & (X > 0).all(-1)
            g &= survival(X0, X) >= level
            g &= np.abs(net - r.net[:, None]) <= room * (1 + 1e-9)
            g &= standard_check(X)
            g &= (np.abs(charge(X)) <= .1) == r.even[:, None]
            g &= (np.abs(charge(X, r.extra[:, None, :])) <= .1) == r.even_all[:, None]
        out[i], good[i] = X, g
    return out, good


def margin(model, X, y):
    """Confidence in class y minus the best other class. Below 0 means another basin is reported."""
    shape = X.shape[:-1]
    with np.errstate(all="ignore"):
        F = inputs(X.reshape(-1, 7))
    bad = ~np.isfinite(F).all(1)
    F[bad] = 0
    P = model.predict_proba(F)
    Y = np.broadcast_to(y.reshape(-1, *[1] * (len(shape) - 1)), shape).reshape(-1)
    i = np.arange(len(P))
    own = P[i, Y].copy()
    P[i, Y] = -1
    return np.where(bad, 9, own - P.max(1)).reshape(shape)


def search(model, R, y, attempts=1000, level=.8, guided=True, alarm=None, seed=0, people=20, batch=200, review=False):
    """Best forged copy of each report. alarm(X) > 0 means the alarm rings. Returns reports, cost and share of attempts allowed.
    Cost below 0: the report points to another basin (and no alarm rings)."""
    best, cost, allowed = np.empty((len(R), 7)), np.empty(len(R)), []
    for a in range(0, len(R), batch):
        i = np.arange(a, min(a + batch, len(R)))
        r, yy, g = R.part(i), y[i], np.random.default_rng([seed, a])

        def score(d):
            X, ok = forge(r, d, level, review)
            allowed.append(ok.mean())
            Z = np.where(ok[..., None], X, r.X[:, None, :])
            m = np.where(ok, margin(model, Z, yy), 5.0)
            if alarm is not None:
                s = alarm(Z.reshape(-1, 7)).reshape(m.shape)
                m = np.where(ok & (s > 0), 2 + s / (1 + s), m)
            return X, m
        n, row = len(i), np.arange(len(i))
        if not guided:
            for b in range(0, attempts, 100):
                X, c = score(g.uniform(-STEP, STEP, (n, 100, 5)))
                j = c.argmin(1)
                if b == 0:
                    bx, bc = X[row, j], c[row, j]
                else:
                    t = c[row, j] < bc
                    bx, bc = np.where(t[:, None], X[row, j], bx), np.where(t, c[row, j], bc)
        else:
            d = g.uniform(-STEP, STEP, (n, people, 5))
            X, c = score(d)
            for _ in range(attempts // people - 1):              # differential evolution, current-to-best
                p, q = g.integers(0, people, (2, n, people))
                top = d[row, c.argmin(1)][:, None]
                v = d + .6 * (top - d) + .6 * (d[row[:, None], p] - d[row[:, None], q])
                v = np.clip(np.where(g.random(v.shape) < .9, v, d), -STEP, STEP)
                X2, c2 = score(v)
                t = c2 < c
                d, X, c = np.where(t[..., None], v, d), np.where(t[..., None], X2, X), np.where(t, c2, c)
            j = c.argmin(1)
            bx, bc = X[row, j], c[row, j]
        none = bc >= 5                                           # no attempt was allowed: the report stays as it was
        best[i], cost[i] = np.where(none[:, None], r.X, bx), bc
    return best, cost, float(np.mean(allowed))


def random_change(R, level, rng):
    """One random balanced change for each report."""
    X, ok = forge(R, rng.uniform(-STEP, STEP, (len(R), 1, 5)), level)
    return X[:, 0], ok[:, 0]


def careless(R, rng):
    X = R.X.copy()
    X[:, [2, 4]] *= 1 + .1 * rng.choice([-1, 1], (len(X), 2))
    X[:, 6] += (X[:, :6] - R.X[:, :6]).sum(1)
    return round_to(X, R.k)


def blend(R, y, pool, pool_y, level, rng):
    """Mix with a real brine from another basin, as much as the re-test limit allows."""
    out, mixed = R.X.copy(), np.zeros(len(R), bool)
    for i in range(len(R)):
        o = pool[rng.choice(np.flatnonzero(pool_y != y[i]))]
        for f in np.linspace(.5, .01, 50):
            z = round_to((1 - f) * R.X[i] + f * o, R.k[i])
            if survival(R.X[i], z) >= level and (z != R.X[i]).any():
                out[i], mixed[i] = z, True
                break
    return out, mixed


# ------------------------------------------------------------------ models
def main_classifier(setting, X, y, seed, trees=500):
    rule, mtry, leaf, weight = setting
    kind = ExtraTreesClassifier if rule == "extratrees" else RandomForestClassifier
    m = kind(trees, max_features=mtry, min_samples_leaf=leaf, bootstrap=True, n_jobs=-1, random_state=seed)
    n = np.bincount(y)
    return m.fit(inputs(X), y, sample_weight=(len(y) / (n * len(n)))[y] if weight == "balanced" else None)


class Detectors:
    """Four ordinary detectors. A higher score is more suspicious."""
    NAMES = ["ion-ratio outlier", "cross-ion prediction", "claimed basin", "trained detector"]

    def __init__(self, X, y, model, seed):
        F = inputs(X)[:, :5].astype(float)
        self.model, self.all = model, self._shape(F)
        self.by = {k: self._shape(F[y == k]) for k in np.unique(y)}
        L, self.cross = np.log(X[:, :6]), []
        for j in range(6):
            q = np.delete(L, j, 1)
            h = HistGradientBoostingRegressor(max_iter=150, random_state=seed).fit(q, L[:, j])
            self.cross.append((h, (L[:, j] - h.predict(q)).std()))

    @staticmethod
    def _shape(F):
        return F.mean(0), np.linalg.pinv(np.cov(F.T) + 1e-6 * np.eye(5))

    @staticmethod
    def _wide(X):
        s = X[:, :6].sum(1)
        return np.c_[inputs(X), charge(X), np.log(X[:, 6] / s), np.log(X[:, 0] / X[:, 3]), np.log(X[:, 1] / X[:, 2])]

    def train(self, genuine, forged, seed):
        Z = self._wide(np.r_[genuine, forged])
        w = np.r_[np.full(len(genuine), 1 / len(genuine)), np.full(len(forged), 1 / len(forged))] * len(Z) / 2
        self.gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, random_state=seed)
        self.gb.fit(Z, np.r_[np.zeros(len(genuine)), np.ones(len(forged))], sample_weight=w)

    def score(self, name, X):
        F = inputs(X)[:, :5].astype(float)
        if name == self.NAMES[0]:
            d = F - self.all[0]
            return ((d @ self.all[1]) * d).sum(1)
        if name == self.NAMES[1]:
            L = np.log(X[:, :6])
            return np.max([np.abs(L[:, j] - h.predict(np.delete(L, j, 1))) / s for j, (h, s) in enumerate(self.cross)], 0)
        if name == self.NAMES[2]:
            p, out = self.model.predict(inputs(X)), np.empty(len(X))
            for k, (m, P) in self.by.items():
                i = p == k
                d = F[i] - m
                out[i] = ((d @ P) * d).sum(1)
            return out
        return self.gb.predict_proba(self._wide(X))[:, 1]


# ------------------------------------------------------------------ minerals
def saturation(X):
    """Saturation index of halite, gypsum and anhydrite at 25 C (PHREEQC, Pitzer). None if the package is missing."""
    try:
        import phreeqpython
        ip = phreeqpython.PhreeqPython(database="pitzer.dat").ip
    except Exception as e:
        print(f"  Mineral test skipped ({type(e).__name__}). Install it with:  python -m pip install phreeqpython")
        return None
    names, out = ["Halite", "Gypsum", "Anhydrite"], np.full((len(X), 3), np.nan)
    for i, v in enumerate(X):
        rho = 1 + 0.00065 * v[6] / 1000
        text = (f"SOLUTION 1\n temp 25\n pH 7\n units mg/L\n density {rho:.4f} calculate\n Na {v[0]}\n Ca {v[1]}\n Mg {v[2]}\n Cl {v[3]}\n"
                f" S(6) {v[4]} as SO4\n Alkalinity {v[5]} as HCO3\nEND\n")
        try:
            ip.run_string(text)
            out[i] = [ip.get_si(1, n) for n in names]
        except Exception:
            pass
    out[~np.isfinite(out) | (out < -90)] = np.nan
    return out


# ------------------------------------------------------------------ statistics
def draw_blocks(block, basin, times, seed):
    """Bootstrap weights of reports: whole blocks are drawn again inside each basin."""
    names, code = np.unique(block, return_inverse=True)
    home = np.empty(len(names), object)
    home[code] = basin
    g, w = np.random.default_rng(seed), np.zeros((times, len(names)))
    for b in np.unique(basin):
        i = np.flatnonzero(home == b)
        w[:, i] = g.multinomial(len(i), np.full(len(i), 1 / len(i)), times)
    return w[:, code]


def share(v, weights, base=None):
    """Share with a 95% interval. base: which reports count in the denominator."""
    v = np.asarray(v, float)
    base = np.ones(len(v)) if base is None else np.asarray(base, float)
    with np.errstate(all="ignore"):
        b = (weights * v * base).sum(1) / (weights * base).sum(1)
    return float((v * base).sum() / base.sum()), *np.nanpercentile(b, [2.5, 97.5])
