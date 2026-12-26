"""The cross-classified Poisson models of US county overdose deaths (code/38), written again so that a
hidden count can enter as "a number from 1 to 9" as well as with a value. This file holds functions only; code/119 and code/120 run them.

log rate = fixed effects + county + county by period + one set of effects for each grouping (state, drug market, and where a model has them
commuting zone or Census division), each lasting or also by period; Poisson with log person-years as the offset.

Method, as lme4 with nAGQ = 0, which code/38 uses: for given variances the coefficients and the random effects are found together, and the
variances maximize the Laplace approximation of the likelihood. County effects are solved out county by county, which leaves a dense system
in the effects of the groupings. With one value for every hidden count the fits agree with code/38's (code/119, task check).

A hidden count known only as 1 to 9 contributes log P(1 <= Y <= 9). Its derivatives are those of a Poisson count, with the expected count
given 1 to 9 in place of the count and that count's variance taken off the information.
"""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import gammaln

K = np.arange(1, 10)
LK = gammaln(K + 1)
DEFAULT = (("state", True), ("market", True))      # each grouping, and whether it also has effects by period
# Census divisions by state FIPS (Census Bureau regions and divisions), as in code/63
DIVISION = {**dict.fromkeys(("09", "23", "25", "33", "44", "50"), 1), **dict.fromkeys(("34", "36", "42"), 2), **dict.fromkeys(("17", "18", "26", "39", "55"), 3),
            **dict.fromkeys(("19", "20", "27", "29", "31", "38", "46"), 4), **dict.fromkeys(("10", "11", "12", "13", "24", "37", "45", "51", "54"), 5),
            **dict.fromkeys(("01", "21", "28", "47"), 6), **dict.fromkeys(("05", "22", "40", "48"), 7),
            **dict.fromkeys(("04", "08", "16", "30", "32", "35", "49", "56"), 8), **dict.fromkeys(("06", "41", "53"), 9)}


class Panel:
    """A balanced county by period panel. n, hid and off are N x T: deaths, whether the count is hidden, and log person-years."""

    def __init__(self, counties, panel):
        p = panel.merge(counties, on="fips")
        p = p[p.py > 0].sort_values(["st", "market", "fips", "t"])
        self.T, self.N = p.t.nunique(), p.fips.nunique()
        assert len(p) == self.N * self.T, "the panel is not balanced"
        self.times = np.sort(p.t.unique())
        self.one = p.iloc[:: self.T].reset_index(drop=True)
        self.fips = self.one.fips.to_numpy()
        grid = lambda v: v.to_numpy(float).reshape(self.N, self.T)
        self.n, self.hid, self.off = grid(p.n.fillna(-1)), grid(p.hidden) == 1, np.log(grid(p.py))
        self.post = grid(p.post) if "post" in p else None
        self.codes = {}
        self.group("state", self.one.st)
        self.group("market", self.one.market)

    def group(self, name, values):
        """Set a grouping of the counties: values has one entry per county, in the panel's order."""
        code, levels = pd.factorize(pd.Series(np.asarray(values)).astype(str))
        self.codes[name] = (code, levels)

    def county(self, *columns):
        """The named county columns as N x k; urbrur is a class and gives one column for each class after the first."""
        out = []
        for c in columns:
            if c == "urbrur":
                out += [(self.one.urbrur == u).to_numpy(float) for u in sorted(self.one.urbrur.unique())[1:]]
            else:
                out.append(self.one[c].to_numpy(float))
        return np.column_stack(out) if out else np.zeros((self.N, 0))

    # blocks of fixed effects, each N x T x k
    def periods(self):
        return np.tile(np.eye(self.T)[None], (self.N, 1, 1))

    def constant(self, *columns):
        return np.repeat(self.county(*columns)[:, None, :], self.T, axis=1)

    def by_period(self, *columns):
        """A slope for each period after the first."""
        Z, out = self.county(*columns), []
        for t in range(1, self.T):
            a = np.zeros((self.N, self.T, Z.shape[1]))
            a[:, t] = Z
            out.append(a)
        return np.concatenate(out, axis=2)

    def after(self, *columns):
        """The share of the period after fentanyl's arrival, times each column (with no column, that share alone)."""
        return self.post[:, :, None] * (self.county(*columns)[:, None, :] if columns else 1.0)

    def counts(self, hidden):
        """The counts and the mask of hidden ones: hidden is 'none' (no value) or the value every hidden count takes."""
        if str(hidden) == "none":
            return self.n, self.hid
        return np.where(self.hid, float(hidden), self.n), np.zeros_like(self.hid)


def pieces(eta, y, hid):
    """Log likelihood, its first derivative and minus its second, in the log mean; hid marks counts known only as 1 to 9."""
    lam = np.exp(eta)
    lp = y * eta - lam - gammaln(np.where(hid, 0, y) + 1)
    g = y - lam
    h = lam.copy()
    if hid.any():
        e = eta[hid]
        q = K[None, :] * e[:, None] - LK[None, :]
        m = q.max(1)
        p = np.exp(q - m[:, None])
        s = p.sum(1)
        p /= s[:, None]
        mu = p @ K
        v = p @ (K ** 2) - mu ** 2
        lp[hid] = m + np.log(s) - np.exp(e)
        g[hid] = mu - np.exp(e)
        h[hid] = np.maximum(np.exp(e) - v, 1e-9)
    return lp, g, h


class Model:
    def __init__(self, pan, X, y, hid, groups=DEFAULT):
        """X is a list of fixed-effect blocks; groups names the groupings and whether each also has effects by period."""
        self.pan, self.y, self.hid, self.off = pan, y, hid, pan.off
        self.X = np.concatenate(X, axis=2)
        self.N, self.T, self.p = self.X.shape
        self.X2 = self.X.reshape(-1, self.p)
        self.names = ["county"] + (["county_time"] if self.T > 1 else [])
        self.g, at = [], 0
        for name, by in groups:
            code, levels = pan.codes[name]
            by = by and self.T > 1
            r, n = self.T if by else 1, len(levels)
            self.names += [name] + ([name + "_time"] if by else [])
            self.g.append(dict(name=name, by=by, r=r, n=n, code=code, at=at, sum=csr_matrix((np.ones(self.N), (code, np.arange(self.N))), shape=(n, self.N))))
            at += n * r
        self.D = at
        self.pairs = []
        for i, a in enumerate(self.g):
            for b in self.g[i:]:
                key, inv = np.unique(a["code"].astype(np.int64) * b["n"] + b["code"], return_inverse=True)
                rows = a["at"] + (key // b["n"])[:, None] * a["r"] + np.arange(a["r"])
                cols = b["at"] + (key % b["n"])[:, None] * b["r"] + np.arange(b["r"])
                self.pairs.append((a, b, csr_matrix((np.ones(self.N), (inv, np.arange(self.N))), shape=(len(key), self.N)), rows, cols))
        self.start = None

    def loadings(self, v):
        """For each grouping, the square root of the covariance of one level's effects over the periods."""
        T, out = self.T, []
        for g in self.g:
            if g["by"]:
                out.append(np.linalg.cholesky(v[g["name"]] * np.ones((T, T)) + v[g["name"] + "_time"] * np.eye(T) + 1e-12 * np.eye(T)))
            else:
                out.append(np.sqrt(v[g["name"]]) * np.ones((T, 1)))
        return out

    def effects(self, L, u):
        """The groupings' effects on every county and period, from the standardized effects u."""
        out = np.zeros((self.N, self.T))
        for g, l in zip(self.g, L):
            out += (u[g["at"]: g["at"] + g["n"] * g["r"]].reshape(g["n"], g["r"]) @ l.T)[g["code"]]
        return out

    def onto(self, L, a):
        """L' times the sum of a (N x T x k) over each level, stacked over the groupings."""
        k = a.shape[2]
        flat = a.reshape(self.N, -1)
        return np.concatenate([np.einsum("tr,gtk->grk", l, (g["sum"] @ flat).reshape(g["n"], self.T, k)).reshape(-1, k) for g, l in zip(self.g, L)])

    def laplace(self, values):
        """Laplace log likelihood at the variances (order: names), after solving for coefficients and random effects together."""
        v = dict(zip(self.names, values))
        su, sv = v["county"], v.get("county_time", 0.0)
        T, N, p = self.T, self.N, self.p
        L = self.loadings(v)
        if self.start is None:
            b0 = np.zeros(p)
            b0[:T] = np.log(np.maximum(self.y, .5).sum(0) / np.exp(self.off).sum(0))
            self.start = (b0, np.zeros(self.D), np.zeros((N, T)))
        b, u, a = self.start                                      # coefficients; standardized group effects; C^-1 times the county effects
        Cx = lambda x: su * x.sum(1, keepdims=True) + sv * x      # C is the covariance of a county's effects over the periods
        pen = lambda u_, a_: 0.5 * (u_ ** 2).sum() + 0.5 * (a_ * Cx(a_)).sum()
        fixed = lambda b_: (self.X2 @ b_).reshape(N, T)
        eta = self.off + fixed(b) + self.effects(L, u) + Cx(a)
        if not np.isfinite(eta).all() or np.abs(eta - self.off).max() > 25:    # the variances jumped: start again from no effects
            u, a = np.zeros_like(u), np.zeros_like(a)
            eta = self.off + fixed(b)
        lp, g, h = pieces(eta, self.y, self.hid)
        obj = lp.sum() - pen(u, a)
        for it in range(200):
            d = h / (1 + sv * h)
            c = su / (1 + su * d.sum(1))
            z = eta - self.off + g / h
            WX = d[:, :, None] * self.X
            WX -= (c[:, None] * d)[:, :, None] * WX.sum(1)[:, None, :]
            Wz = d * z - c[:, None] * d * (d * z).sum(1, keepdims=True)
            A = self.X2.T @ WX.reshape(-1, p)
            f = self.X2.T @ Wz.reshape(-1)
            LF = self.onto(L, np.concatenate([WX, Wz[:, :, None]], axis=2))
            WW = -(c[:, None] * d)[:, :, None] * d[:, None, :]
            WW[:, range(T), range(T)] += d
            WW = WW.reshape(N, -1)
            B = np.zeros((self.D, self.D))
            for (ga, gb, S, rows, cols), (la, lb) in zip(self.pairs, ((L[i], L[j]) for i in range(len(L)) for j in range(i, len(L)))):
                M = la.T @ (S @ WW).reshape(-1, T, T) @ lb
                B[rows[:, :, None], cols[:, None, :]] = M
                if ga is not gb:
                    B[cols[:, :, None], rows[:, None, :]] = M.transpose(0, 2, 1)
            B[np.diag_indices(self.D)] += 1
            cf = cho_factor(B, lower=True, check_finite=False, overwrite_a=True)
            sol = cho_solve(cf, LF, check_finite=False)
            S1 = A - LF[:, :p].T @ sol[:, :p]
            nb = np.linalg.solve(S1, f - LF[:, :p].T @ sol[:, p])
            nu = sol[:, p] - sol[:, :p] @ nb
            Fb, Qu = fixed(nb), self.effects(L, nu)
            e = z - Fb - Qu
            na = d * e - c[:, None] * d * (d * e).sum(1, keepdims=True)
            neta = self.off + Fb + Qu + Cx(na)
            big = np.abs(neta - eta).max()
            step = min(1.0, 3.0 / big) if big > 0 else 1.0
            for _ in range(30):                                   # halve the step until the penalized likelihood does not fall
                tb, tu, ta, teta = b + step * (nb - b), u + step * (nu - u), a + step * (na - a), eta + step * (neta - eta)
                tlp, tg, th = pieces(teta, self.y, self.hid)
                tobj = tlp.sum() - pen(tu, ta)
                if np.isfinite(tobj) and tobj >= obj - 1e-10 * (1 + abs(obj)):
                    break
                step /= 2
            b, u, a, eta, lp, g, h, obj = tb, tu, ta, teta, tlp, tg, th, tobj
            if big < 1e-7:
                break
        else:
            return -1e12
        self.start = (b, u, a)
        self.b, self.eta = b, eta
        ld = np.log1p(sv * h).sum() + np.log1p(su * (h / (1 + sv * h)).sum(1)).sum() + 2 * np.log(np.diag(cf[0])).sum()
        self.S1 = S1
        return obj - 0.5 * ld

    def fit(self, start=None, floor=1e-7, tol=1e-9):
        """Maximize over the log variances, with a floor in place of zero."""
        guess = dict(county=.13, county_time=.033, state=.13, state_time=.017, market=.017, market_time=.015, zone=.02, division=.03, division_time=.01)
        guess.update({k: max(x, 1e-3) for k, x in (start or {}).items()})
        lo, hi = np.log(floor), np.log(5.0)
        x0 = np.clip(np.log([guess[k] for k in self.names]), lo, hi)
        f = lambda q: -self.laplace(np.exp(np.clip(q, lo, hi)))

        def grad(q):
            out = np.zeros(len(q))
            for i in range(len(q)):
                s = np.zeros(len(q))
                s[i] = 2e-3
                out[i] = (f(q + s) - f(q - s)) / 4e-3
            return out
        o = minimize(f, x0, jac=grad, method="L-BFGS-B", bounds=[(lo, hi)] * len(x0), options=dict(ftol=tol, gtol=1e-3, maxiter=200))
        q = np.exp(np.clip(o.x, lo, hi))
        self.ll = self.laplace(q)
        self.v = dict(zip(self.names, q))
        self.se = np.sqrt(np.diag(np.linalg.inv(self.S1)))
        self.evals, self.message = o.nfev, o.message
        return self

    @property
    def time(self):
        """The variance of the period effects, the change over time that the whole country shares."""
        return float(np.var(self.b[: self.T], ddof=1)) if self.T > 1 else 0.0

    @property
    def lasting(self):
        return self.v["county"] + sum(self.v[g["name"]] for g in self.g)


def resample(counties, panel, r):
    """Bootstrap draw r: whole states drawn with replacement. A state drawn twice enters as two states, its counties as new counties, and a
    market keeps its name, as code/38's bootstrap does. Draw 0 is the data as they are."""
    if r == 0:
        return counties, panel
    states = np.sort(counties.st.unique())
    take = np.random.default_rng(20261224900 + r).choice(states, len(states), replace=True)
    c = pd.concat([counties[counties.st == s].assign(st=f"{s}_{j}", new=lambda d, j=j: d.fips + f"_{j}") for j, s in enumerate(take)])
    p = c[["fips", "new"]].merge(panel, on="fips").drop(columns="fips").rename(columns={"new": "fips"})
    return c.drop(columns="fips").rename(columns={"new": "fips"}), p


def expected_hidden(eta):
    """The expected count given a number from 1 to 9, at log mean eta."""
    q = K[None, :] * eta[:, None] - LK[None, :]
    p = np.exp(q - q.max(1, keepdims=True))
    return (p @ K) / p.sum(1)


def impute(eta, hid, y, rng):
    """code/38's draw: each hidden count from a Poisson at the fitted mean, cut to 1 to 9."""
    q = K[None, :] * eta[hid][:, None] - LK[None, :]
    p = np.exp(q - q.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = y.copy()
    y[hid] = 1 + (rng.random(hid.sum())[:, None] > np.cumsum(p, axis=1)).sum(1)
    return y
