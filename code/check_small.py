import numpy as np
from numpy.polynomial import legendre as L
rng = np.random.default_rng(1)
d, N, k, M = 2, 40, 8, 1_000_000
Sig = np.array([[2.0, 0.6], [0.6, 0.5]])
Y = rng.multivariate_normal(np.zeros(d), Sig, size=N)
Sh = Y.T @ Y / N

def feats(t):
    return np.stack([L.legval(2 * t - 1, np.eye(k + 1)[j]) for j in range(k + 1)], 1)

idx = rng.integers(0, N, M)
t = rng.uniform(size=M)
z = rng.normal(size=(M, d))
s = t[:, None] * Y[idx] + (1 - t)[:, None] * z
u = Y[idx] - z
phi = (feats(t)[:, :, None] * s[:, None, :]).reshape(M, -1)
coef = np.linalg.lstsq(phi, u, rcond=None)[0].T.reshape(d, k + 1, d)

def A(tt):
    e = feats(np.array([tt]))[0]
    return np.einsum("j,ijl->il", e, coef)

def rhs(tt, X):
    return A(tt) @ X

X, n = np.eye(d), 4000
h = 1 / n
for i in range(n):
    a = i * h
    k1 = rhs(a, X); k2 = rhs(a + h / 2, X + h / 2 * k1)
    k3 = rhs(a + h / 2, X + h / 2 * k2); k4 = rhs(a + h, X + h * k3)
    X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def sqrtm(S):
    w, U = np.linalg.eigh(S)
    return U @ np.diag(np.sqrt(w)) @ U.T

print("learned map M:\n", X.round(4))
print("sqrt(sample second moment):\n", sqrtm(Sh).round(4))
print("sqrt(true Sigma):\n", sqrtm(Sig).round(4))
print("||M - sqrt(Sh)||_F =", np.linalg.norm(X - sqrtm(Sh)).round(4))
print("||M - sqrt(Sig)||_F =", np.linalg.norm(X - sqrtm(Sig)).round(4))
print("||sqrt(Sh) - sqrt(Sig)||_F =", np.linalg.norm(sqrtm(Sh) - sqrtm(Sig)).round(4))
