import numpy as np
from numpy.polynomial import legendre as L

x, w = L.leggauss(200)
tq, wq = (x + 1) / 2, w / 2

def target(Sig, k):
    d = len(Sig)
    G = np.zeros((d * (k + 1),) * 2)
    P = np.zeros((d, d * (k + 1)))
    for t, wt in zip(tq, wq):
        e = np.array([L.legval(2 * t - 1, np.eye(k + 1)[j]) for j in range(k + 1)])
        C = t * t * Sig + (1 - t) ** 2 * np.eye(d)
        K = t * Sig - (1 - t) * np.eye(d)
        G += wt * np.kron(np.outer(e, e), C)
        P += wt * np.kron(e[None, :], K)
    g, U = np.linalg.eigh(G)
    return P @ U @ np.diag(g ** -0.5) @ U.T

def run(Phi, N, width, scale, eta, iters, rng):
    dout, din = Phi.shape
    dims = [din] + [width] * (N - 1) + [dout]
    Ws = [rng.normal(0, scale / np.sqrt(dims[j]), (dims[j + 1], dims[j])) for j in range(N)]
    for it in range(iters):
        P = np.eye(din)
        pre = [P]
        for W in Ws:
            P = W @ P
            pre.append(P)
        R = P - Phi
        loss = 0.5 * np.sum(R ** 2)
        if loss < 1e-10:
            return it, loss
        post = np.eye(dout)
        grads = [None] * N
        for j in reversed(range(N)):
            grads[j] = post.T @ R @ pre[j].T
            post = post @ Ws[j]
        for j in range(N):
            Ws[j] -= eta * grads[j]
    return None, loss

Sig = np.array([[2.0, 0.6], [0.6, 0.5]])
for k in (1, 3):
    Phi = target(Sig, k)
    sv = np.linalg.svd(Phi, compute_uv=False)
    print(f"k={k} Phi {Phi.shape} sigma_min={sv.min():.3f} sigma_max={sv.max():.3f}")
    for N in (1, 2, 3, 4):
        for scale in (0.1, 1.0):
            rng = np.random.default_rng(0)
            res = [run(Phi, N, 8, scale, 0.05, 100000, rng) for _ in range(20)]
            ok = [r[0] for r in res if r[0] is not None]
            worst = max(r[1] for r in res)
            med = int(np.median(ok)) if ok else None
            print(f"  depth {N} init {scale}: converged {len(ok)}/20, median steps {med}, worst final loss {worst:.1e}")
