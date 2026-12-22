import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def phi(t, lam):
    return (t * lam - (1 - t)) / np.sqrt(t**2 * lam + (1 - t) ** 2)


def gd_scalar(target, init, eta, iters, eps):
    a = init.copy()
    hit = np.full(target.shape, -1)
    for k in range(iters):
        p = a.prod(-1)
        r = p - target
        loss = 0.5 * r**2
        new = (loss <= eps) & (hit < 0)
        hit[new] = k
        if (hit >= 0).all():
            break
        g = np.empty_like(a)
        for j in range(a.shape[-1]):
            g[..., j] = r * np.delete(a, j, axis=-1).prod(-1)
        a -= eta * g
    return hit, 0.5 * (a.prod(-1) - target) ** 2


def exp1():
    lam = 0.5
    ts = np.linspace(0.01, 0.99, 197)
    seeds = 32
    eta, iters, eps = 0.05, 200000, 1e-8
    res = {}
    for N in (1, 2, 3):
        tgt = np.repeat(phi(ts, lam)[:, None], seeds, 1)
        init = rng.normal(0, 0.5, size=(len(ts), seeds, N))
        hit, _ = gd_scalar(tgt, init, eta, iters, eps)
        h = np.where(hit < 0, iters, hit).astype(float)
        res[f"random_N{N}"] = np.median(h, 1)
        if N >= 2:
            binit = np.full((len(ts), seeds, N), 0.5)
            bhit, bloss = gd_scalar(tgt, binit, eta, iters, eps)
            res[f"balanced_pos_N{N}_fail_share"] = float((bhit < 0)[:, 0][ts < 1 / (1 + lam)].mean())
            res[f"balanced_pos_N{N}_final_loss_t0.3"] = float(bloss[np.argmin(abs(ts - 0.3)), 0])
            res[f"balanced_pos_N{N}_phi2half_t0.3"] = float(0.5 * phi(0.3, lam) ** 2)
            res[f"balanced_N{N}"] = np.where(bhit < 0, iters, bhit)[:, 0].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ts, phi(ts, lam), color="k")
    ax[0].axhline(0, color="gray", lw=0.6)
    ax[0].axvline(1 / (1 + lam), color="r", ls=":", lw=1)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel(r"target $\varphi(t)$")
    ax[0].set_title(r"Target velocity coefficient, $\lambda=1/2$")
    for N, c in zip((1, 2, 3), ("tab:blue", "tab:orange", "tab:green")):
        ax[1].semilogy(ts, res[f"random_N{N}"], color=c, label=f"depth {N}, random init")
    ax[1].semilogy(ts, res["balanced_N2"], color="tab:orange", ls="--", label="depth 2, balanced init > 0")
    ax[1].axvline(1 / (1 + lam), color="r", ls=":", lw=1)
    ax[1].set_xlabel("t")
    ax[1].set_ylabel(r"GD steps to excess loss $\leq 10^{-8}$")
    ax[1].set_title("Iterations to converge (cap 2e5)")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_crossing.pdf")
    i_near = np.argmin(abs(ts - 2 / 3))
    i_far = np.argmin(abs(ts - 0.2))
    summ = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    for N in (1, 2, 3):
        summ[f"random_N{N}_median_steps_t0.2"] = float(res[f"random_N{N}"][i_far])
        summ[f"random_N{N}_median_steps_t2/3"] = float(res[f"random_N{N}"][i_near])
    return summ


def exp2():
    lam = np.array([2.0, 0.25])
    t = 0.5
    Sig = np.diag(lam)
    V = t**2 * Sig + (1 - t) ** 2 * np.eye(2)
    C = t * Sig - (1 - t) * np.eye(2)
    w, U = np.linalg.eigh(V)
    Vmh = U @ np.diag(w**-0.5) @ U.T
    Phi = C @ Vmh
    ms = np.array([50, 100, 200, 400, 800, 1600, 3200, 6400, 12800])
    reps = 200
    errs = []
    for m in ms:
        e = []
        for _ in range(reps):
            th1 = rng.normal(size=(m, 2)) * np.sqrt(lam) + np.array([1.0, -1.0])
            z = rng.normal(size=(m, 2))
            st = t * th1 + (1 - t) * z
            W = th1 - z
            sc = st - st.mean(0)
            Wc = W - W.mean(0)
            Vh = sc.T @ sc / m
            Ch = Wc.T @ sc / m
            wv, Uv = np.linalg.eigh(Vh)
            Phih = Ch @ Uv @ np.diag(wv**-0.5) @ Uv.T
            e.append(np.linalg.norm(Phih - Phi))
        errs.append(np.mean(e))
    errs = np.array(errs)
    slope = np.polyfit(np.log(ms), np.log(errs), 1)[0]
    return {"exp2_slope_err_vs_m": float(slope), "exp2_err_m50": float(errs[0]), "exp2_err_m12800": float(errs[-1])}


def kl_gauss(m0, S0, m1, S1):
    d = len(m0)
    S1i = np.linalg.inv(S1)
    dm = m1 - m0
    return 0.5 * (np.trace(S1i @ S0) + dm @ S1i @ dm - d + np.log(np.linalg.det(S1) / np.linalg.det(S0)))


def exp3():
    lam = np.array([2.0, 0.25])
    mu = np.array([1.0, -1.0])
    Sig = np.diag(lam)
    T = 101
    grid = np.linspace(0, 1, T)
    N = 2
    eta = 0.05
    Phis, Vmhs = [], []
    for t in grid:
        V = t**2 * Sig + (1 - t) ** 2 * np.eye(2)
        C = t * Sig - (1 - t) * np.eye(2)
        w, U = np.linalg.eigh(V)
        Vmhs.append(U @ np.diag(w**-0.5) @ U.T)
        Phis.append(C @ Vmhs[-1])
    Phis, Vmhs = np.array(Phis), np.array(Vmhs)
    W1 = rng.normal(0, 0.3, size=(T, 2, 2))
    W2 = rng.normal(0, 0.3, size=(T, 2, 2))
    checkpoints = [0, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480]
    rows = []

    def push(Bs):
        A = np.einsum("tij,tjk->tik", Bs, Vmhs)
        steps = 4000
        h = 1 / steps
        m = np.zeros(2)
        S = np.eye(2)

        def A_at(s):
            x = s * (T - 1)
            i = min(int(x), T - 2)
            f = x - i
            return (1 - f) * A[i] + f * A[i + 1]

        def f(s, m, S):
            a = A_at(s)
            b = mu - a @ (s * mu)
            return a @ m + b, a @ S + S @ a.T

        for n in range(steps):
            s = n * h
            k1 = f(s, m, S)
            k2 = f(s + h / 2, m + h / 2 * k1[0], S + h / 2 * k1[1])
            k3 = f(s + h / 2, m + h / 2 * k2[0], S + h / 2 * k2[1])
            k4 = f(s + h, m + h * k3[0], S + h * k3[1])
            m = m + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            S = S + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return m, S

    m_ex, S_ex = push(Phis)
    floor = kl_gauss(mu, Sig, m_ex, S_ex)
    for k in range(checkpoints[-1] + 1):
        if k in checkpoints:
            B = np.einsum("tij,tjk->tik", W2, W1)
            vel = float(np.mean(np.sum((B - Phis) ** 2, axis=(1, 2))))
            m1, S1 = push(B)
            rows.append({"iter": k, "velocity_excess": vel, "kl": float(kl_gauss(mu, Sig, m1, S1))})
        R = np.einsum("tij,tjk->tik", W2, W1) - Phis
        g2 = np.einsum("tij,tkj->tik", R, W1)
        g1 = np.einsum("tji,tjk->tik", W2, R)
        W2 -= eta * g2
        W1 -= eta * g1
    v = np.array([r["velocity_excess"] for r in rows])
    kl = np.array([r["kl"] for r in rows])
    sel = (v < 1e-1) & (kl > 10 * max(floor, 1e-14))
    slope = float(np.polyfit(np.log(v[sel]), np.log(kl[sel]), 1)[0]) if sel.sum() >= 3 else None
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    it = np.array([max(r["iter"], 1) for r in rows])
    ax[0].loglog(it, v, "o-", label="integrated velocity excess")
    ax[0].loglog(it, kl, "s-", label=r"KL$(p_1\,\|\,\hat q_1)$")
    ax[0].set_xlabel("GD iteration")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title(r"Depth 2, $\Sigma=\mathrm{diag}(2,\,0.25)$, 101 times")
    ax[1].loglog(v, kl, "o")
    xs = np.logspace(np.log10(v.min()), np.log10(v.max()), 20)
    ax[1].loglog(xs, kl[sel][0] * (xs / v[sel][0]) ** 0.5, "k--", lw=0.8, label=r"slope 1/2 (general bound)")
    ax[1].loglog(xs, kl[sel][0] * (xs / v[sel][0]) ** 1.0, "k:", lw=0.8, label="slope 1")
    ax[1].set_xlabel("integrated velocity excess")
    ax[1].set_ylabel("KL")
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].set_title("Distribution error vs velocity error")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_endtoend.pdf")
    return {"exp3_rows": rows, "exp3_kl_floor_exact_field": float(floor), "exp3_slope_logKL_vs_logvel": slope}


if __name__ == "__main__":
    out = {}
    out.update(exp1())
    out.update(exp2())
    out.update(exp3())
    (OUT / "pilot_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "exp3_rows"}, indent=1))
    for r in out["exp3_rows"]:
        print(r)
