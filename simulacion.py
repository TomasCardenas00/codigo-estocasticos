"""Simulacion Monte Carlo de la deriva genetica con muestreo hipergeometrico.

X_{n+1} | X_n = i  ~  Hipergeometrica(poblacion 2N, 2i marcadas, N extracciones).
Se contrasta con la teoria de algoritmo.py (F, t, B, mu_0 P^n).
Uso:  python simulacion.py            (genera tabla y figuras fig1..fig5 + resultados.json)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from algoritmo import matriz_transicion, absorcion, distribucion_Xn, grafo_transicion

SEMILLA, REPS = 2026, 100_000
rng = np.random.default_rng(SEMILLA)


def paso(x, N, rng):
    """Una generacion para un vector de estados x (vectorizado)."""
    return rng.hypergeometric(2 * x, 2 * N - 2 * x, N)


def simular(N, x0, reps=REPS, rng=rng, guardar_en=()):
    """Corre `reps` cadenas hasta absorber. Devuelve tiempos tau, estado final y
    la distribucion empirica de X_n para los n en `guardar_en`."""
    x = np.full(reps, x0, dtype=np.int64)
    tau = np.zeros(reps, dtype=np.int64)
    vivo = (x > 0) & (x < N)
    emp, n = {}, 0
    if 0 in guardar_en:
        emp[0] = np.bincount(x, minlength=N + 1) / reps
    while vivo.any():
        n += 1
        x[vivo] = paso(x[vivo], N, rng)
        tau[vivo] = n
        vivo = (x > 0) & (x < N)
        if n in guardar_en:
            emp[n] = np.bincount(x, minlength=N + 1) / reps
    for m in guardar_en:                       # n mayores que el max de tau: todo absorbido
        if m not in emp:
            emp[m] = np.bincount(x, minlength=N + 1) / reps
    return tau, x, emp


def trayectoria(N, x0, rng):
    x, tray = x0, [x0]
    while 0 < x < N:
        x = int(paso(np.array([x]), N, rng)[0])
        tray.append(x)
    return tray


def teoria(N, x0):
    P = matriz_transicion(N)
    tr, ab, F, t, B = absorcion(P)
    k = tr.index(x0)
    return P, float(t[k]), float(B[k, -1])


def tiempo_exacto_mitad(N):
    tr, ab, F, t, B = absorcion(matriz_transicion(N))
    return float(t[tr.index(N // 2)])


if __name__ == "__main__":
    out = {}
    # ---------- Tabla de escenarios ----------
    escenarios = [(4, 2), (4, 1), (10, 5), (10, 2), (20, 10)]
    filas = []
    for N, x0 in escenarios:
        tau, xf, _ = simular(N, x0)
        P, t_teo, b_teo = teoria(N, x0)
        ic = 1.96 * tau.std(ddof=1) / np.sqrt(REPS)
        filas.append(dict(N=N, X0=x0, tau_sim=float(tau.mean()), ic=float(ic), tau_teo=t_teo,
                          fij_sim=float((xf == N).mean()), fij_teo=x0 / N))
        print(f"N={N:>2} X0={x0:>2}  E[tau]={tau.mean():.3f} +- {ic:.3f} (teo {t_teo:.3f})   "
              f"P(fij)={(xf == N).mean():.4f} (teo {x0 / N:.4f})")
    out["tabla"] = filas

    # ---------- Fig 1: grafo (N = 4) ----------
    grafo_transicion(matriz_transicion(4), "fig1_grafo.png", mostrar=False)

    # ---------- Fig 2: distribucion de tau, N=4, X0=2 ----------
    N, x0 = 4, 2
    P = matriz_transicion(N)
    tau, _, _ = simular(N, x0)
    mu0 = np.zeros(N + 1); mu0[x0] = 1
    nmax = 40
    cola = np.array([distribucion_Xn(P, mu0, n)[1:N].sum() for n in range(nmax + 1)])   # P(tau>n)
    pmf = cola[:-1] - cola[1:]                                                          # P(tau=n+1)
    ns = np.arange(1, nmax + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(tau, bins=np.arange(0.5, nmax + 1.5), density=True, color="#9db4d6", label="simulado")
    ax[0].plot(ns, pmf, "o-", ms=3, color="#c0392b", label="exacta")
    ax[0].set(xlim=(0, nmax), xlabel="n", ylabel="P(τ = n)", title="Distribución de τ (N = 4, X₀ = 2)")
    ax[0].legend()
    emp_cola = np.array([(tau > n).mean() for n in range(nmax + 1)])
    ax[1].semilogy(range(nmax + 1), emp_cola, ".", color="#1f4e8c", label="simulado")
    ax[1].semilogy(range(nmax + 1), cola, "-", color="#c0392b", label="exacta")
    ax[1].semilogy(range(nmax + 1), (6 / 7) ** np.arange(nmax + 1) * cola[10] / (6 / 7) ** 10, "--",
                   color="gray", label=r"$\propto (6/7)^n$")
    ax[1].set(xlabel="n", ylabel="P(τ > n)", title="Cola (escala logarítmica)", ylim=(1e-5, 1.5))
    ax[1].legend()
    fig.tight_layout(); fig.savefig("fig2_tau.png", dpi=160); plt.close(fig)
    out["cola_pendiente"] = float(np.exp(np.polyfit(range(15, 36), np.log(cola[15:36]), 1)[0]))

    # ---------- Fig 3: 25 trayectorias, N=20, X0=10 ----------
    N, x0 = 20, 10
    rng_t = np.random.default_rng(SEMILLA + 1)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for _ in range(25):
        tr_ = trayectoria(N, x0, rng_t)
        ax.step(range(len(tr_)), tr_, where="post", lw=1, alpha=0.8)
    ax.axhline(0, color="k", lw=.6); ax.axhline(N, color="k", lw=.6)
    ax.set(xlabel="generación n", ylabel="Xₙ", ylim=(-1, N + 1),
           title="25 trayectorias (N = 20, X₀ = 10)")
    fig.tight_layout(); fig.savefig("fig3_trayectorias.png", dpi=160); plt.close(fig)

    # ---------- Fig 4: distribucion de X_n, N=4, X0=2 ----------
    N, x0 = 4, 2
    ns4 = (1, 2, 5, 10)
    _, _, emp = simular(N, x0, guardar_en=ns4)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for a, n in zip(axs, ns4):
        teo = distribucion_Xn(P, mu0, n)
        a.bar(np.arange(N + 1) - 0.2, teo, 0.4, color="#c0392b", label="teórica")
        a.bar(np.arange(N + 1) + 0.2, emp[n], 0.4, color="#1f4e8c", label="simulada")
        a.set(title=f"n = {n}", xlabel="j", xticks=range(N + 1))
    axs[0].set_ylabel("P(Xₙ = j)"); axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("fig4_Xn.png", dpi=160); plt.close(fig)
    out["Xn_teo"] = {n: distribucion_Xn(P, mu0, n).tolist() for n in (1, 2, 5, 10, 50)}
    out["Xn_sim"] = {n: emp[n].tolist() for n in ns4}
    out["Xn_maxdif"] = {n: float(np.abs(distribucion_Xn(P, mu0, n) - emp[n]).max()) for n in ns4}

    # ---------- Fig 5 + tabla t(N/2) ----------
    Ns = [2, 4, 10, 20, 50, 100, 200]
    tN = {n: tiempo_exacto_mitad(n) for n in Ns}
    out["tN"] = {n: [tN[n], tN[n] / n] for n in Ns}
    grid = list(range(2, 202, 2))
    rat = [tiempo_exacto_mitad(n) / n for n in grid]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(grid, rat, color="#1f4e8c", label="t(N/2) / N exacto")
    ax.axhline(4 * np.log(2), color="#c0392b", ls="--", label="4 ln 2 ≈ 2,773")
    ax.set(xlabel="N", ylabel="t(N/2) / N", title="Tiempo medio de absorción desde N/2")
    ax.legend(); fig.tight_layout(); fig.savefig("fig5_asintotico.png", dpi=160); plt.close(fig)
    for n in Ns:
        print(f"N={n:>3}  t(N/2)={tN[n]:.2f}  t/N={tN[n] / n:.2f}")

    with open("resultados.json", "w") as f:
        json.dump(out, f, indent=1)
