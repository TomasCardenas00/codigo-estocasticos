import sys
from math import comb, gcd
import numpy as np

TOL = 1e-15


def matriz_transicion(N):
    """1. P_ij = C(2i,j) C(2N-2i,N-j) / C(2N,N), i,j = 0..N."""
    P = np.zeros((N + 1, N + 1))
    for i in range(N + 1):
        for j in range(N + 1):
            P[i, j] = comb(2 * i, j) * comb(2 * N - 2 * i, N - j) / comb(2 * N, N)
    return P


def clases_comunicacion(P):
    """2. Clases de comunicacion (cierre transitivo de Warshall)."""
    n = len(P)
    R = (P > TOL) | np.eye(n, dtype=bool)
    for k in range(n):
        R = R | (R[:, [k]] & R[[k], :])
    comm = R & R.T
    clases, vistos = [], set()
    for i in range(n):
        if i not in vistos:
            c = [j for j in range(n) if comm[i, j]]
            clases.append(c)
            vistos.update(c)
    return clases


def salidas_clase(P):
    n, res = len(P), []
    for c in clases_comunicacion(P):
        fuera = [j for j in range(n) if j not in c]
        det = [(i, j, float(P[i, j])) for i in c for j in fuera if P[i, j] > TOL]
        suma = float(P[np.ix_(c, fuera)].sum()) if fuera else 0.0
        res.append({"clase": c, "suma": suma, "det": det})
    return res


def clasificar_estados(P):
    """3. Clase cerrada -> recurrente positivo (cadena finita); si no, transitorio."""
    tipo = {}
    for s in salidas_clase(P):
        cerrada = s["suma"] < TOL
        for i in s["clase"]:
            tipo[i] = "recurrente positivo" if cerrada else "transitorio"
    return tipo


def periodo_clase_detalle(P, c):
    """BFS por niveles; devuelve (d, niveles, aristas [u, v, nivel[u]+1-nivel[v], mcd acumulado])."""
    cs = set(c)
    s = c[0]
    nivel, cola, g, aristas = {s: 0}, [s], 0, []
    while cola:
        u = cola.pop(0)
        for v in np.nonzero(P[u] > TOL)[0]:
            v = int(v)
            if v in cs:
                if v not in nivel:
                    nivel[v] = nivel[u] + 1
                    cola.append(v)
                else:
                    dif = nivel[u] + 1 - nivel[v]
                    g = gcd(g, dif)
                    aristas.append((u, v, dif, g))
    return g, nivel, aristas


def periodo_clase(P, c):
    """d = mcd de (nivel[u] + 1 - nivel[v]) sobre las aristas u->v dentro de la clase."""
    return periodo_clase_detalle(P, list(c))[0]


def periodos(P):
    """4. Periodo de cada estado."""
    per = {}
    for c in clases_comunicacion(P):
        d = periodo_clase(P, c)
        for i in c:
            per[i] = d
    return per


def absorcion(P):
    """5. F = (I-Q)^-1, tiempos medios t = F 1, probabilidades B = F R."""
    n = len(P)
    ab = [i for i in range(n) if abs(P[i, i] - 1) < 1e-12]
    tr = [i for i in range(n) if i not in ab]
    Q, R = P[np.ix_(tr, tr)], P[np.ix_(tr, ab)]
    F = np.linalg.inv(np.eye(len(tr)) - Q)
    return tr, ab, F, F.sum(axis=1), F @ R


def matriz_limite(P):
    """lim P^n: cada fila es una distribucion estacionaria (mezcla de delta_0 y delta_N)."""
    tr, ab, F, t, B = absorcion(P)
    L = np.zeros_like(P)
    for a in ab:
        L[a, a] = 1
    for k, i in enumerate(tr):
        for m, a in enumerate(ab):
            L[i, a] = B[k, m]
    return L


def distribucion_Xn(P, mu0, n):
    """Distribucion de X_n: mu0 P^n."""
    return mu0 @ np.linalg.matrix_power(P, n)


def num(v):
    if abs(v) < 5e-5:
        return "0"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def calculo_P(P, filas=None):
    N = len(P) - 1
    den = comb(2 * N, N)
    filas = range(N + 1) if filas is None else filas
    ls = [f"Denominador comun: C({2 * N},{N}) = {den}"]
    for i in filas:
        ls.append(f"Fila {i}:")
        for j in range(N + 1):
            a, b = comb(2 * i, j), comb(2 * N - 2 * i, N - j)
            ls.append(f"  P[{i},{j}] = C({2 * i},{j})*C({2 * N - 2 * i},{N - j}) / C({2 * N},{N})"
                      f" = {a}*{b} / {den} = {a * b} / {den} = {num(P[i, j])}")
        ls.append(f"  suma fila {i} = {' + '.join(num(v) for v in P[i])} = {num(P[i].sum())}")
    return ls


def calculo_clasificacion(P):
    ls = []
    for s in salidas_clase(P):
        c = s["clase"]
        if s["suma"] < TOL:
            ls.append(f"C = {c}: suma de salida = 0 -> cerrada -> recurrente positivo")
            for i in c:
                ls.append(f"  P[{i},{i}] = {num(P[i, i])} -> tiempo medio de recurrencia m_{i} = 1/pi_{i} = 1")
        else:
            nombres = " + ".join(f"P[{i},{j}]" for i, j, _ in s["det"])
            valores = " + ".join(num(p) for _, _, p in s["det"])
            ls.append(f"C = {c}: suma de salida = {nombres}")
            ls.append(f"  = {valores} = {num(s['suma'])} > 0 -> abierta -> transitorio (m = inf)")
    return ls


def calculo_periodos(P):
    ls = []
    for c in clases_comunicacion(P):
        d, nivel, aristas = periodo_clase_detalle(P, c)
        ls.append(f"Clase {c}: niveles " + ", ".join(f"nivel({k}) = {v}" for k, v in nivel.items()))
        for u, v, dif, g in aristas:
            ls.append(f"  {u} -> {v}: {nivel[u]} + 1 - {nivel[v]} = {dif};  g = {g}")
        ls.append(f"  d = {d}")
    return ls


def calculo_absorcion(P):
    fmt = lambda A: np.array2string(np.asarray(A), precision=4, suppress_small=True, max_line_width=110)
    N = len(P) - 1
    tr, ab, F, t, B = absorcion(P)
    Q, R = P[np.ix_(tr, tr)], P[np.ix_(tr, ab)]
    IQ = np.eye(len(tr)) - Q
    ls = [f"Q = P[transitorios, transitorios]:", fmt(Q),
          "I - Q:", fmt(IQ),
          f"F = (I - Q)^-1; comprobacion (I - Q) F = I: {np.allclose(IQ @ F, np.eye(len(tr)))}",
          "t_i = suma de la fila i de F:"]
    for k, i in enumerate(tr):
        ls.append(f"  t[{i}] = {' + '.join(num(v) for v in F[k])} = {num(t[k])}")
    ls += ["R = P[transitorios, absorbentes]:", fmt(R),
           "B[i,a] = sum_j F[i,j] R[j,a]  (solo terminos con R != 0):"]
    for k, i in enumerate(tr):
        for m, a in enumerate(ab):
            terms = [f"{num(F[k, l])}*{num(R[l, m])}" for l in range(len(tr)) if R[l, m] > TOL]
            ls.append(f"  B[{i}->{a}] = {' + '.join(terms) or '0'} = {num(B[k, m])}")
    ls.append("Comparacion con i/N:")
    for k, i in enumerate(tr):
        ls.append(f"  B[{i}->{N}] = {num(B[k, -1])}   vs   {i}/{N} = {num(i / N)}")
    return ls


def calculo_limite(P):
    tr, ab, F, t, B = absorcion(P)
    ls = ["Los transitorios se abandonan con probabilidad 1: sus columnas valen 0 en el limite."]
    for i in range(len(P)):
        if i in ab:
            ls.append(f"  fila {i}: P[{i},{i}] = 1 -> L[{i},{i}] = 1, resto 0")
        else:
            k = tr.index(i)
            partes = ", ".join(f"L[{i},{a}] = B[{i}->{a}] = {num(B[k, m])}" for m, a in enumerate(ab))
            ls.append(f"  fila {i}: {partes}, resto 0")
    return ls


def calculo_distribucion(P, x0, ns=(1, 2, 5, 10, 50)):
    n1 = len(P)
    mu0 = np.zeros(n1)
    mu0[x0] = 1
    mu1 = distribucion_Xn(P, mu0, 1)
    mu2 = distribucion_Xn(P, mu0, 2)
    vec = lambda v: "(" + ", ".join(num(x) for x in v) + ")"
    ls = [f"mu_0 = e_{x0} = {vec(mu0)}",
          f"mu_1 = mu_0 P = fila {x0} de P = {vec(mu1)}",
          "mu_2(j) = sum_k mu_1(k) P[k,j]:"]
    for j in range(n1):
        terms = [f"{num(mu1[k])}*{num(P[k, j])}" for k in range(n1) if mu1[k] > TOL and P[k, j] > TOL]
        ls.append(f"  mu_2({j}) = {' + '.join(terms) or '0'} = {num(mu2[j])}")
    ls.append(f"n = 5, 10, 50: fila {x0} de P^n (np.linalg.matrix_power). Comprobacion: cada mu_n suma 1")
    for n in ns:
        v = distribucion_Xn(P, mu0, n)
        ls.append(f"  n = {n}: {' + '.join(num(x) for x in v)} = {num(v.sum())}")
    return ls


def grafo_transicion(P, archivo="grafo_transicion.png", mostrar=True):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    from matplotlib.path import Path

    N = len(P) - 1
    tipo = clasificar_estados(P)
    clases = clases_comunicacion(P)
    r = 0.22
    alto = lambda span: 0.25 + 0.17 * np.sqrt(span)
    sx, sy = r * np.sin(np.radians(40)), r * np.cos(np.radians(40))
    etiquetas = N <= 6
    colores = {True: ("#e3f4ea", "#1d7a46"), False: ("#fdf1dc", "#9a5b00")}
    rec = lambda i: tipo[i].startswith("rec")
    arista = "#5b6b8c"

    spans = [abs(j - i) for i in range(N + 1) for j in range(N + 1) if P[i, j] > TOL and i != j]
    arriba = max([0.85] + [sy + alto(s) + 0.12 for s in spans])
    alto_abajo = max([0.4] + [sy + alto(s) + 0.12 for s in spans])
    ancho = max(7, 1.6 * (N + 1))
    fig, ax = plt.subplots(figsize=(ancho, ancho * (arriba + alto_abajo + 1.1) / (N + 1.4) + 0.8))
    ax.set_aspect("equal")
    ax.axis("off")

    for k, c in enumerate(clases):
        _, borde = colores[rec(c[0])]
        x0, x1 = min(c) - r - 0.12, max(c) + r + 0.12
        ax.add_patch(FancyBboxPatch((x0, -r - 0.12), x1 - x0, 2 * r + 0.24, boxstyle="round,pad=0,rounding_size=0.12",
                                    fill=False, ec=borde, ls="--", lw=1, alpha=0.7))
        ax.text((x0 + x1) / 2, -alto_abajo - 0.05, f"Clase {k + 1} · {'cerrada' if rec(c[0]) else 'abierta'}",
                ha="center", va="top", fontsize=10, color=borde, fontweight="bold")

    halo = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
    for i in range(N + 1):
        for j in range(N + 1):
            p = P[i, j]
            if p <= TOL:
                continue
            estilo = dict(arrowstyle="-|>", mutation_scale=12, color=arista,
                          lw=0.8 + 3 * p, alpha=0.35 + 0.65 * p, zorder=2)
            if i == j:
                camino = Path([(i - 0.1, r * 0.95), (i - 0.32, 0.75), (i + 0.32, 0.75), (i + 0.1, r * 0.95)],
                              [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
                ax.add_patch(FancyArrowPatch(path=camino, **estilo))
                lx, ly = i, 0.68
            else:
                s = 1 if j > i else -1
                a = (i + s * sx, s * sy)
                b = (j - s * sx, s * sy)
                h = alto(abs(j - i))
                rad = -2 * h / abs(b[0] - a[0])
                ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}",
                                             shrinkA=0, shrinkB=0, **estilo))
                lx, ly = (a[0] + b[0]) / 2, s * (sy + h)
            if etiquetas:
                ax.text(lx, ly, num(p), ha="center", va="center", fontsize=9, bbox=halo, zorder=4)

    for i in range(N + 1):
        relleno, borde = colores[rec(i)]
        ax.add_patch(Circle((i, 0), r, fc=relleno, ec=borde, lw=2, zorder=5))
        ax.text(i, 0, str(i), ha="center", va="center", fontsize=12, fontweight="bold", color=borde, zorder=6)

    ax.set_xlim(-0.7, N + 0.7)
    ax.set_ylim(-alto_abajo - 0.35, arriba)
    ax.set_title(f"Grafo de transicion de estados (N = {N})", fontsize=12)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=10, mfc=colores[True][0], mec=colores[True][1], mew=2,
                              label="recurrente positivo (clase cerrada)"),
                       Line2D([], [], marker="o", ls="", ms=10, mfc=colores[False][0], mec=colores[False][1], mew=2,
                              label="transitorio (clase abierta)")],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    if mostrar:
        plt.show()
    plt.close(fig)
    return archivo


def main(N, mostrar_grafo=True, x0=None):
    fmt = lambda A: np.array2string(np.asarray(A), precision=4, suppress_small=True, max_line_width=110)
    calc = lambda ls: print("  Calculo:\n" + "\n".join("    " + l for line in ls for l in line.split("\n")) + "\n")
    P = matriz_transicion(N)
    if x0 is None:
        x0 = max(1, N // 2)
    if not 0 <= x0 <= N:
        raise ValueError(f"X_0 debe estar entre 0 y {N}")

    print(f"Matriz de transicion P (N = {N}):\n{fmt(P)}\n")
    calc(calculo_P(P, None if N <= 6 else [1, x0]))

    print("Clases de comunicacion:", clases_comunicacion(P))
    print("Clasificacion:", clasificar_estados(P))
    calc(calculo_clasificacion(P))

    print("Periodos:", periodos(P))
    calc(calculo_periodos(P))

    tr, ab, F, t, B = absorcion(P)
    print("Transitorios:", tr, " Absorbentes:", ab)
    print("Tiempo medio de recurrencia de los absorbentes:", {a: 1.0 for a in ab})
    print("Matriz fundamental F:\n" + fmt(F))
    print("Tiempo medio de absorcion t = F*1:", {i: round(float(v), 4) for i, v in zip(tr, t)})
    print("Prob. de absorcion B = F*R (columnas = estados", ab, "):\n" + fmt(B))
    print("Comprobacion B[:, N] = i/N:", np.allclose(B[:, -1], np.array(tr) / N))
    calc(calculo_absorcion(P))

    print("lim P^n:\n" + fmt(matriz_limite(P)))
    calc(calculo_limite(P))

    mu0 = np.zeros(N + 1)
    mu0[x0] = 1
    print(f"Distribucion de X_n con X_0 = {x0}:")
    for n in (1, 2, 5, 10, 50):
        print(f"  n={n:>2}:", fmt(distribucion_Xn(P, mu0, n)))
    calc(calculo_distribucion(P, x0))

    archivo = grafo_transicion(P, mostrar=mostrar_grafo)
    print(f"Grafo de transicion guardado en {archivo}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    x0 = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--x0=")), None)
    main(int(args[0]) if args else 4, mostrar_grafo="--sin-ventana" not in sys.argv, x0=x0)
