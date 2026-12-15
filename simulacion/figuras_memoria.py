"""Figuras para la memoria a partir de los datos exportados por FreeFem.

Uso:
  python figuras_memoria.py serie TAG [TAG2 ...]        evolucion temporal
  python figuras_memoria.py campo TAG TIEMPO [TMAX]     T + velocidad a un tiempo
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

DAT = "datos"
FIG = "../figuras"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


def leer_msh(path):
    tok = open(path).read().split()
    nv, nt = int(tok[0]), int(tok[1])
    a = np.array(tok[3:3 + 3 * nv], float).reshape(nv, 3)
    t = np.array(tok[3 + 3 * nv:3 + 3 * nv + 4 * nt], int).reshape(nt, 4)
    return a[:, 0], a[:, 1], t[:, :3] - 1, t[:, 3]


def leer_arrays(path):
    """Ficheros con uno o varios real[] de FreeFem (n seguido de valores)."""
    tok = open(path).read().split()
    out, i = [], 0
    while i < len(tok):
        n = int(tok[i]); out.append(np.array(tok[i + 1:i + 1 + n], float)); i += 1 + n
    return out


NOMBRES = {"d0": "Original", "A": "A: pad", "B": "B: pad + cobre",
           "C": "C: B + patas 5 mm", "D": "D: B + soporte 20 mm",
           "real": "Original (tiempo real)", "d0fina": "Original (malla fina)"}


def suaviza(y, n=15):
    if len(y) <= n:
        return y
    yp = np.pad(y, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(yp, np.ones(n) / n, mode="valid")


def serie(tags):
    cols = ("t ts dt TSmax TSmed TAmax TbMed TbMax TtMed TtMax Umax CFL "
            "Pin Prad Pconv dEdt dTdt Psup").split()
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for i, tag in enumerate(tags):
        c = f"C{i}"
        d = np.loadtxt(f"serie_{tag}.txt")
        D = {k: d[:, j] for j, k in enumerate(cols) if j < d.shape[1]}
        tr = D["ts"] / 60
        nom = NOMBRES.get(tag, tag)
        ax[0, 0].plot(tr, D["TSmax"], c, label=nom)
        ax[0, 1].plot(tr, D["TbMax"], c, label=f"{nom}: base")
        ax[0, 1].plot(tr, D["TtMax"], c, ls="--", label=f"{nom}: teclado")
        ax[1, 0].plot(tr, D["Prad"], c, label=f"{nom}: radiacion")
        if "Psup" in D:
            ax[1, 0].plot(tr, suaviza(D["Psup"]), c, ls="--", label=f"{nom}: conveccion")
        ax[1, 1].plot(tr, D["Umax"], c, lw=0.8, label=nom)
    ax[0, 0].set_ylabel("T maxima del SoC [°C]")
    ax[0, 1].set_ylabel("T maxima de la carcasa [°C]")
    ax[1, 0].set_ylabel("Calor evacuado [W]")
    ax[1, 1].set_ylabel("|u| maxima del aire [m/s]")
    for a in ax.flat:
        a.set_xlabel("tiempo real equivalente [min]"); a.grid(alpha=.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/serie_{'_'.join(tags)}.png"); plt.close(fig)


def campo(tag, tiempo, tmax=None):
    x, y, tri, _ = leer_msh(f"{DAT}/Th_{tag}.msh")
    xf, yf, trif, _ = leer_msh(f"{DAT}/Thf_{tag}.msh")
    T = leer_arrays(f"{DAT}/T_{tag}_t{tiempo}.txt")[0]
    u, v = leer_arrays(f"{DAT}/U_{tag}_t{tiempo}.txt")
    mm = 1e3
    Tg = mtri.Triangulation(x * mm, y * mm, tri)
    Tfg = mtri.Triangulation(xf * mm, yf * mm, trif)
    vmax = tmax or T.max()
    # (a) dominio cercano: temperatura + lineas de corriente
    fig, ax = plt.subplots(figsize=(10, 6))
    cs = ax.tricontourf(Tg, T, levels=np.linspace(26, vmax, 41), cmap="inferno", extend="both")
    xi, yi = np.meshgrid(np.linspace(-100, 315, 300), np.linspace(0.5, 250, 200))
    interp_u = mtri.LinearTriInterpolator(Tfg, u)(xi, yi)
    interp_v = mtri.LinearTriInterpolator(Tfg, v)(xi, yi)
    sp = np.hypot(interp_u, interp_v)
    ax.streamplot(xi, yi, interp_u.filled(0), interp_v.filled(0), color="w",
                  density=1.4, linewidth=0.5 + 2 * sp.filled(0) / max(sp.max(), 1e-12),
                  arrowsize=0.6)
    ax.set_xlim(-100, 315); ax.set_ylim(0, 250); ax.set_aspect("equal")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title(f"Temperatura y lineas de corriente, t = {tiempo} s (umax = {np.hypot(u, v).max():.3f} m/s)")
    fig.colorbar(cs, ax=ax, label="T [°C]", shrink=0.7)
    fig.savefig(f"{FIG}/campo_{tag}_t{tiempo}.png"); plt.close(fig)
    # (b) interior del portatil (escala vertical exagerada x5)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    cs = ax.tricontourf(Tg, T, levels=np.linspace(26, vmax, 41), cmap="inferno", extend="both")
    ax.set_xlim(-5, 220); ax.set_ylim(0, 14); ax.set_aspect(5)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm] (escala x5)")
    ax.set_title(f"Temperatura en el portatil, t = {tiempo} s")
    fig.colorbar(cs, ax=ax, label="T [°C]")
    fig.savefig(f"{FIG}/portatil_{tag}_t{tiempo}.png"); plt.close(fig)
    # (c) detalle de la zona del SoC (escala vertical x4)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    cs = ax.tricontourf(Tg, T, levels=np.linspace(26, vmax, 41), cmap="inferno", extend="both")
    ax.triplot(Tg, lw=0.05, color="w", alpha=0.3)
    ax.set_xlim(115, 210); ax.set_ylim(0, 7); ax.set_aspect(4)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm] (escala x4)")
    ax.set_title(f"Detalle SoC - pasta - escudo - tapa inferior, t = {tiempo} s")
    fig.colorbar(cs, ax=ax, label="T [°C]")
    fig.savefig(f"{FIG}/soc_{tag}_t{tiempo}.png"); plt.close(fig)


def malla(tag):
    x, y, tri, reg = leer_msh(f"{DAT}/Th_{tag}.msh")
    ids = [int(v) for v in open("regiones.txt").read().split()]
    nombres = ["Aire exterior", "Chasis Al", "Aire interior", "Bateria", "Trackpad",
               "Placa base", "SoC M2", "Pasta termica", "Escudo + grafito", "Zona del pad"]
    colores = ["#dbeafe", "#9ca3af", "#f1f5f9", "#86efac", "#c4b5fd", "#15803d",
               "#ef4444", "#facc15", "#f97316", "#38bdf8"]
    mm = 1e3
    g = mtri.Triangulation(x * mm, y * mm, tri)
    cidx = np.zeros(len(tri), int)
    for k, r in enumerate(ids):
        cidx[reg == r] = k
    cmap = matplotlib.colors.ListedColormap(colores)
    vistas = [("portatil", (-5, 220), (0, 13.5), 8, (12, 3.2)),
              ("soc", (120, 205), (0, 6.5), 4, (12, 3.5)),
              ("pasta", (150, 160), (2.6, 4.6), 1, (8, 3.5))]
    for nom, xl, yl, asp, fs in vistas:
        fig, ax = plt.subplots(figsize=fs)
        ax.tripcolor(g, facecolors=cidx, cmap=cmap, vmin=-.5, vmax=len(ids) - .5,
                     edgecolors="k", linewidth=0.08 if nom == "portatil" else 0.25)
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect(asp)
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]" + (f" (escala x{asp})" if asp > 1 else ""))
        if nom != "pasta":
            h = [matplotlib.patches.Patch(color=c, label=n) for c, n in zip(colores, nombres)]
            ax.legend(handles=h, fontsize=7, ncol=5, loc="upper center",
                      bbox_to_anchor=(0.5, -0.28))
        fig.savefig(f"{FIG}/malla_{nom}.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.triplot(g, lw=0.15, color="k")
    ax.set_aspect("equal"); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.savefig(f"{FIG}/malla_completa.png"); plt.close(fig)


def validacion():
    """Caso 'real' (capacidad termica real) frente a las medidas del usuario.
    Las lecturas de Stats tienen resolucion de 1 minuto: se representan en el
    centro del minuto con barra de error de +-0.5 min."""
    d = np.loadtxt("serie_real.txt")
    t = d[:, 0] / 60
    tm = np.array([6, 7, 9, 10, 11, 12, 14, 17]) + 0.5   # 18:41 ... 18:52
    Tm = np.array([76, 77, 77, 78, 63, 54, 46, 42])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t, d[:, 3], "C0", label="Modelo: SoC")
    ax[0].plot(t, d[:, 7], "C1", label="Modelo: base (max)")
    ax[0].plot(t, d[:, 9], "C2", label="Modelo: teclado (max)")
    ax[0].errorbar(tm, Tm, xerr=0.5, fmt="ko", ms=4, capsize=2,
                   label="Medida: sensor CPU (Stats)")
    ax[0].axvline(11, color="gray", ls=":", lw=1)
    ax[0].text(11.2, 28, "fin de la carga", fontsize=8, color="gray")
    ax[0].set_xlabel("tiempo desde el inicio de la carga [min]"); ax[0].set_ylabel("T [°C]")
    ax[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.8)); ax[0].grid(alpha=.3)
    i0 = np.argmin(abs(d[:, 0] - 660))
    th = (d[i0:, 3] - 26) / (d[i0, 3] - 26)
    ax[1].plot(t[i0:] - 11, th, "C0", label="Modelo: SoC")
    ax[1].errorbar(tm[4:] - 11, (Tm[4:] - 26) / (Tm[3] - 26), xerr=0.5, fmt="ko",
                   ms=4, capsize=2, label="Medida (normalizada con 78 °C)")
    ax[1].set_xlabel("tiempo tras el fin de la carga [min]")
    ax[1].set_ylabel(r"$(T-T_\infty)/(T_0-T_\infty)$")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3); ax[1].set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(f"{FIG}/validacion_real.png"); plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "validacion":
        validacion()
    elif sys.argv[1] == "malla":
        malla(sys.argv[2])
    elif sys.argv[1] == "serie":
        serie(sys.argv[2:])
    else:
        campo(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else None)
