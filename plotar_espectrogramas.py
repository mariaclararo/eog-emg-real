"""Génère les figures de spectrogrammes pour montrer la base de données au professeur.

Usage (depuis le dossier du projet) :
    python plotar_espectrogramas.py                      # dernière gravure de dados/ + base.npz
    python plotar_espectrogramas.py --gravacao dados/teste_s2_XXXX.npz --base base.npz

Produit deux images dans figuras/ :
  - espectrogramas_base.png    : un exemple et la moyenne de chaque classe (ce que la CNN reçoit)
  - espectrograma_gravacao.png : la gravure entière + un zoom sur les gestes, avec la bande du scénario
Nécessite matplotlib (pip install matplotlib).
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from scipy.signal import spectrogram

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (pour lire les dérivations de l'Enobio)

# Mêmes paramètres que ml/features.py : tranches de 64 échantillons (128 ms), recouvrement 48, jusqu'à 125 Hz
FS, NPERSEG, NOVERLAP, F_MAX = 500, 64, 48, 125
COR = {"repouso": "#cfd4da", "olhar": "#8a94a0", "dentes": "#c0392b", "boca": "#2471a3", "sobrancelha": "#1e8449"}


def figura_base(caminho_base, saida):
    """Un exemple (fenêtre du milieu de la classe) et la moyenne des fenêtres, pour chaque classe."""
    z = np.load(caminho_base, allow_pickle=True)
    X, y, classes = z["X"], z["y"], [str(c) for c in z["classes"]]
    tempos = (NPERSEG // 2 + (NPERSEG - NOVERLAP) * np.arange(X.shape[3])) / FS
    colunas = [(0, "Par horizontal (yeux)"), (1, "Par vertical (œil)")]   # voies 2 et 3 = copies en « 5pads »
    lims = {c: (np.percentile(X[:, c], 2), np.percentile(X[:, c], 98)) for c, _ in colunas}

    fig, axes = plt.subplots(len(classes), 4, figsize=(11, 2.2 * len(classes)), sharex=True, sharey=True)
    for r, cl in enumerate(classes):
        idx = np.where(y == r)[0]
        if len(idx) == 0:
            continue
        ex = idx[len(idx) // 2]            # fenêtre du milieu : on ne choisit pas la plus jolie
        for k, (c, tit) in enumerate(colunas):
            for j, (img, lab) in enumerate([(X[ex, c], "exemple"), (X[idx, c].mean(axis=0), "moyenne")]):
                ax = axes[r, 2 * k + j]
                im = ax.imshow(img, origin="lower", aspect="auto", cmap="Blues", vmin=lims[c][0], vmax=lims[c][1],
                               extent=[tempos[0] - .016, tempos[-1] + .016, -3.9, F_MAX + 3.9])
                if r == 0:
                    ax.set_title(f"{tit}\n{lab}", fontsize=9)
                if 2 * k + j == 0:
                    ax.set_ylabel(f"{cl}\n(n = {len(idx)})\nFréquence (Hz)", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Temps dans la fenêtre (s)", fontsize=9)
    for ax in axes.ravel():
        ax.tick_params(labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cb.set_label("log10 de la puissance (plus foncé = plus d'énergie)", fontsize=9)
    fig.suptitle(f"Spectrogrammes de la base ({Path(caminho_base).name}) : une ligne par classe", fontsize=11)
    fig.savefig(saida, dpi=130, bbox_inches="tight")
    plt.close(fig)


def figura_gravacao(caminho, saida):
    """Spectrogramme de la gravure entière (haut) et zoom de 40 s sur les gestes (bas)."""
    z = np.load(caminho, allow_pickle=True)
    eeg, t0 = z["eeg"].astype(float), float(z["t_inicio"])
    d = config.ENOBIO["derivations"]
    sig = {"Par horizontal": eeg[:, d["heog"][0]] - eeg[:, d["heog"][1]],
           "Par vertical": eeg[:, d["veog"][0]] - eeg[:, d["veog"][1]]}
    nomes, a, b = [str(n) for n in z["fase_nomes"]], z["fase_t0"] - t0, z["fase_t1"] - t0

    S = {}
    for k, v in sig.items():
        f, t, s = spectrogram(v - v.mean(), fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP)
        m = f <= F_MAX
        S[k] = (f[m], t, 10 * np.log10(s[m] + 1e-12))
    vals = np.concatenate([S[k][2].ravel() for k in S])
    vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 99)
    gestos = [i for i, n in enumerate(nomes) if n in ("dentes", "boca", "sobrancelha")]
    z0 = max(float(a[gestos[0]]) - 2, 0) if gestos else 0.0

    fig = plt.figure(figsize=(12, 10))
    gs = GridSpec(7, 2, height_ratios=[0.35, 2, 2, 0.9, 0.35, 2, 2], hspace=0.35, wspace=0.05, width_ratios=[1, 0.02])

    def bloco(r0, xlim, titulo):
        axs = fig.add_subplot(gs[r0, 0])
        axs.set_xlim(*xlim)
        axs.set_ylim(0, 1)
        axs.axis("off")
        axs.set_title(titulo, fontsize=10, loc="left")
        for n, s0, s1 in zip(nomes, a, b):                       # bande colorée = ce que le scénario demandait
            if s1 >= xlim[0] and s0 <= xlim[1]:
                axs.add_patch(plt.Rectangle((s0, 0), s1 - s0, 1, color=COR.get(n, "#cccccc"), lw=0))
        eixos = []
        for k, r in zip(S, (r0 + 1, r0 + 2)):
            ax = fig.add_subplot(gs[r, 0], sharex=axs)
            f, t, db = S[k]
            im = ax.pcolormesh(t, f, db, cmap="Blues", vmin=vmin, vmax=vmax, shading="auto")
            ax.set_ylabel(k + "\nFréquence (Hz)", fontsize=8)
            ax.tick_params(labelsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
            eixos.append(ax)
        eixos[-1].set_xlabel("Temps (s)", fontsize=9)
        eixos[0].tick_params(labelbottom=False)
        return im

    im = bloco(0, (0, float(z["eeg_t"][-1] - t0)), "Gravure entière")
    bloco(4, (z0, z0 + 40), "Zoom de 40 s sur les gestes")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1:3, 1]))
    cb.set_label("Puissance (dB)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.legend(handles=[Patch(color=c, label=n) for n, c in COR.items()], loc="lower center", ncol=5, fontsize=9,
               frameon=False, title="Phase du scénario (bande colorée en haut de chaque bloc)", title_fontsize=9)
    fig.suptitle(f"Spectrogramme de la gravure {Path(caminho).name} (EEG 500 Hz, 0 à 125 Hz)", fontsize=11, y=0.93)
    fig.savefig(saida, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="base.npz", help="base produite par montar_base.py")
    ap.add_argument("--gravacao", help="fichier dados/*.npz (par défaut : le plus récent)")
    ap.add_argument("--saida", default="figuras", help="dossier des images")
    args = ap.parse_args()
    os.makedirs(args.saida, exist_ok=True)

    if os.path.exists(args.base):
        figura_base(args.base, os.path.join(args.saida, "espectrogramas_base.png"))
        print("OK :", os.path.join(args.saida, "espectrogramas_base.png"))
    else:
        print(f"{args.base} introuvable : lancer montar_base.py d'abord (figure de la base ignorée)")

    grav = args.gravacao or max(glob.glob("dados/*.npz"), key=os.path.getmtime, default=None)
    if grav:
        figura_gravacao(grav, os.path.join(args.saida, "espectrograma_gravacao.png"))
        print("OK :", os.path.join(args.saida, "espectrograma_gravacao.png"))
    else:
        print("Aucune gravure dans dados/ : lancer gravar_sync.py d'abord")


if __name__ == "__main__":
    main()
