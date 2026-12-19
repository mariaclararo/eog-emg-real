"""Conversion d'une fenêtre de signal brut en spectrogrammes (une image par voie), entrée du CNN."""

import numpy as np
from scipy.signal import spectrogram

FS = 500        # fréquence d'échantillonnage de l'Enobio (config.RATE)
NPERSEG = 64    # taille de chaque tranche analysée (128 ms)
NOVERLAP = 48   # recouvrement entre tranches (pas = 16 échantillons)
F_MAX = 125     # l'Enobio ne dépasse pas 125 Hz de bande passante


def para_espectrograma(janela):
    """janela : tableau (n_échantillons, n_voies) en µV -> tableau (n_voies, n_fréquences, n_temps)"""
    janela = np.asarray(janela, dtype=float)
    imagens = []
    for c in range(janela.shape[1]):
        f, t, sxx = spectrogram(janela[:, c], fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP)
        sxx = sxx[f <= F_MAX]                      # coupe au-dessus de 125 Hz
        imagens.append(np.log10(sxx + 1e-12))      # échelle logarithmique
    return np.stack(imagens)


if __name__ == "__main__":
    # Auto-test : deux sinusoïdes connues doivent donner un pic à la bonne fréquence
    t = np.arange(250) / FS
    janela = np.column_stack([
        np.sin(2 * np.pi * 50 * t),     # voie 0 : sinusoïde à 50 Hz
        np.sin(2 * np.pi * 100 * t),    # voie 1 : sinusoïde à 100 Hz
        np.zeros(250),                  # voie 2 : silence
        np.random.default_rng(0).normal(0, 1, 250),  # voie 3 : bruit
    ])
    img = para_espectrograma(janela)
    print("forme :", img.shape)
    f = np.fft.rfftfreq(NPERSEG, 1 / FS)
    f = f[f <= F_MAX]
    for c in range(2):
        pico = f[np.argmax(img[c].mean(axis=1))]
        print(f"voie {c} : pic à {pico:.1f} Hz")
    print("contient NaN/inf :", not np.isfinite(img).all())
