"""Normalisation par session : on retire le niveau de REPOS propre à chaque session.

Pourquoi : d'une session à l'autre, le niveau de repos change beaucoup (enveloppe EMG de 0,5 à 3,4 µV ; niveau de l'EOG de
quelques dizaines à plusieurs milliers de µV), même sans toucher aux électrodes (gel qui sèche, impédance qui change...).
Un réseau qui apprend « tant de µV = dents » se trompe alors dans la session suivante. En ne regardant que l'ÉCART par rapport au
repos de la session, on supprime la plus grande partie de ce décalage.

Ce même fichier sert au notebook d'entraînement (à partir des fenêtres de repos de la base) et à mouse_ia.py (à partir des 10
premières secondes de repos, regard au centre), pour que l'entraînement et l'usage réel fassent exactement la même chose.
Pur NumPy : testable sans PyTorch.
"""

import numpy as np


def stats_repos(X, ENV, NIV):
    """X (n,4,F,T), ENV (n,2), NIV (n,2) : fenêtres de repos d'UNE session -> niveaux de référence."""
    return {"x": np.asarray(X, float).mean(axis=0),
            "env": np.median(np.asarray(ENV, float), axis=0) + 1e-6,
            "niv": np.median(np.asarray(NIV, float), axis=0)}


def normaliser(X, SEQ, ENV, NIV, st):
    """Applique les niveaux de référence st. Renvoie de NOUVEAUX tableaux (les entrées ne sont pas modifiées).
    Spectrogrammes (en log) : on retire le spectre de repos. Enveloppes EMG : on divise par le repos. Niveau de l'EOG : on retire."""
    X2 = (np.asarray(X, float) - st["x"]).astype(np.float32)
    E2 = (np.asarray(ENV, float) / st["env"]).astype(np.float32)
    N2 = (np.asarray(NIV, float) - st["niv"]).astype(np.float32)
    S2 = None
    if SEQ is not None:
        S2 = np.array(SEQ, dtype=np.float32, copy=True)
        S2[..., :2] -= st["niv"].astype(np.float32)
        S2[..., 2:4] /= st["env"].astype(np.float32)
    return X2, S2, E2, N2


def normaliser_base(X, SEQ, ENV, NIV, GROUP, REPOS):
    """Normalise une base entière session par session. REPOS : masque booléen des fenêtres de repos (regard au centre)."""
    X2, E2, N2 = np.empty_like(X, dtype=np.float32), np.empty_like(ENV, dtype=np.float32), np.empty_like(NIV, dtype=np.float32)
    S2 = None if SEQ is None else np.empty_like(SEQ, dtype=np.float32)
    for g in dict.fromkeys(GROUP):
        m = GROUP == g
        r = m & REPOS
        if r.sum() < 10:                      # pas assez de repos : on prend toute la session sans geste
            r = m
        st = stats_repos(X[r], ENV[r], NIV[r])
        x, s, e, n = normaliser(X[m], None if SEQ is None else SEQ[m], ENV[m], NIV[m], st)
        X2[m], E2[m], N2[m] = x, e, n
        if S2 is not None:
            S2[m] = s
    return X2, S2, E2, N2
