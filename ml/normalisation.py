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


# =====================================================================================================================
# PRÉTRAITEMENT CAUSAL DE L'EOG (dérive + échelle + voie horizontale cassée)
# =====================================================================================================================
# Pourquoi : d'une session à l'autre, l'EOG a une dérive lente (jusqu'à des centaines de milliers de µV) et une amplitude très
# différente. Sans correction, le réseau ne voit que cette dérive et pas le regard. Corrections ci-dessous.
# « Causal » = n'utilise que le PASSÉ de chaque instant : c'est ce que le programme temps réel (mouse_ia.py) peut faire. Le notebook
# d'entraînement appelle exactement la même classe, fenêtre après fenêtre : entraînement et usage réel reçoivent donc le même signal.

from collections import deque


class PretraitementCausal:
    """À appeler UNE fois par fenêtre (toutes les 0,1 s) avec le niveau moyen de l'EOG (h, v) de la fenêtre, DÉJÀ normalisé par le repos.

    1. Dérive : on retire la MÉDIANE des `fen` dernières secondes (20 s). Le regard change toutes les quelques secondes, la dérive
       est bien plus lente : la médiane suit la dérive sans effacer le regard (fen > durée d'un regard maintenu, 6 s).
    2. Échelle : on divise par le percentile 90 de |signal sans dérive| des `fen_ech` dernières secondes (plancher `plancher` µV,
       pour ne pas amplifier le bruit d'une voie morte). Toutes les sessions arrivent ainsi à peu près à la même échelle.
    3. Voie horizontale cassée : si l'écart-type du niveau H brut sur les `fen_q` dernières secondes dépasse `seuil_casse` (dérive
       énorme) ou est inférieur à `seuil_mort` (voie morte), la voie H est mise à 0 (et gauche/droite ne sont pas apprenables).
       Pas de décision avant `min_q` fenêtres (10 s) d'historique.
    """

    PARAMS = dict(fen=20.0, fen_ech=300.0, plancher=10.0, fen_q=120.0, seuil_casse=1000.0, seuil_mort=5.0, min_q=100,
                  pas=0.1, masquer_h=True)

    def __init__(self, **kw):
        p = dict(self.PARAMS)
        p.update({k: v for k, v in kw.items() if v is not None})
        self.params = p
        w = lambda s: int(round(p[s] / p["pas"]))
        self.med = [deque(maxlen=w("fen")), deque(maxlen=w("fen"))]          # niveaux récents : médiane = dérive
        self.ech = [deque(maxlen=w("fen_ech")), deque(maxlen=w("fen_ech"))]  # |niveau sans dérive| récents : échelle
        self.q = deque(maxlen=w("fen_q"))                                     # niveaux H récents : qualité de la voie

    def fenetre(self, niv, seq=None):
        """niv (2,) niveau moyen (h, v) ; seq (n,4) séquence de la fenêtre (ou None). Renvoie (niv2, seq2, voie_h_cassee)."""
        p = self.params
        niv = np.asarray(niv, dtype=np.float32)
        d, sc = np.zeros(2, np.float32), np.zeros(2, np.float32)
        for c in (0, 1):
            self.med[c].append(float(niv[c]))
            d[c] = np.median(self.med[c])
            self.ech[c].append(abs(float(niv[c]) - d[c]))
            sc[c] = max(float(np.percentile(self.ech[c], 90)), p["plancher"])
        self.q.append(float(niv[0]))
        casse = False
        if len(self.q) >= p["min_q"]:
            sd = float(np.std(self.q))
            casse = sd > p["seuil_casse"] or sd < p["seuil_mort"]
        n2 = (niv - d) / sc
        s2 = None
        if seq is not None:
            s2 = np.array(seq, dtype=np.float32, copy=True)
            s2[:, :2] = (s2[:, :2] - d) / sc
        if casse and p["masquer_h"]:
            n2[0] = 0.0
            if s2 is not None:
                s2[:, 0] = 0.0
        return n2.astype(np.float32), s2, bool(casse)


def appliquer_causal_base(SEQ, NIV, GROUP, TEMPS, **kw):
    """Applique PretraitementCausal à une base entière, session par session, dans l'ordre du temps (même code que le temps réel).
    Renvoie (SEQ2, NIV2, CASSE) ; CASSE (bool par fenêtre) = voie H déclarée cassée à cet instant."""
    N2 = np.array(NIV, dtype=np.float32, copy=True)
    S2 = None if SEQ is None else np.array(SEQ, dtype=np.float32, copy=True)
    CAS = np.zeros(len(N2), bool)
    for g in dict.fromkeys(GROUP):
        idx = np.where(GROUP == g)[0]
        idx = idx[np.argsort(TEMPS[idx])]
        pre = PretraitementCausal(**kw)
        for i in idx:
            n, s, c = pre.fenetre(NIV[i], None if SEQ is None else SEQ[i])
            N2[i] = n
            if S2 is not None:
                S2[i] = s
            CAS[i] = c
    return S2, N2, CAS
