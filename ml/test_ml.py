"""Test de bout en bout avec des données FACTICES. À lancer dans le dossier ml/ :  python test_ml.py
Pour chacun des cinq réseaux de modelos.py (CNN, LSTM, CNN+LSTM, LSTM-EOG, Hybride) :
1) construit le réseau avec modelos.construire (comme le fait mouse_ia.py) et vérifie les formes des sorties,
2) entraîne quelques époques sur des fenêtres fabriquées et montre la perte qui baisse et la précision qui monte.
Ce test ne prouve rien sur de vraies données : il vérifie seulement que le code fonctionne."""
import numpy as np
import torch
import torch.nn as nn

from features import para_espectrograma
from modelos import construire, DIRS

rng = np.random.default_rng(0)
torch.manual_seed(0)

NC, ND = 4, len(DIRS)        # 4 gestes (repos, dents, boca, sourcils), 5 directions du regard
ARCHS = ["CNN", "LSTM", "CNN+LSTM", "LSTM-EOG", "Hybride"]


def janela_falsa(geste, direction):
    """Une fenêtre de 250 échantillons × 4 voies (EOG h, EOG v, jaw, brow) avec un motif simple par classe."""
    t = np.arange(250) / 500
    x = rng.normal(0, 1, (250, 4))
    if geste == 1:
        x[:, 2] += 5 * np.sin(2 * np.pi * 80 * t)    # « dents » : énergie vers 80 Hz sur la voie 2
    if geste == 2:
        x[:, 2] += 5 * np.sin(2 * np.pi * 50 * t)    # « boca » : énergie vers 50 Hz sur la voie 2
    if geste == 3:
        x[:, 3] += 5 * np.sin(2 * np.pi * 30 * t)    # « sourcils » : énergie vers 30 Hz sur la voie 3
    # direction : le NIVEAU de l'EOG se décale (gauche/droite sur la voie 0, haut/bas sur la voie 1)
    x[:, 0] += {1: -4, 2: 4}.get(direction, 0)
    x[:, 1] += {3: 4, 4: -4}.get(direction, 0)
    return x


N = 100
yg = np.array([i % NC for i in range(N)])
yd = np.array([(i // NC) % ND for i in range(N)])
fen = [janela_falsa(g, d) for g, d in zip(yg, yd)]
X = np.stack([para_espectrograma(f) for f in fen])              # (N, 4, 17, 12)
S = np.stack(fen).astype(np.float32)                            # (N, 250, 4)
NIV = S[:, :, :2].mean(1)                                       # (N, 2) niveau moyen de l'EOG
X = ((X - X.mean()) / X.std()).astype(np.float32)
S = ((S - S.mean((0, 1))) / S.std((0, 1))).astype(np.float32)
NIV = ((NIV - NIV.mean(0)) / NIV.std(0)).astype(np.float32)
print("formes des données :", X.shape, S.shape, NIV.shape)

X, S, NIV = torch.tensor(X), torch.tensor(S), torch.tensor(NIV)
yg_t, yd_t = torch.tensor(yg), torch.tensor(yd)
ce = nn.CrossEntropyLoss()

for arch in ARCHS:
    net = construire(arch, NC, True)                            # même fonction que mouse_ia.py
    lg, ld = net(X[:8], S[:8], NIV[:8])
    assert tuple(lg.shape) == (8, NC) and tuple(ld.shape) == (8, ND), (arch, lg.shape, ld.shape)
    # comme entrainer() du notebook : un jeu de paramètres par sous-réseau, avec ses propres lr / wd
    subs = net.sous_reseaux() if hasattr(net, "sous_reseaux") else [net]
    opt = torch.optim.AdamW([{"params": m.parameters(), "lr": getattr(m, "lr", 2e-3),
                              "weight_decay": getattr(m, "wd", 1e-3)} for m in subs])
    w_ges = 1.0 if hasattr(net, "sous_reseaux") else getattr(net, "w_ges", 1.0)
    pertes = []
    for ep in range(30):
        net.train()
        perm = torch.randperm(N)
        total = 0.0
        for i in range(0, N, 16):
            idx = perm[i:i + 16]
            if len(idx) < 2:          # la BatchNorm exige au moins 2 exemples par lot
                continue
            lg, ld = net(X[idx], S[idx], NIV[idx])
            loss = w_ges * ce(lg, yg_t[idx]) + ce(ld, yd_t[idx])
            opt.zero_grad()
            loss.backward()
            for m in subs:
                if getattr(m, "clip", None):
                    nn.utils.clip_grad_norm_(m.parameters(), m.clip)
            opt.step()
            total += loss.item()
        pertes.append(total)
    net.eval()
    with torch.no_grad():
        lg, ld = net(X, S, NIV)
    ag = (lg.argmax(1) == yg_t).float().mean().item()
    ad = (ld.argmax(1) == yd_t).float().mean().item()
    ok = pertes[-1] < pertes[0]
    note = "  (le LSTM-EOG seul n'apprend que la direction : la précision des gestes n'a pas de sens)" if arch == "LSTM-EOG" else ""
    print(f"{arch:9s} perte {pertes[0]:6.2f} -> {pertes[-1]:6.2f} | précision gestes {ag:.2f} | précision direction {ad:.2f} | {'OK' if ok else 'PERTE NE BAISSE PAS'}{note}")
    assert ok, f"{arch} : la perte ne baisse pas"

print("Tous les réseaux se construisent, donnent les bonnes formes et apprennent sur des données factices.")
