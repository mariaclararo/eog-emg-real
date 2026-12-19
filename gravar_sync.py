"""
Enregistrement synchronisé Enobio (via NIC2/LSL) + caméra (MediaPipe), pour constituer la base de données de l'IA.

Principe : l'écran guide tout le scénario, on n'a rien d'autre à lire.
  - Le REGARD : un point à suivre des yeux. La position du point est l'étiquette (plus fiable que la caméra) ; elle est enregistrée
    à chaque image. Deux modes : « direcoes » (le point reste 6 s à gauche / droite / en haut / en bas, avec retours au centre ; chaque
    changement de direction est annoncé par un son différent car, regard sur le côté, on ne voit plus l'écran) et « perseguicao »
    (le point se déplace en continu).
  - Les GESTES (dents, bouche, sourcils) : le mot et la couleur du point changent (orange = dents, violet = bouche, bleu = sourcils,
    rouge = repos / regard), avec un bip différent par geste. Chaque geste dure 1,5 s puis 2 s de repos, 6 fois de suite.
  - Un écran d'ordre des directions et un écran « PRET » s'affichent avant de commencer (touche pour continuer).
  - La caméra enregistre en parallèle (bouche, sourcils, regard) pour VÉRIFIER les étiquettes.
Le scénario complet (8 s de repos, puis --reps répétitions : directions, poursuite, 3 gestes x 6) dure environ 6,5 min avec --reps 3.

    python gravar_sync.py --nome maria --sessao 1                  # Enobio réel + webcam réelle, textes en français
    python gravar_sync.py --nome maria --sessao 2 --idioma pt      # textes en portugais
    python gravar_sync.py --nome test --rapido --sem-janela        # scénario 5 fois plus court (uniquement pour tester le programme)
    python gravar_sync.py --verificar dados/maria_s1_....npz       # vérifie un fichier déjà enregistré

Chaque enregistrement crée un .npz dans dados/ contenant :
    eeg (n, 8) µV, eeg_t (n,)           signal brut des 8 voies et instant de chaque échantillon (s, horloge LSL)
    alvo_t, alvo_x, alvo_y              position du point-cible à chaque image ([-1, 1], x>0 = droite, y>0 = haut)
    cam_t (m,) + cam_<nom> (m,)         mesures de la caméra : hx, vy, open, yaw, pitch, roll, tx, ty, tz,
                                        jaw_open, brow_up, brow_down
    fase_nomes, fase_modos, fase_t0, fase_t1   le scénario : nom (repouso/olhar/dentes/boca/sobrancelha),
                                        mode du point, début et fin de chaque phase
    nome, sessao, rate                  métadonnées (qui, quelle session)

Étape suivante : python montar_base.py dados/*.npz   (découpe en fenêtres étiquetées -> base.npz)
Échap interrompt et sauvegarde ce qui a été enregistré.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

HERE = Path(__file__).resolve().parent
CAM_FIELDS = ["hx", "vy", "open", "yaw", "pitch", "roll", "tx", "ty", "tz", "jaw_open", "brow_up", "brow_down"]

# ---------------------------------------------------------------------------------------------- scénario
GESTES = ["dentes", "boca", "sobrancelha"]


def construire_roteiro(reps=3, escala=1.0):
    r = [("repouso", 8.0, None)]
    for k in range(reps):
        r += [("olhar", DUR_DIRECOES, "direcoes"), ("olhar", 10.0, "perseguicao")]
        for g in GESTES[k % 3:] + GESTES[:k % 3]:          # l'ordre des gestes change à chaque répétition
            for _ in range(6):
                r += [(g, 1.5, None), ("repouso", 2.0, None)]
        r += [("repouso", 5.0, None)]
    return [(n, max(1.0, d * escala) if n in ("olhar", "repouso") else max(0.6, d * escala), m) for n, d, m in r]

# mode « direcoes » : le point reste immobile à gauche / droite (longtemps : ce sont les directions les plus utiles) puis en haut / en
# bas, avec un retour au centre entre chaque. ((fx, fy), durée en s). Total : DUR_DIRECOES secondes.
_G, _D, _H, _B, _C = (0.08, 0.5), (0.92, 0.5), (0.5, 0.1), (0.5, 0.9), (0.5, 0.5)
SEQ_DIRECOES = [(_G, 6.0), (_C, 2.0), (_D, 6.0), (_C, 2.0), (_G, 6.0), (_C, 2.0), (_D, 6.0), (_C, 2.0),
                (_H, 6.0), (_C, 2.0), (_B, 6.0), (_C, 2.0)]
DUR_DIRECOES = sum(d for _, d in SEQ_DIRECOES)
POS_NOME = {_G: "esquerda", _D: "direita", _H: "cima", _B: "baixo", _C: "centro"}

# Sons : quand le regard est tourné vers un côté on ne voit plus l'écran, donc chaque changement de direction est annoncé par un son
# DIFFÉRENT pour chaque direction. [(fréquence Hz, durée ms), ...]
SOM_DIR = {"esquerda": [(440, 180), (440, 180)],      # 2 bips graves
           "direita": [(1320, 180), (1320, 180)],     # 2 bips aigus
           "cima": [(700, 150), (1000, 250)],         # montant
           "baixo": [(1000, 150), (700, 250)],        # descendant
           "centro": [(850, 120)]}                    # 1 bip court
NOME_DIR = {"fr": {"esquerda": "GAUCHE", "direita": "DROITE", "cima": "HAUT", "baixo": "BAS", "centro": "CENTRE"},
            "pt": {"esquerda": "ESQUERDA", "direita": "DIREITA", "cima": "CIMA", "baixo": "BAIXO", "centro": "CENTRO"}}
LEGENDA_SOM = {"fr": "2 bips graves = GAUCHE | 2 bips aigus = DROITE | son montant = HAUT | son descendant = BAS | 1 bip = CENTRE",
               "pt": "2 bipes graves = ESQUERDA | 2 bipes agudos = DIREITA | som subindo = CIMA | som descendo = BAIXO | 1 bipe = CENTRO"}


def segmento_direcoes(t_rel):
    """(numéro du segment, nom de la direction) à l'instant t_rel de la phase « direcoes »."""
    t = t_rel
    for k, (pos, d) in enumerate(SEQ_DIRECOES):
        if t < d:
            return k, POS_NOME[pos]
        t -= d
    return len(SEQ_DIRECOES) - 1, "centro"


def posicao_alvo(nome, modo, t_rel):
    """Position (fx, fy) du point en fraction de l'écran à l'instant t_rel de la phase."""
    if nome == "olhar" and modo == "perseguicao":
        return 0.5 + 0.42 * np.sin(2 * np.pi * t_rel / 9.0), 0.5 + 0.36 * np.sin(2 * np.pi * t_rel / 6.3 + 1.0)
    if nome == "olhar" and modo == "direcoes":
        t = t_rel
        for pos, d in SEQ_DIRECOES:
            if t < d:
                return pos
            t -= d
        return _C
    return 0.5, 0.5


# ---------------------------------------------------------------------------------------------- affichage
TEXTO = {
    "fr": {"repouso": "RELAXEZ", "olhar": "SUIVEZ LE POINT DES YEUX", "dentes": "SERREZ LES DENTS",
           "boca": "OUVREZ LA BOUCHE", "sobrancelha": "LEVEZ LES SOURCILS", "pret": "PRET", "suivant": "SUIVANT",
           "stop": "Echap = arreter"},
    "pt": {"repouso": "RELAXE", "olhar": "SIGA O PONTO COM OS OLHOS", "dentes": "APERTE OS DENTES",
           "boca": "ABRA A BOCA", "sobrancelha": "LEVANTE AS SOBRANCELHAS", "pret": "PRONTO", "suivant": "PROXIMO",
           "stop": "Esc = parar"},
}
BIPE_HZ = {"olhar": 600, "dentes": 1400, "boca": 900, "sobrancelha": 1100}


def bipe(freq, ms=90):
    """Bip dans un thread (winsound.Beep bloque, ce qui gèlerait l'affichage)."""
    def _b():
        try:
            import winsound
            winsound.Beep(freq, ms)
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=_b, daemon=True).start()


def bipe_seq(notas):
    """Joue une suite de bips (fréquence, durée) dans un thread."""
    def _b():
        try:
            import winsound
            for f, ms in notas:
                winsound.Beep(f, ms)
                time.sleep(0.04)
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=_b, daemon=True).start()


COR_PONTO = {"olhar": (0, 0, 255), "repouso": (0, 0, 255), "dentes": (0, 165, 255), "boca": (219, 112, 147),
             "sobrancelha": (255, 191, 0)}   
CONSIGNE = {"fr": {"repouso": "Detendez-vous, regardez le point central, clignez le moins possible",
                   "olhar": "Bougez seulement les yeux : regardez le point {dir} (ne bougez pas la tete)",
                   "olhar_suivi": "Suivez le point des yeux (ne bougez pas la tete)",
                   "dentes": "Serrez fort les dents !", "boca": "Ouvrez la bouche !", "sobrancelha": "Levez fort les sourcils !"},
            "pt": {"repouso": "Relaxe, olhe o ponto central, pisque o minimo possivel",
                   "olhar": "Mexa so os olhos : olhe o ponto a {dir} (nao mexa a cabeca)",
                   "olhar_suivi": "Siga o ponto com os olhos (nao mexa a cabeca)",
                   "dentes": "Aperte forte os dentes!", "boca": "Abra a boca!", "sobrancelha": "Levante forte as sobrancelhas!"}}


def desenhar_tela(nome, pos, restante, dur, i, n, proxima, idioma="fr", w=1280, h=720):
    import cv2
    tx = TEXTO[idioma]
    img = np.zeros((h, w, 3), np.uint8)
    F = cv2.FONT_HERSHEY_SIMPLEX
    cx, cy = int(pos[0] * w), int(pos[1] * h)
    cv2.circle(img, (cx, cy), 18, (255, 255, 255), -1)                       # contour blanc
    cv2.circle(img, (cx, cy), 16, COR_PONTO.get(nome, (0, 0, 255)), -1)
    if nome == "olhar":
        fixe = min(POS_NOME, key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
        est_fixe = abs(fixe[0] - pos[0]) + abs(fixe[1] - pos[1]) < 1e-6
        dire = {"fr": {"esquerda": "a gauche", "direita": "a droite", "cima": "en haut", "baixo": "en bas", "centro": "central"},
                "pt": {"esquerda": "esquerda", "direita": "direita", "cima": "de cima", "baixo": "de baixo", "centro": "central"}}[idioma]
        txt = CONSIGNE[idioma]["olhar"].format(dir=dire[POS_NOME[fixe]]) if est_fixe else CONSIGNE[idioma]["olhar_suivi"]
        if est_fixe and POS_NOME[fixe] == "centro":
            txt = {"fr": "Regardez le point central", "pt": "Olhe o ponto central"}[idioma]
    else:
        txt = CONSIGNE[idioma][nome]
    sc = 0.9
    (tw, th), _ = cv2.getTextSize(txt, F, sc, 2)
    if tw > w - 40:
        sc = 0.9 * (w - 40) / tw
        (tw, th), _ = cv2.getTextSize(txt, F, sc, 2)
    cv2.putText(img, txt, ((w - tw) // 2, int(h * 0.04) + th // 2), F, sc, (255, 255, 255), 2, cv2.LINE_AA)   
    cv2.rectangle(img, (60, h - 70), (60 + int((w - 120) * min(1.0, (dur - restante) / dur)), h - 60), (200, 200, 200), -1)
    leg = f"Etape {i}/{n}    " + tx["stop"]
    (lw, lh), _ = cv2.getTextSize(leg, F, 0.5, 1)
    cv2.putText(img, leg, ((w - lw) // 2, int(h * 0.94) + lh // 2), F, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    return img


def tela_pronto(num, idioma="fr", w=1280, h=720):
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    txt = f"{TEXTO[idioma]['pret']}  {num}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 3.2, 8)
    cv2.putText(img, txt, ((w - tw) // 2, h // 2 + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (255, 255, 255), 8)
    return img


def tela_ordem(idioma="fr", reps=2, w=1280, h=720):
    """Écran affiché AVANT l'enregistrement : l'ordre des directions du regard (puis une touche pour continuer)."""
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    F = cv2.FONT_HERSHEY_SIMPLEX
    titre = {"fr": "ORDRE DU REGARD : A CHAQUE SON, CHANGEZ DE DIRECTION", "pt": "ORDEM DO OLHAR: A CADA SOM, MUDE DE DIRECAO"}[idioma]
    cv2.putText(img, titre, (40, 60), F, 1.0, (255, 255, 255), 2)
    sub = {"fr": f"(cette suite de {len(SEQ_DIRECOES)} etapes est repetee {reps} fois pendant la session)",
           "pt": f"(esta sequencia de {len(SEQ_DIRECOES)} etapas se repete {reps} vezes durante a sessao)"}[idioma]
    cv2.putText(img, sub, (40, 100), F, 0.65, (170, 170, 170), 1)
    n = len(SEQ_DIRECOES)
    cols, cw, ch = 6, 190, 200
    x0, y0 = (w - cols * cw) // 2, 130
    for k, (pos, d) in enumerate(SEQ_DIRECOES):
        r, c = divmod(k, cols)
        x, y = x0 + c * cw, y0 + r * (ch + 25)
        nome = POS_NOME[pos]
        cv2.rectangle(img, (x + 5, y), (x + cw - 5, y + ch), (70, 70, 70), 2)
        cv2.putText(img, str(k + 1), (x + 14, y + 32), F, 0.8, (150, 150, 150), 2)
        cx, cy = x + cw // 2, y + 78
        if nome == "centro":
            cv2.circle(img, (cx, cy), 18, (255, 255, 255), -1)
        else:
            dx, dy = {"esquerda": (-1, 0), "direita": (1, 0), "cima": (0, -1), "baixo": (0, 1)}[nome]
            cv2.arrowedLine(img, (cx - dx * 38, cy - dy * 38), (cx + dx * 45, cy + dy * 45), (0, 220, 255), 8, tipLength=0.4)
        txt = NOME_DIR[idioma][nome]
        (tw, _), _ = cv2.getTextSize(txt, F, 0.8, 2)
        cv2.putText(img, txt, (x + (cw - tw) // 2, y + 150), F, 0.8, (255, 255, 255), 2)
        cv2.putText(img, f"{d:.0f} s", (x + cw // 2 - 22, y + 183), F, 0.7, (150, 150, 150), 2)
    cv2.putText(img, LEGENDA_SOM[idioma], (30, h - 110), F, 0.6, (0, 220, 255), 1)
    cv2.putText(img, {"fr": "Chaque changement de direction est annonce par un son : pas besoin de voir l'ecran.",
                      "pt": "Cada mudanca de direcao e anunciada por um som: nao precisa enxergar a tela."}[idioma],
                (30, h - 80), F, 0.6, (200, 200, 200), 1)
    cv2.putText(img, {"fr": "Appuyez sur une touche pour commencer (Echap = annuler)", "pt": "Pressione uma tecla para comecar (Esc = cancelar)"}[idioma],
                (30, h - 35), F, 0.8, (255, 255, 255), 2)
    return img


def tocar_demo_sons():
    """Joue chaque son une fois, pour que la personne les reconnaisse avant de commencer."""
    def _d():
        for nome in ("esquerda", "direita", "cima", "baixo", "centro"):
            try:
                import winsound
                for f, ms in SOM_DIR[nome]:
                    winsound.Beep(f, ms)
                    time.sleep(0.04)
                time.sleep(0.5)
            except Exception:
                break
    threading.Thread(target=_d, daemon=True).start()


# ---------------------------------------------------------------------------------------------- acquisition
def abrir_enobio(nome_fluxo, timeout=15.0):
    import pylsl
    if nome_fluxo:
        streams = pylsl.resolve_byprop("name", nome_fluxo, timeout=timeout)
    else:
        streams = pylsl.resolve_byprop("type", "EEG", timeout=timeout)
    if not streams:
        raise SystemExit("Aucun flux LSL EEG. Vérifier NIC2 (appareil connecté, protocole démarré, LSL activé) "
                         "ou lancer python check_enobio.py")
    # proc_ALL : LSL corrige l'horloge et la gigue, les instants sont donc dans l'horloge locale (pylsl.local_clock)
    inlet = pylsl.StreamInlet(streams[0], processing_flags=pylsl.proc_ALL)
    info = inlet.info()
    print(f"Enobio : {info.name()} | {info.channel_count()} voies | {info.nominal_srate():.0f} Hz")
    return inlet


def gravar(args):
    import pylsl
    clock = pylsl.local_clock
    inlet = abrir_enobio(args.stream_name)
    rate = inlet.info().nominal_srate()

    from camera import CameraGaze
    cam = CameraGaze(args.cam_index, clock=clock, blendshapes=True).start()
    print(f"Caméra : n° {args.cam_index}")

    roteiro = construire_roteiro(args.reps, args.escala)
    total = sum(d for _, d, _ in roteiro)
    print(f"\nScénario : {len(roteiro)} phases, environ {total / 60:.1f} min. Rien à lire : suivre le point des yeux ; "
          f"rouge = dents, bleu = bouche, vert = sourcils (un bip annonce chaque geste).")
    input("Placez-vous devant la caméra, tête immobile, écran visible. ENTRÉE pour commencer... ")

    eeg, eeg_t = [], []
    cam_rows = []
    alvo_t, alvo_x, alvo_y = [], [], []
    f_nomes, f_modos, f_t0, f_t1 = [], [], [], []

    def drenar():
        d, ts = inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if ts:
            eeg.append(np.asarray(d, dtype=np.float32))
            eeg_t.append(np.asarray(ts, dtype=np.float64))
        cam_rows.extend(cam.read())

    cv2 = None
    if not args.sem_janela:
        import cv2
        cv2.namedWindow("Scenario", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Scenario", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        print("\nORDRE DU REGARD (a chaque son, changer de direction) : " + " > ".join(
            NOME_DIR[args.idioma][POS_NOME[pos]] for pos, _ in SEQ_DIRECOES) + f"   (x{args.reps})")
        print(LEGENDA_SOM[args.idioma])
        tocar_demo_sons()                                        # démonstration des sons (gauche, droite, haut, bas, centre)
        cv2.imshow("Scenario", tela_ordem(args.idioma, args.reps))
        while True:                                              # on attend une touche : la personne lit l'ordre à son rythme
            k = cv2.waitKey(50) & 0xFF
            if k == 27:
                cv2.destroyAllWindows()
                raise SystemExit("Annulé avant l'enregistrement.")
            if k != 255:
                break
        for num in (3, 2, 1):                                    # compte à rebours avant de commencer
            tfin = time.time() + 1.0
            while time.time() < tfin:
                cv2.imshow("Scenario", tela_pronto(num, args.idioma))
                cv2.waitKey(30)
    cam.read()                                                   # jette les images accumulées avant le début
    t_ini = clock()
    try:
        for i, (nome, dur, modo) in enumerate(roteiro, 1):
            if nome in BIPE_HZ and modo != "direcoes":           # en mode « direcoes » chaque direction a son propre son
                bipe(BIPE_HZ[nome])
            ult_seg = -1
            t0 = clock()
            if nome != "repouso":
                print(f"[{i}/{len(roteiro)}] {nome.upper():12s} {dur:.1f}s {modo or ''}")
            proxima = roteiro[i][0] if i < len(roteiro) else None
            while clock() - t0 < dur:
                drenar()
                t_rel = clock() - t0
                pos = posicao_alvo(nome, modo, t_rel)
                if nome == "olhar" and modo == "direcoes":
                    seg, dnome = segmento_direcoes(t_rel)
                    if seg != ult_seg:                           # le point change de place : on l'annonce par un son
                        ult_seg = seg
                        bipe_seq(SOM_DIR[dnome])
                alvo_t.append(clock()); alvo_x.append(2 * pos[0] - 1); alvo_y.append(1 - 2 * pos[1])
                if cv2 is not None:
                    cv2.imshow("Scenario", desenhar_tela(nome, pos, dur - t_rel, dur, i, len(roteiro), proxima, args.idioma))
                    if cv2.waitKey(1) & 0xFF == 27:
                        raise KeyboardInterrupt
                if not eeg and clock() - t_ini > 3.0:
                    raise SystemExit(
                        "\n\nAucun échantillon de l'Enobio en 3 s : le flux LSL existe mais n'envoie pas de données. "
                        "Vérifier que NIC2 a l'appareil connecté et le protocole DÉMARRÉ (ou, pour le test, que "
                        "sim_nic.py tourne). Lancer python check_enobio.py pour voir les flux.")
                time.sleep(0.005)
            f_nomes.append(nome); f_modos.append(modo or ""); f_t0.append(t0); f_t1.append(clock())
        bipe(700, 250)
    except KeyboardInterrupt:
        print("\nInterrompu : sauvegarde de ce qui a été enregistré.")
    finally:
        drenar()
        cam.stop()
        if cv2 is not None:
            cv2.destroyAllWindows()

    if not eeg:
        raise SystemExit("Aucun échantillon de l'Enobio reçu : rien n'est sauvegardé.")
    out = Path(args.out) if args.out else HERE / "dados" / f"{args.nome}_s{args.sessao}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    dados = {
        "eeg": np.concatenate(eeg), "eeg_t": np.concatenate(eeg_t),
        "alvo_t": np.array(alvo_t, dtype=np.float64), "alvo_x": np.array(alvo_x, dtype=np.float32),
        "alvo_y": np.array(alvo_y, dtype=np.float32),
        "cam_t": np.array([r["t"] for r in cam_rows], dtype=np.float64),
        "fase_nomes": np.array(f_nomes), "fase_modos": np.array(f_modos),
        "fase_t0": np.array(f_t0), "fase_t1": np.array(f_t1),
        "nome": args.nome, "sessao": args.sessao, "rate": rate, "t_inicio": t_ini,
    }
    for k in CAM_FIELDS:
        dados["cam_" + k] = np.array([r.get(k, np.nan) for r in cam_rows], dtype=np.float32)
    np.savez(out, **dados)
    print(f"\nSauvegardé : {out}")
    verificar(out)


def _mask_phases(z, t, noms):
    m = np.zeros(len(t), bool)
    for a, b, n in zip(z["fase_t0"], z["fase_t1"], z["fase_nomes"]):
        if n in noms:
            m |= (t >= a) & (t < b)
    return m


def verificar(caminho):
    z = np.load(caminho, allow_pickle=True)
    et, ct = z["eeg_t"], z["cam_t"]
    print(f"\n=== Vérification de {Path(caminho).name} ({z['nome']}, session {z['sessao']}) ===")
    dur = et[-1] - et[0]
    print(f"EEG : {len(et)} échantillons en {dur:.1f} s -> {len(et) / dur:.1f} Hz (nominal {float(z['rate']):.0f}) ; "
          f"plus grand trou {np.max(np.diff(et)) * 1000:.0f} ms ; NaN : {int(np.isnan(z['eeg']).sum())}")
    if len(ct) < 2:
        print("CAMÉRA : aucune image avec visage détecté !")
        return False
    cd = ct[-1] - ct[0]
    print(f"Caméra : {len(ct)} images en {cd:.1f} s -> {len(ct) / cd:.1f} img/s ; plus grand trou {np.max(np.diff(ct)):.2f} s")
    ini, fim = max(et[0], ct[0]), min(et[-1], ct[-1])
    ok = fim - ini > 0.9 * dur
    print(f"Recouvrement des deux horloges : {fim - ini:.1f} s sur {dur:.1f} s d'EEG "
          f"({'OK' if ok else 'PROBLÈME : horloges désalignées'})")

    if "alvo_t" in z.files:                      # la caméra suit-elle le point ? (diagnostic de l'étiquette caméra)
        m = _mask_phases(z, ct, {"olhar"})
        if m.sum() > 30:
            ax = np.interp(ct[m], z["alvo_t"], z["alvo_x"])
            ay = np.interp(ct[m], z["alvo_t"], z["alvo_y"])
            hx, vy = z["cam_hx"][m], z["cam_vy"][m]
            def rcorr(u, v):
                k = np.isfinite(u)
                return np.corrcoef(u[k], v[k])[0, 1] if k.sum() > 10 and np.std(u[k]) > 1e-9 and np.std(v[k]) > 1e-9 else float("nan")
            rx, ry = rcorr(hx, ax), rcorr(vy, ay)
            print(f"Caméra contre point-cible (phases « olhar ») : |r| horizontal {abs(rx):.2f}, vertical {abs(ry):.2f}  "
                  f"(> 0,8 = la caméra suit bien le regard)")

    print("\nMoyennes de la caméra par phase (vérifier qu'elles ont du sens) :")
    print(f"{'phase':12s} {'n':>5s} {'hx':>7s} {'vy':>7s} {'bouche':>6s} {'sourc.':>6s}")
    for nome in dict.fromkeys(z["fase_nomes"]):
        m = _mask_phases(z, ct, {nome})
        if m.sum():
            print(f"{nome:12s} {m.sum():5d} {np.nanmean(z['cam_hx'][m]):7.3f} {np.nanmean(z['cam_vy'][m]):7.3f} "
                  f"{np.nanmean(z['cam_jaw_open'][m]):6.2f} {np.nanmean(z['cam_brow_up'][m]):6.2f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", default="anonimo", help="qui enregistre (sert à séparer entraînement/test par personne)")
    ap.add_argument("--sessao", type=int, default=1, help="numéro de la session")
    ap.add_argument("--reps", type=int, default=3, help="nombre de répétitions du scénario (3 ≈ 6 min ; regard tenu 6 s par direction à chaque répétition)")
    ap.add_argument("--idioma", choices=["fr", "pt"], default="fr", help="langue des mots affichés")
    ap.add_argument("--out", help="fichier de sortie (défaut : dados/<nome>_s<sessao>_<date>.npz)")
    ap.add_argument("--stream-name", default=None, help="nom du flux LSL (défaut : premier flux de type EEG)")
    ap.add_argument("--cam-index", type=int, default=0)
    ap.add_argument("--sem-janela", action="store_true", help="pas de grande fenêtre, seulement le texte du terminal")
    ap.add_argument("--rapido", action="store_true", help="scénario 5 fois plus court (uniquement pour tester le programme)")
    ap.add_argument("--verificar", metavar="FICHIER", help="vérifie seulement un .npz déjà enregistré")
    args = ap.parse_args()
    args.escala = 0.2 if args.rapido else 1.0
    if args.verificar:
        sys.exit(0 if verificar(args.verificar) else 1)
    gravar(args)


if __name__ == "__main__":
    main()
