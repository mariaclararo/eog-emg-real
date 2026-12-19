import sys
import time

import numpy as np

import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

OK, AV, ER = "[ OK ]", "[ATTENTION]", "[ERREUR]"
problemas = []


def say(tag, msg):
    print(f"{tag} {msg}")
    if tag == ER:
        problemas.append(msg)


def verificar_fluxo(segundos=6.0):
    try:
        import pylsl
    except ImportError:
        say(ER, "pylsl n'est pas installé : pip install pylsl")
        return None
    nome = config.ENOBIO["stream_name"]
    streams = (pylsl.resolve_byprop("name", nome, timeout=8) if nome
               else pylsl.resolve_byprop("type", config.ENOBIO["stream_type"], timeout=8))
    if not streams:
        say(ER, "Aucun flux LSL EEG. Dans NIC2 : appareil connecté, protocole DÉMARRÉ et serveur LSL activé.")
        return None
    inlet = pylsl.StreamInlet(streams[0])
    info = inlet.info()
    print(f"Flux : {info.name()} | {info.channel_count()} voies | {info.nominal_srate():.0f} Hz")
    if info.channel_count() != 8:
        say(ER, f"le flux a {info.channel_count()} voies, le code en attend 8")
    print(f"Mesure pendant {segundos:.0f} s : restez IMMOBILE, regard au centre de l'écran, bouche détendue...")
    dados, ts = [], []
    t0 = time.time()
    while time.time() - t0 < segundos:
        d, t = inlet.pull_chunk(timeout=0.2, max_samples=2048)
        if t:
            dados.append(np.asarray(d, dtype=float))
            ts.append(np.asarray(t))
    if not dados:
        say(ER, "Le flux existe mais n'envoie AUCUN échantillon (appareil déconnecté / sans batterie, ou protocole arrêté dans NIC2).")
        return None
    x, t = np.concatenate(dados), np.concatenate(ts)
    taxa = (len(t) - 1) / (t[-1] - t[0])
    if abs(taxa - config.RATE) > 5:
        say(AV, f"fréquence mesurée {taxa:.0f} Hz (attendu {config.RATE:.0f})")
    else:
        say(OK, f"{len(x)} échantillons en {t[-1] - t[0]:.1f} s ({taxa:.0f} Hz)")
    if not np.isfinite(x).all():
        say(ER, f"NaN/inf dans le signal ({int((~np.isfinite(x)).sum())} valeurs) : refaire la connexion dans NIC2")
    return x


def verificar_ruido(x):
    from scipy.signal import butter, sosfiltfilt
    d = config.ENOBIO["derivations"]
    par = {s: x[:, d[s][0]] - x[:, d[s][1]] for s in ("heog", "veog", "jaw")}
    fs = config.RATE
    sos_lo = butter(4, 10, "low", fs=fs, output="sos")
    sos_hf = butter(4, [30, 110], "band", fs=fs, output="sos")
    eog_h = sosfiltfilt(sos_lo, par["heog"]);  eog_h -= eog_h.mean()
    eog_v = sosfiltfilt(sos_lo, par["veog"]);  eog_v -= eog_v.mean()
    emg = np.sqrt(np.mean(sosfiltfilt(sos_hf, par["jaw"]) ** 2))
    print(f"Bruit au repos : EOG horizontal {eog_h.std():.1f} µV | EOG vertical {eog_v.std():.1f} µV | EMG dents {emg:.1f} µV")
    if eog_h.std() > 30 or eog_v.std() > 30:
        say(AV, "bruit EOG élevé (> 30 µV) : vérifier le contact des électrodes et CMS/DRL à l'oreille, ou attendre que le gel se stabilise")
    else:
        say(OK, "bruit EOG au repos acceptable")
    if emg > 5:
        say(AV, f"EMG au repos {emg:.1f} µV : détendre la mâchoire / les sourcils, sinon le clic peut se déclencher seul")
    return eog_h.std(), eog_v.std()


def main():
    print(f"Appareil configuré : {config.DEVICE}")
    if config.DEVICE != "enobio":
        say(ER, "config.DEVICE n'est pas 'enobio'")
    x = verificar_fluxo()
    if x is not None:
        verificar_ruido(x)
    print()
    if problemas:
        print(f"{len(problemas)} erreur(s) : à résoudre avant de tester.")
        return 1
    print("Tout est prêt. Tester dans cet ordre :")
    print("  1) python mouse_ia.py --modelo modelo_X.pt --dry-run   (ne bouge pas la souris : vérifier dans le terminal que les directions suivent le regard)")
    print("  2) python mouse_ia.py --modelo modelo_X.pt             (bouge vraiment la souris ; F8 = pause, Échap = quitter)")
    print("Si le curseur est trop rapide : --vitesse 100. S'il avance sans que l'on regarde : --seuil-dir 0.5.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
