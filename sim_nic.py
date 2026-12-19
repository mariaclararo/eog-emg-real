"""
Faux NIC2 : publie un flux LSL « EEG » de 8 voies à 500 Hz (µV), pour tester le programme SANS l'Enobio.

    Terminal 1 :  python sim_nic.py
    Terminal 2 :  set EEG_DEVICE=enobio
                  python check_enobio.py
                  python live_view.py

Signal simulé (montage 5pads : heog = voie 0 − voie 1, veog = voie 2 − voie 3) :
  - bruit de fond de quelques µV sur les 8 voies
  - le regard alterne droite / gauche toutes les 3 s  (voie 0 ± 100 µV)
  - un « serrage de dents » de 0,2 s toutes les 5 s    (rafale de bruit large bande sur les voies 0 et 1)
Ce n'est PAS un vrai signal : il sert seulement à vérifier la chaîne pylsl → source → filtres.
"""

import time

import numpy as np

try:
    import pylsl
except ImportError:
    raise SystemExit("pylsl n'est pas installé :  pip install pylsl")

RATE, N_CH = 500, 8


def main():
    info = pylsl.StreamInfo("SimNIC-EEG", "EEG", N_CH, RATE, "float32", "sim-nic")
    outlet = pylsl.StreamOutlet(info)
    rng = np.random.default_rng(0)
    print(f"Flux LSL « SimNIC-EEG » publié ({N_CH} voies, {RATE} Hz). Ctrl+C pour arrêter.")
    n, t0 = 0, time.time()
    try:
        while True:
            due = int((time.time() - t0) * RATE)
            if due <= n:
                time.sleep(0.005)
                continue
            idx = np.arange(n, due)
            t = idx / RATE
            x = rng.normal(0, 3, (len(idx), N_CH))
            x[:, 0] += np.where((t // 3) % 2 == 0, 100.0, -100.0)          # EOG horizontal
            burst = (t % 5) < 0.2                                          # EMG des dents
            x[burst, 0] += rng.normal(0, 80, burst.sum())
            x[burst, 1] += rng.normal(0, 80, burst.sum())
            outlet.push_chunk(x.astype(np.float32).tolist())
            n = due
    except KeyboardInterrupt:
        print("arrêt")


if __name__ == "__main__":
    main()
