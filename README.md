# Souris mains libres : Enobio + IA (EOG / EMG)

Le regard (EOG) déplace le curseur en mode « joystick » et les dents / sourcils font les clics, à partir d'un réseau de
neurones (CNN, LSTM, CNN+LSTM, LSTM-EOG, Hybride). Matériel : Neuroelectrics Enobio 8 (NIC2, flux LSL).

## Ordre d'utilisation (PowerShell, dans ce dossier)
1. `python check_enobio.py` puis `python preparar_teste.py` : vérifient le flux LSL et le bruit des électrodes.
2. `python gravar_sync.py --nome maria --sessao 1` : enregistre une session (`dados/*.npz`, ~6,5 min).
3. `python montar_base.py dados/*.npz` : construit `base.npz` (spectrogrammes, séquences, étiquettes).
4. Entraînement sur Google Colab (GPU) : `ml/treino_lstm_eog.ipynb`. La dernière cellule exporte `modelo_*.pt`.
5. `python mouse_ia.py --modelo modelo_Hybride.pt --dry-run --so-olhar` (sans bouger la souris), puis sans `--dry-run`.
   Échap = quitter, F8 = pause.

## Fichiers
| Fichier | Rôle |
|---|---|
| `gravar_sync.py`, `camera.py` | enregistrement guidé (Enobio + caméra MediaPipe) |
| `montar_base.py` | construit `base.npz` à partir des enregistrements |
| `mouse_ia.py`, `mouse_control.py`, `ml/tempo_real.py` | contrôle de la souris en temps réel par le réseau |
| `ml/modelos.py`, `ml/normalisation.py`, `ml/features.py` | réseaux, normalisation par session, spectrogrammes |
| `ml/treino_lstm_eog.ipynb` | comparaison des modèles et export |
| `config.py`, `dsp.py`, `source.py` | paramètres, filtrage, sources de signal |
| `simular_sessao.py`, `sim_nic.py` | sessions simulées (calibrées sur les enregistrements réels), flux LSL factice |
| `ml/test_ml.py` | test de bout en bout des réseaux (données factices) |

Les données (`dados/`, `base.npz`) et les modèles (`*.pt`) ne sont pas dans le dépôt : à partager via Drive.
Les sessions issues de `simular_sessao.py` sont SIMULÉES : à le mentionner dans tout résultat.
