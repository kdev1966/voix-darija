"""Enchaîner des sessions Kaggle : faut-il relancer après une session terminée ?

La décision ne lit que metriques.json, écrit par le notebook à la fin de chaque
session : {"epochs_cible", "phrases", "fin", "sessions": [{"fin",
"epochs_faites", "val_mel_meilleur", ...}, ...]} (une entrée par session, la
dernière en dernier ; l'historique passe d'une session à l'autre par le
dataset de reprise).
"""
from __future__ import annotations

from dataclasses import dataclass

CONTINUER, CIBLE, PLATEAU, BLOQUE = "continuer", "cible", "plateau", "bloque"


@dataclass(frozen=True)
class Decision:
    suite: str        # CONTINUER, CIBLE, PLATEAU ou BLOQUE
    raison: str


def sessions_sans_progres(meilleurs: list[float], progres_min: float) -> int:
    """Nombre de sessions finales de suite où le meilleur val_mel a gagné
    moins de `progres_min` (relatif) sur le meilleur des sessions d'avant."""
    n = 0
    for i in range(len(meilleurs) - 1, 0, -1):
        avant = min(meilleurs[:i])
        gain = (avant - meilleurs[i]) / avant if avant > 0 else 0.0
        if gain >= progres_min:
            break
        n += 1
    return n


def decider(metriques: dict, epochs_cible: int, progres_min: float, patience: int) -> Decision:
    sessions = metriques.get("sessions") or []
    if not sessions:
        return Decision(BLOQUE, "metriques.json ne contient aucune session")
    derniere = sessions[-1]
    faites = int(derniere.get("epochs_faites") or 0)
    if faites >= epochs_cible:
        return Decision(CIBLE, f"{faites} epochs faites, cible {epochs_cible} atteinte")
    if len(sessions) >= 2 and faites <= int(sessions[-2].get("epochs_faites") or 0):
        # Garde-fou : relancer brûlerait le quota GPU sans rien apprendre.
        return Decision(BLOQUE, f"la dernière session n'a fait avancer aucune epoch ({faites})")
    meilleurs = [s["val_mel_meilleur"] for s in sessions if s.get("val_mel_meilleur") is not None]
    sans_progres = sessions_sans_progres(meilleurs, progres_min)
    valeurs = " → ".join(f"{v:.4f}" for v in meilleurs[-(patience + 1):]) or "inconnu"
    if patience > 0 and sans_progres >= patience:
        return Decision(PLATEAU, f"val_mel ne progresse plus : {valeurs} "
                                 f"(moins de {progres_min:.0%} de gain sur {sans_progres} session(s))")
    return Decision(CONTINUER, f"{faites}/{epochs_cible} epochs, meilleur val_mel {valeurs}")
