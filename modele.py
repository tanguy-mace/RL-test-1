"""Modèle PyTorch 1v1 Self-Play + sauvegarde / chargement / inférence (contrat RL Forge).

Architecture : MLP (94 -> 512 -> 512 -> 256 -> 90) 100 % compatible avec `DiscreteFF` de
`rlgym-learn` pour l'entraînement GPU et autonome sur CPU pour la Vue 3D Live de RL Forge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

import config
from env_jeu import NB_ACTIONS, TAILLE_OBSERVATION


class MonModele(nn.Module):
    """Réseau de politique partagé pour le 1v1 Self-Play (Bleu & Orange utilisent le même réseau)."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        nb_actions: int = NB_ACTIONS,
        couches_cachees: Tuple[int, ...] = config.COUCHES_CACHEES,
    ) -> None:
        super().__init__()
        couches: list[nn.Module] = []
        precedente = taille_entree
        for taille in couches_cachees:
            couches.append(nn.Linear(precedente, taille))
            couches.append(nn.ReLU())
            precedente = taille
        couches.append(nn.Linear(precedente, nb_actions))
        couches.append(nn.Softmax(dim=-1))

        # Même attribut `model` que DiscreteFF -> state_dict 100 % compatible sans conversion
        self.model = nn.Sequential(*couches)
        self.taille_entree = taille_entree
        self.nb_actions = nb_actions
        self.couches_cachees = tuple(couches_cachees)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model(obs)


def sauvegarder_modele(
    modele: Any,
    chemin: Path | str = config.CHEMIN_MODELE,
    infos: Dict[str, Any] | None = None,
) -> Path:
    """Export atomique (`exports/model.pt`) utilisable à chaud par la Vue 3D de RL Forge."""
    dest = Path(chemin)
    dest.parent.mkdir(parents=True, exist_ok=True)

    state_dict = modele.state_dict() if hasattr(modele, "state_dict") else modele
    poids_cpu = {k: v.detach().cpu().float() for k, v in state_dict.items()}
    couches = getattr(modele, "couches_cachees", config.COUCHES_CACHEES)

    paquet = {
        "state_dict": poids_cpu,
        "taille_entree": TAILLE_OBSERVATION,
        "nb_actions": NB_ACTIONS,
        "couches_cachees": tuple(couches),
        "infos": infos or {},
    }

    tmp = dest.with_suffix(".pt.tmp")
    torch.save(paquet, tmp)
    tmp.replace(dest)
    return dest


def charger_modele(
    chemin: Path | str = config.CHEMIN_MODELE,
    device: str = "cpu",
) -> Tuple[MonModele, Dict[str, Any]]:
    """Charge `exports/model.pt` sur CPU ou GPU et retourne `(modele, infos)`."""
    paquet = torch.load(Path(chemin), map_location=device, weights_only=False)
    modele = MonModele(
        taille_entree=int(paquet["taille_entree"]),
        nb_actions=int(paquet["nb_actions"]),
        couches_cachees=tuple(paquet["couches_cachees"]),
    ).to(device)
    modele.load_state_dict(paquet["state_dict"])
    modele.eval()
    return modele, dict(paquet.get("infos", {}))


@torch.no_grad()
def choisir_action(
    modele: MonModele,
    obs: np.ndarray,
    deterministe: bool = True,
) -> np.ndarray:
    """Inférence d'un agent : `obs (94,)` -> action `np.ndarray([idx], dtype=int64)`."""
    device = next(modele.parameters()).device
    t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
    probs = modele(t).squeeze(0)
    if deterministe:
        idx = int(torch.argmax(probs).item())
    else:
        idx = int(torch.multinomial(probs, num_samples=1).item())
    return np.array([idx], dtype=np.int64)
