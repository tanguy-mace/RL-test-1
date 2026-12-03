"""Architecture ResNet-MLP (LayerNorm + SiLU + Skip Connections) pour RL-test-1 v2.

Pourquoi ResNet-MLP + LayerNorm + SiLU au lieu d'un MLP ReLU classique :
  - Garde une plasticité intacte sur plusieurs centaines de millions / milliards de steps
    (aucune « mort des neurones ReLU » lors des transitions de curriculum P1 -> P5).
  - Normalise nativement les 115 features sur GPU (`LayerNorm`) sans ralentir le CPU
    et avec une cohérence 100 % identique en inférence 3D et en PFSP.
  - Exporte la table des 92 actions (avec stalls) dans `exports/model.pt` pour RL Forge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.utils import probs_to_logits

import config
from env_jeu import NB_ACTIONS, TABLE_ACTIONS_92, TAILLE_OBSERVATION


class BlocResNet(nn.Module):
    """Bloc résiduel Pre-Norm : x + Linear(SiLU(Linear(LayerNorm(x))))."""

    def __init__(self, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, dtype=dtype)
        self.fc1 = nn.Linear(dim, dim, dtype=dtype)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class TroncResNet(nn.Module):
    """Tronc commun : LayerNorm(obs) -> Linear -> SiLU -> N × BlocResNet -> LayerNorm."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        dim: int = config.RESNET_DIM,
        nb_blocs: int = config.RESNET_BLOCS,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(taille_entree, dtype=dtype)
        self.in_proj = nn.Linear(taille_entree, dim, dtype=dtype)
        self.in_act = nn.SiLU()
        self.blocs = nn.ModuleList([BlocResNet(dim, dtype=dtype) for _ in range(nb_blocs)])
        self.out_norm = nn.LayerNorm(dim, dtype=dtype)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.in_act(self.in_proj(self.in_norm(obs)))
        for bloc in self.blocs:
            h = bloc(h)
        return self.out_norm(h)


class MonModele(nn.Module):
    """Politique ResNet-MLP autonome : obs (115,) -> probabilités sur les 92 actions (+ stalls)."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        nb_actions: int = NB_ACTIONS,
        dim: int = config.RESNET_DIM,
        nb_blocs: int = config.RESNET_BLOCS,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.tronc = TroncResNet(taille_entree=taille_entree, dim=dim, nb_blocs=nb_blocs, dtype=dtype)
        self.tete = nn.Linear(dim, nb_actions, dtype=dtype)
        self.softmax = nn.Softmax(dim=-1)
        self.taille_entree = taille_entree
        self.nb_actions = nb_actions
        self.dim = dim
        self.nb_blocs = nb_blocs

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        probs = self.softmax(self.tete(self.tronc(obs)))
        return torch.clamp(probs, min=1e-11, max=1.0)


def creer_resnet_actor_critic(
    obs_dim: int,
    n_actions: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """Fabrique les wrappers `Actor` et `Critic` compatibles `rlgym-learn` autour de notre ResNet-MLP."""
    from rlgym_learn_algos.ppo import Actor, Critic

    class ResNetActor(Actor[str, np.ndarray, np.ndarray]):
        def __init__(self) -> None:
            super().__init__()
            self.device = device
            self.dtype = dtype
            self.net = MonModele(
                taille_entree=obs_dim,
                nb_actions=n_actions,
                dim=config.RESNET_DIM,
                nb_blocs=config.RESNET_BLOCS,
                dtype=dtype,
            ).to(device)

        def get_output(self, obs_list: Sequence[np.ndarray] | torch.Tensor) -> torch.Tensor:
            if isinstance(obs_list, torch.Tensor):
                obs = obs_list.to(device=self.device, dtype=self.dtype)
            else:
                obs = torch.as_tensor(np.asarray(obs_list), dtype=self.dtype, device=self.device)
            return self.net(obs)

        def get_actions(
            self,
            agent_id_list: Sequence[str],
            obs_list: Sequence[np.ndarray] | torch.Tensor,
            **kwargs: Any,
        ) -> Tuple[Iterable[np.ndarray], torch.Tensor]:
            probs = self.get_output(obs_list)
            if kwargs.get("deterministic"):
                action = probs.detach().cpu().numpy().argmax(axis=-1).reshape(-1, 1)
                return action, torch.zeros(len(action), dtype=self.dtype)
            action = torch.multinomial(probs, 1, True)
            log_prob = torch.log(probs).gather(-1, action)
            return action.cpu().numpy(), log_prob.squeeze(-1).to(device="cpu", non_blocking=True)

        def get_backprop_data(
            self,
            agent_id_list: Sequence[str],
            obs_list: Sequence[np.ndarray] | torch.Tensor,
            action_list: Sequence[np.ndarray] | torch.Tensor,
            **kwargs: Any,
        ):
            probs = self.get_output(obs_list)
            if isinstance(action_list, torch.Tensor):
                actions_tensor = action_list.to(device=self.device, dtype=torch.int64)
            else:
                actions_tensor = torch.as_tensor(np.asarray(action_list), dtype=torch.int64, device=self.device)
            if actions_tensor.ndim == 1:
                actions_tensor = actions_tensor.unsqueeze(-1)
            logits = probs_to_logits(probs)
            logits = torch.clamp(logits, min=torch.finfo(logits.dtype).min)
            entropy = -(logits * probs).sum(dim=-1)
            action_logits = logits.gather(-1, actions_tensor)
            return action_logits, entropy.mean()

    class ResNetCritic(Critic[str, np.ndarray]):
        def __init__(self) -> None:
            super().__init__()
            self.device = device
            self.dtype = dtype
            self.tronc = TroncResNet(
                taille_entree=obs_dim,
                dim=config.RESNET_DIM,
                nb_blocs=config.RESNET_BLOCS,
                dtype=dtype,
            ).to(device)
            self.tete = nn.Linear(config.RESNET_DIM, 1, dtype=dtype).to(device)

        def forward(
            self,
            agent_id_list: Sequence[str],
            obs_list: Sequence[np.ndarray] | torch.Tensor,
        ) -> torch.Tensor:
            if isinstance(obs_list, torch.Tensor):
                obs = obs_list.to(device=self.device, dtype=self.dtype)
            else:
                obs = torch.as_tensor(np.asarray(obs_list), dtype=self.dtype, device=self.device)
            return self.tete(self.tronc(obs))

    return ResNetActor(), ResNetCritic()


def sauvegarder_modele(
    modele: Any,
    chemin: Path | str = config.CHEMIN_MODELE,
    infos: Dict[str, Any] | None = None,
) -> Path:
    """Export atomique (`exports/model.pt`) autonome pour RL Forge (Vue 3D Live) & évaluation CPU."""
    dest = Path(chemin)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Supporte à la fois `MonModele` direct et `ResNetActor` (qui possède `.net`)
    net = modele.net if hasattr(modele, "net") else modele
    state_dict = net.state_dict() if hasattr(net, "state_dict") else net
    poids_cpu = {k: v.detach().cpu().float() for k, v in state_dict.items()}

    paquet = {
        "architecture": "resnet_mlp_v2",
        "state_dict": poids_cpu,
        "taille_entree": getattr(net, "taille_entree", TAILLE_OBSERVATION),
        "nb_actions": getattr(net, "nb_actions", NB_ACTIONS),
        "dim": getattr(net, "dim", config.RESNET_DIM),
        "nb_blocs": getattr(net, "nb_blocs", config.RESNET_BLOCS),
        "table_actions": TABLE_ACTIONS_92.tolist(),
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
        dim=int(paquet.get("dim", config.RESNET_DIM)),
        nb_blocs=int(paquet.get("nb_blocs", config.RESNET_BLOCS)),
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
    """Inférence d'un agent : `obs (115,)` -> action `np.ndarray([idx], dtype=int64)`."""
    device = next(modele.parameters()).device
    t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
    probs = modele(t).squeeze(0)
    if deterministe:
        idx = int(torch.argmax(probs).item())
    else:
        idx = int(torch.multinomial(probs, num_samples=1).item())
    return np.array([idx], dtype=np.int64)
