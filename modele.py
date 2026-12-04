"""Architecture ResNet-MLP (LayerNorm + SiLU + Skip Connections) pour RL-test-1 v2.

Ce fichier contient tout ce qui touche au réseau de neurones :
  1. Les briques PyTorch (`BlocResNet`, `TroncResNet`, `MonModele`).
  2. Les wrappers `Actor` et `Critic` attendus par `rlgym-learn` (`creer_resnet_actor_critic`).
  3. Les 3 fonctions du contrat RL Forge (`sauvegarder_modele`, `charger_modele`, `choisir_action`).
"""

from __future__ import annotations  # Autorise les annotations de types modernes (ex. Path | str)

from pathlib import Path                            # Gestion portable des chemins de fichiers
from typing import Any, Dict, Iterable, Sequence, Tuple  # Annotations de types Python

import numpy as np                                  # Manipulation des vecteurs d'observations / actions
import torch                                        # Framework de Deep Learning PyTorch
import torch.nn as nn                               # Modules de couches de neurones (Linear, LayerNorm, SiLU...)
from torch.distributions.utils import probs_to_logits  # Conversion probabilités -> log-probabilités (logits)

import config                                       # Constantes globales (RESNET_DIM, RESNET_BLOCS, CHEMIN_MODELE...)
from env_jeu import NB_ACTIONS, TABLE_ACTIONS_92, TAILLE_OBSERVATION  # Dimensions entrée/sortie et table des 92 actions


class BlocResNet(nn.Module):
    """Bloc résiduel Pre-Norm : x + Linear(SiLU(Linear(LayerNorm(x)))).

    La connexion résiduelle (`x + ...`) permet au gradient de circuler librement
    même dans un réseau profond, évitant la perte de plasticité sur des centaines de M steps.
    """

    def __init__(self, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()                          # Initialise la classe parente nn.Module
        self.norm = nn.LayerNorm(dim, dtype=dtype)  # Normalise les `dim` activations avant les couches linéaires (Pre-Norm)
        self.fc1 = nn.Linear(dim, dim, dtype=dtype) # Première projection linéaire (dim -> dim)
        self.act = nn.SiLU()                        # Activation lisse SiLU (x * sigmoid(x)) : évite les neurones morts ReLU
        self.fc2 = nn.Linear(dim, dim, dtype=dtype) # Seconde projection linéaire (dim -> dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Passe x dans LayerNorm -> fc1 -> SiLU -> fc2 puis additionne l'entrée x (skip connection)
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class TroncResNet(nn.Module):
    """Tronc commun d'extraction de caractéristiques utilisé (avec des poids SÉPARÉS) par Actor et Critic.

    Flux : obs (115) -> LayerNorm -> Linear(115->512) -> SiLU -> 3×BlocResNet(512) -> LayerNorm(512).
    """

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,    # Taille du vecteur d'observation en entrée (115)
        dim: int = config.RESNET_DIM,               # Dimension interne cachée (512)
        nb_blocs: int = config.RESNET_BLOCS,        # Nombre de blocs résiduels empilés (3)
        dtype: torch.dtype = torch.float32,         # Précision numérique des tenseurs (float32)
    ) -> None:
        super().__init__()                          # Initialise nn.Module
        self.in_norm = nn.LayerNorm(taille_entree, dtype=dtype)  # Normalisation d'entrée sur les 115 features
        self.in_proj = nn.Linear(taille_entree, dim, dtype=dtype)  # Projette l'observation 115D vers l'espace latent 512D
        self.in_act = nn.SiLU()                     # Non-linéarité après la projection d'entrée
        self.blocs = nn.ModuleList([BlocResNet(dim, dtype=dtype) for _ in range(nb_blocs)])  # Liste enregistrée des 3 blocs ResNet
        self.out_norm = nn.LayerNorm(dim, dtype=dtype)  # Normalisation finale avant la tête Actor ou Critic

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.in_act(self.in_proj(self.in_norm(obs)))  # Encodage initial de l'observation (batch, 115) -> (batch, 512)
        for bloc in self.blocs:                     # Traverse séquentiellement chaque bloc résiduel
            h = bloc(h)                             # Met à jour la représentation latente `h`
        return self.out_norm(h)                     # Retourne le vecteur latent normalisé (batch, 512)


class MonModele(nn.Module):
    """Politique (Actor) ResNet-MLP autonome : obs (115,) -> probabilités sur les 92 actions (+ stalls)."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,    # Nombre de flottants en entrée (115)
        nb_actions: int = NB_ACTIONS,               # Nombre d'actions discrètes possibles (92)
        dim: int = config.RESNET_DIM,               # Largeur du tronc ResNet (512)
        nb_blocs: int = config.RESNET_BLOCS,        # Profondeur en blocs résiduels (3)
        dtype: torch.dtype = torch.float32,         # Type de flottants (float32)
    ) -> None:
        super().__init__()                          # Initialise nn.Module
        self.tronc = TroncResNet(taille_entree=taille_entree, dim=dim, nb_blocs=nb_blocs, dtype=dtype)  # Extracteur de features
        self.tete = nn.Linear(dim, nb_actions, dtype=dtype)  # Couche finale produisant 1 score (logit) par action (512 -> 92)
        self.softmax = nn.Softmax(dim=-1)           # Convertit les 92 scores en distribution de probabilités sommant à 1
        self.taille_entree = taille_entree          # Sauvegardé comme attribut pour l'export .pt
        self.nb_actions = nb_actions                # Sauvegardé comme attribut pour l'export .pt
        self.dim = dim                              # Sauvegardé comme attribut pour l'export .pt
        self.nb_blocs = nb_blocs                    # Sauvegardé comme attribut pour l'export .pt

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        probs = self.softmax(self.tete(self.tronc(obs)))  # Calcule les probabilités des 92 actions
        return torch.clamp(probs, min=1e-11, max=1.0)     # Empêche les zéros exacts (évite log(0) = -inf en PPO)


def creer_resnet_actor_critic(
    obs_dim: int,                                   # Dimension d'observation fournie par l'environnement (115)
    n_actions: int,                                 # Nombre d'actions discrètes (92)
    dtype: torch.dtype,                             # Type numérique demandé par rlgym-learn
    device: torch.device,                           # Périphérique cible ("cuda:0" ou "cpu")
):
    """Fabrique les wrappers `Actor` et `Critic` compatibles `rlgym-learn` autour de notre ResNet-MLP.

    Actor et Critic possèdent deux troncs INDÉPENDANTS (aucun poids partagé) afin que les
    grands gradients de la fonction de valeur ne perturbent jamais la politique apprise.
    """
    from rlgym_learn_algos.ppo import Actor, Critic # Import local pour garder modele.py léger côté viewer CPU

    class ResNetActor(Actor[str, np.ndarray, np.ndarray]):
        """Enveloppe `MonModele` pour exposer les méthodes `get_actions` et `get_backprop_data` à PPO."""

        def __init__(self) -> None:
            super().__init__()                      # Initialise la classe de base Actor
            self.device = device                    # Mémorise le device GPU/CPU
            self.dtype = dtype                      # Mémorise le dtype
            self.net = MonModele(                   # Instancie le réseau de politique ResNet-MLP
                taille_entree=obs_dim,
                nb_actions=n_actions,
                dim=config.RESNET_DIM,
                nb_blocs=config.RESNET_BLOCS,
                dtype=dtype,
            ).to(device)                            # Transfère tous les paramètres du modèle sur le GPU/CPU

        def get_output(self, obs_list: Sequence[np.ndarray] | torch.Tensor) -> torch.Tensor:
            # Convertit la liste d'observations numpy (ou tenseur déjà formé) en tenseur sur GPU
            if isinstance(obs_list, torch.Tensor):
                obs = obs_list.to(device=self.device, dtype=self.dtype)
            else:
                obs = torch.as_tensor(np.asarray(obs_list), dtype=self.dtype, device=self.device)
            return self.net(obs)                    # Passe avant -> probabilités de forme (batch, 92)

        def get_actions(
            self,
            agent_id_list: Sequence[str],           # Identifiants des agents du batch (requis par l'interface rlgym-learn)
            obs_list: Sequence[np.ndarray] | torch.Tensor,  # Observations du batch courant
            **kwargs: Any,                          # Options éventuelles (ex. deterministic=True)
        ) -> Tuple[Iterable[np.ndarray], torch.Tensor]:
            """Appelé pendant la collecte d'expérience : choisit une action et retourne sa log-probabilité."""
            probs = self.get_output(obs_list)       # Calcule les probabilités des 92 actions
            if kwargs.get("deterministic"):         # Mode déterministe (argmax pur, sans tirage aléatoire)
                action = probs.detach().cpu().numpy().argmax(axis=-1).reshape(-1, 1)  # Index de la meilleure action
                return action, torch.zeros(len(action), dtype=self.dtype)             # Log-prob factice à 0
            action = torch.multinomial(probs, 1, True)  # Tire 1 action selon la distribution de probabilités (exploration)
            log_prob = torch.log(probs).gather(-1, action)  # Extrait log(pi(a|s)) pour l'action choisie (ratio PPO)
            return action.cpu().numpy(), log_prob.squeeze(-1).to(device="cpu", non_blocking=True)  # Renvoie sur CPU

        def get_backprop_data(
            self,
            agent_id_list: Sequence[str],           # Identifiants des agents du minibatch
            obs_list: Sequence[np.ndarray] | torch.Tensor,  # Observations du minibatch PPO
            action_list: Sequence[np.ndarray] | torch.Tensor,  # Actions qui avaient été jouées
            **kwargs: Any,
        ):
            """Appelé pendant la mise à jour PPO : recalcule log_prob(action) et l'entropie avec gradients."""
            probs = self.get_output(obs_list)       # Recalcule les probabilités courantes avec le graphe de gradients actif
            if isinstance(action_list, torch.Tensor):
                actions_tensor = action_list.to(device=self.device, dtype=torch.int64)  # Index entiers sur GPU
            else:
                actions_tensor = torch.as_tensor(np.asarray(action_list), dtype=torch.int64, device=self.device)
            if actions_tensor.ndim == 1:            # Force la forme (batch, 1) attendue par gather()
                actions_tensor = actions_tensor.unsqueeze(-1)
            logits = probs_to_logits(probs)         # Convertit probs en log-probabilités (logits normalisés)
            logits = torch.clamp(logits, min=torch.finfo(logits.dtype).min)  # Évite -inf numérique
            entropy = -(logits * probs).sum(dim=-1) # Entropie de Shannon H(pi) = -sum(p * log(p)) pour chaque état
            action_logits = logits.gather(-1, actions_tensor)  # Extrait log(pi_new(a|s)) pour chaque action du minibatch
            return action_logits, entropy.mean()    # Retourne log-probs et entropie moyenne au learner PPO

    class ResNetCritic(Critic[str, np.ndarray]):
        """Fonction de valeur V(s) : estime la somme actualisée des récompenses futures attendues."""

        def __init__(self) -> None:
            super().__init__()                      # Initialise la classe de base Critic
            self.device = device                    # Mémorise le device
            self.dtype = dtype                      # Mémorise le dtype
            self.tronc = TroncResNet(               # Tronc ResNet DÉDIÉ au Critic (poids séparés de l'Actor)
                taille_entree=obs_dim,
                dim=config.RESNET_DIM,
                nb_blocs=config.RESNET_BLOCS,
                dtype=dtype,
            ).to(device)
            self.tete = nn.Linear(config.RESNET_DIM, 1, dtype=dtype).to(device)  # Tête scalaire : 512 -> 1 valeur V(s)

        def forward(
            self,
            agent_id_list: Sequence[str],           # Identifiants des agents (interface rlgym-learn)
            obs_list: Sequence[np.ndarray] | torch.Tensor,  # Observations du batch
        ) -> torch.Tensor:
            if isinstance(obs_list, torch.Tensor):  # Conversion en tenseur sur GPU si nécessaire
                obs = obs_list.to(device=self.device, dtype=self.dtype)
            else:
                obs = torch.as_tensor(np.asarray(obs_list), dtype=self.dtype, device=self.device)
            return self.tete(self.tronc(obs))       # Retourne la valeur estimée V(s) de forme (batch, 1)

    return ResNetActor(), ResNetCritic()            # Retourne la paire (Actor, Critic) à entrainer.py


def sauvegarder_modele(
    modele: Any,                                    # Instance `ResNetActor`, `MonModele` ou `state_dict`
    chemin: Path | str = config.CHEMIN_MODELE,      # Chemin cible (par défaut exports/model.pt)
    infos: Dict[str, Any] | None = None,            # Métadonnées libres (timesteps, taux_buts_pct, phase...)
) -> Path:
    """Export atomique (`exports/model.pt`) autonome pour RL Forge (Vue 3D Live) & évaluation CPU."""
    dest = Path(chemin)                             # Convertit en objet Path
    dest.parent.mkdir(parents=True, exist_ok=True)  # Crée le dossier exports/ s'il n'existe pas encore

    net = modele.net if hasattr(modele, "net") else modele              # Récupère MonModele si on a passé ResNetActor
    state_dict = net.state_dict() if hasattr(net, "state_dict") else net  # Extrait le dictionnaire des poids
    poids_cpu = {k: v.detach().cpu().float() for k, v in state_dict.items()}  # Copie sur CPU en fp32 (portable sans GPU)

    paquet = {                                      # Dictionnaire auto-descriptif sauvegardé dans le .pt
        "architecture": "resnet_mlp_v2",            # Identifiant d'architecture
        "state_dict": poids_cpu,                    # Tous les poids des couches PyTorch
        "taille_entree": getattr(net, "taille_entree", TAILLE_OBSERVATION),  # 115
        "nb_actions": getattr(net, "nb_actions", NB_ACTIONS),                # 92
        "dim": getattr(net, "dim", config.RESNET_DIM),                       # 512
        "nb_blocs": getattr(net, "nb_blocs", config.RESNET_BLOCS),           # 3
        "table_actions": TABLE_ACTIONS_92.tolist(), # Sauvegarde la table des 92 actions pour référence
        "infos": infos or {},                       # Métriques affichées dans le HUD de RL Forge
    }

    tmp = dest.with_suffix(".pt.tmp")               # Écrit d'abord dans un fichier temporaire
    torch.save(paquet, tmp)                         # Sérialise le paquet complet sur disque
    tmp.replace(dest)                               # Remplacement atomique : le viewer 3D ne lit jamais un fichier incomplet
    return dest                                     # Retourne le chemin final sauvegardé


def charger_modele(
    chemin: Path | str = config.CHEMIN_MODELE,      # Chemin du .pt à charger
    device: str = "cpu",                            # RL Forge appelle toujours cette fonction avec device="cpu"
) -> Tuple[MonModele, Dict[str, Any]]:
    """Charge `exports/model.pt` sur CPU ou GPU et retourne `(modele, infos)` (contrat RL Forge)."""
    paquet = torch.load(Path(chemin), map_location=device, weights_only=False)  # Lit le fichier .pt sur le device demandé
    modele = MonModele(                             # Reconstruit exactement la même architecture depuis les métadonnées
        taille_entree=int(paquet["taille_entree"]),
        nb_actions=int(paquet["nb_actions"]),
        dim=int(paquet.get("dim", config.RESNET_DIM)),
        nb_blocs=int(paquet.get("nb_blocs", config.RESNET_BLOCS)),
    ).to(device)
    modele.load_state_dict(paquet["state_dict"])    # Injecte les poids entraînés dans le réseau
    modele.eval()                                   # Passe en mode évaluation (désactive dropout/train behavior)
    return modele, dict(paquet.get("infos", {}))    # Retourne le modèle prêt + ses métadonnées


@torch.no_grad()                                    # Désactive le calcul des gradients (inférence plus rapide et sans fuite RAM)
def choisir_action(
    modele: MonModele,                              # Modèle chargé par `charger_modele()`
    obs: np.ndarray,                                # Vecteur d'observation d'une seule voiture : forme (115,)
    deterministe: bool = True,                      # True = action la plus probable (argmax) ; False = tirage aléatoire
) -> np.ndarray:
    """Inférence d'un agent : `obs (115,)` -> action `np.ndarray([idx], dtype=int64)` (contrat RL Forge)."""
    device = next(modele.parameters()).device       # Détecte automatiquement sur quel device (CPU/GPU) vit le modèle
    t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)  # Forme (1, 115) sur le bon device
    probs = modele(t).squeeze(0)                    # Passe avant -> vecteur de 92 probabilités de forme (92,)
    if deterministe:
        idx = int(torch.argmax(probs).item())       # Choisit l'index de l'action ayant la plus forte probabilité
    else:
        idx = int(torch.multinomial(probs, num_samples=1).item())  # Échantillonne une action selon les probabilités
    return np.array([idx], dtype=np.int64)          # Retourne un tableau 1D int64 attendu par le parseur d'actions RLGym
