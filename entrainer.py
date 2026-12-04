"""Entraînement PPO 1v1 Self-Play v2 : ResNet-MLP + PFSP Opponent Pool + Schedule LR/Entropie + 5 × 20 %.

C'est le point d'entrée lancé par RL Forge (`--n-proc`, `--minutes`, `--run-name`).
Structure du fichier :
  1. `action_bot_chaser`         : mini bot scripté agressif (6 % des matchs, empêche d'oublier la défense).
  2. `PFSPPoolPPOController`     : contrôleur PPO personnalisé qui fait affronter un pool d'anciens checkpoints
                                   gelés (25 % des matchs) en filtrant leurs transitions (PPO reste 100 % on-policy).
  3. `evaluer_self_play`         : évaluation périodique sur CPU (buts, vitesse, air-time, resets, axes).
  4. `SuiviCurriculum1v1`        : logger PPO pilotant le schedule cosinus LR/Entropie, les archives de phase,
                                   les snapshots PFSP, les exports 3D live et l'arrêt propre au temps cible.
  5. `reinitialiser_artefacts_zero` & `entrainer` : purge, export step 0 et lancement de `LearningCoordinator`.
"""

from __future__ import annotations  # Annotations de types modernes

import os                           # Variables d'environnement (threads BLAS + horloge curriculum)

# Limite les bibliothèques linéaires (NumPy/BLAS) à 1 thread par processus :
# indispensable quand 12+ workers tournent en parallèle, sinon les threads s'étouffent entre eux !
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse                     # Lecture des arguments CLI (--n-proc, --minutes, --run-name...)
import copy                         # `copy.deepcopy` pour figer une copie de l'Actor dans le pool PFSP
import json                         # Sérialisation JSON de l'historique et de l'état curriculum
import math                         # Cosinus utilisé par le schedule de LR et d'entropie
import shutil                       # Suppression récursive des anciens dossiers de checkpoints
import time                         # Chronométrage de la session (monotonic) et timestamps Unix
from collections.abc import Iterable, Mapping  # Types abstraits exigés par les signatures de rlgym-learn
from dataclasses import dataclass   # Structure légère `SnapshotAdversaire`
from typing import Any, Dict, List, Optional, Tuple, cast  # Annotations de types

import numpy as np                  # Tableaux numériques
import torch                        # PyTorch (GPU/CPU)
from pydantic import JsonValue      # Typage des kwargs d'optimiseurs dans rlgym-learn
from rlgym_learn import (
    BaseConfigModel,                # Configuration globale (sérialisation, graine aléatoire, limite de steps)
    EnvActionType,                  # Enum indiquant si une arène fait un STEP ou un RESET
    LearningCoordinator,            # Orchestrateur principal qui gère les workers CPU + la boucle PPO GPU
    LearningCoordinatorConfigModel, # Config racine regroupant Base + Process + AgentController
    ProcessConfigModel,             # Nombre de processus d'arènes en parallèle (`n_proc`)
    SerdeTypesModel,                # Types binaires utilisés en mémoire partagée (IPC rapide workers <-> GPU)
)
from rlgym_learn.pyany_serde import PyAnySerdeType  # Déclarateurs de types pour la mémoire partagée
from rlgym_learn_algos.ppo import (
    ActorCritic,                    # Interface abstraite regroupant Actor + Critic
    ExperienceBufferConfigModel,    # Taille du tampon d'expérience + config GAE
    GAETrajectoryProcessor,         # Calcule les avantages GAE (Generalized Advantage Estimation)
    GAETrajectoryProcessorConfigModel,  # Paramètres gamma, lambda, reward_clip
    NumpyExperienceBuffer,          # Buffer en RAM stockant les transitions avant la mise à jour PPO
    PPOAgentController,             # Contrôleur PPO standard de rlgym-learn (qu'on hérite pour ajouter PFSP)
    PPOAgentControllerConfigModel,  # Config du contrôleur (batch, save_every_ts, checkpoint_load_folder...)
    PPOAgentControllerData,         # Conteneur des métriques remontées après chaque itération PPO
    PPOLearnerConfigModel,          # Hyperparamètres de descente de gradient (epochs, minibatches, lr, ent_coef)
    PPOMetricsLogger,               # Classe de base pour logger les métriques PPO
    SeparateActorCritic,            # Regroupe un Actor et un Critic ayant des réseaux 100 % séparés
    log_actor_critic_parameter_counts,  # Affiche le tableau propre du nombre de paramètres au démarrage
)
from torch import device as _device # Type torch.device
from torch import dtype as _dtype   # Type torch.dtype
from torch.optim import Adam, Optimizer  # Optimiseur Adam pour mettre à jour les poids
from torch.utils.tensorboard import SummaryWriter  # Export des courbes au format TensorBoard dans runs/

import config                       # Toutes nos constantes
from env_jeu import NB_ACTIONS, TABLE_ACTIONS_92, TAILLE_OBSERVATION, creer_environnement  # Env & table d'actions
from modele import (                # Réseau ResNet + contrat RL Forge
    MonModele,
    charger_modele,
    choisir_action,
    creer_resnet_actor_critic,
    sauvegarder_modele,
)
from recompenses import MaRecompense, calculer_phase_curriculum, lire_progression_courante  # Curriculum & éval


# =============================================================================
# 1. BOT SCRIPTÉ AGRESSIF (6 % DES MATCHS — ANTI-OUBLI DÉFENSIF)
# =============================================================================
def _trouver_index_action(throttle: float, steer: float, boost: float, jump: float = 0.0) -> int:
    """Trouve dans `TABLE_ACTIONS_92` l'index (0..91) le plus proche des 8 contrôles manette voulus."""
    cible = np.array([throttle, steer, 0.0, steer, 0.0, jump, boost, 0.0], dtype=np.float32)  # Action souhaitée
    dists = np.sum((TABLE_ACTIONS_92 - cible) ** 2, axis=1)  # Distance euclidienne au carré avec chacune des 92 lignes
    return int(np.argmin(dists))                             # Retourne l'index de la ligne la plus proche


# Pré-calcule une seule fois les 6 primitives de conduite du bot chaser
_ACT_BOOST_STRAIGHT = _trouver_index_action(1.0, 0.0, 1.0)            # Tout droit avec boost
_ACT_BOOST_LEFT = _trouver_index_action(1.0, -1.0, 1.0)               # Tourne à gauche avec boost
_ACT_BOOST_RIGHT = _trouver_index_action(1.0, 1.0, 1.0)               # Tourne à droite avec boost
_ACT_DRIVE_LEFT = _trouver_index_action(1.0, -1.0, 0.0)               # Tourne serré à gauche sans boost
_ACT_DRIVE_RIGHT = _trouver_index_action(1.0, 1.0, 0.0)               # Tourne serré à droite sans boost
_ACT_JUMP_HIT = _trouver_index_action(1.0, 0.0, 1.0, jump=1.0)        # Saute pour frapper la balle de près


def action_bot_chaser(obs: np.ndarray) -> np.ndarray:
    """Bot chaser ultra-rapide qui fonce sur la balle (lit directement obs[71:76] calculé par MonObservation)."""
    dist_norm = float(np.linalg.norm(obs[71:74]))   # Distance normalisée voiture <-> balle
    dot_fwd = float(obs[74])                        # +1 si la balle est droit devant le nez de la voiture
    dot_right = float(obs[75])                      # > 0 si la balle est à droite, < 0 si à gauche
    if dot_fwd > 0.88 and dist_norm < 0.09:         # Balle alignée et très proche -> saut de frappe
        idx = _ACT_JUMP_HIT
    elif dot_fwd > 0.85:                            # Balle droit devant -> plein boost
        idx = _ACT_BOOST_STRAIGHT
    elif dot_right > 0.15:                          # Balle à droite -> tourne à droite (avec boost si devant)
        idx = _ACT_BOOST_RIGHT if dot_fwd > 0.2 else _ACT_DRIVE_RIGHT
    elif dot_right < -0.15:                         # Balle à gauche -> tourne à gauche (avec boost si devant)
        idx = _ACT_BOOST_LEFT if dot_fwd > 0.2 else _ACT_DRIVE_LEFT
    else:                                           # Balle exactement derrière -> demi-tour à droite
        idx = _ACT_BOOST_RIGHT
    return np.array([idx], dtype=np.int64)          # Format attendu par le parseur d'actions RLGym


# =============================================================================
# 2. CONTRÔLEUR PPO AVEC HISTORICAL OPPONENT POOL (PFSP)
# =============================================================================
@dataclass
class SnapshotAdversaire:
    """Représente un ancien checkpoint de l'Actor conservé gelé en VRAM comme adversaire historique."""

    modele: MonModele                               # Copie gelée du réseau (poids figés, `requires_grad=False`)
    steps: int                                      # Timestep auquel ce snapshot a été capturé
    wins: float = 1.0                               # Victoires de l'apprenant contre ce snapshot (prior Laplace 1/2 = 50 %)
    games: float = 2.0                              # Nombre de matchs décidés contre ce snapshot

    @property
    def win_rate_learner(self) -> float:
        """Taux de victoire actuel de notre IA contre cet ancien adversaire (dans [0, 1])."""
        return self.wins / max(self.games, 1.0)


class PFSPPoolPPOController(PPOAgentController):
    """Étend PPOAgentController avec un pool d'anciens checkpoints (PFSP) + le bot chaser.

    Pourquoi PFSP ? En self-play pur, l'IA peut « cycler » (oublier comment contrer un style simple
    qu'elle savait battre 2 h plus tôt). Ici :
      - 69 % des arènes : self-play pur (le modèle courant joue Bleu ET Orange).
      - 25 % des arènes : le modèle courant affronte un ancien snapshot tiré avec priorité p ∝ (1 - WR)² + 0.15.
      -  6 % des arènes : le modèle courant affronte le bot chaser scripté.
    Important : dans les matchs contre un adversaire gelé/scripté, seules les transitions de l'apprenant
    sont envoyées à PPO (0 % contamination off-policy).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)           # Initialise le contrôleur PPO parent
        self.pool: List[SnapshotAdversaire] = []    # Liste des snapshots gelés (max PFSP_TAILLE_POOL = 12)
        # Dictionnaire `{env_id: None}` (self-play pur) ou `{env_id: (opp_agent_id, slot_idx)}` (-1 = chaser)
        self._env_matchup: Dict[int, Optional[Tuple[str, int]]] = {}
        self._rng = np.random.default_rng(42)       # Générateur aléatoire pour tirer les adversaires
        self.chaser_wins: float = 1.0               # Compteur de victoires contre le bot chaser (prior 50 %)
        self.chaser_games: float = 2.0              # Compteur de matchs contre le bot chaser

    def ajouter_snapshot_pool(self, actor_net: MonModele, steps: int) -> None:
        """Clone l'Actor actuel, gèle ses poids et l'ajoute au pool PFSP."""
        snap_net = copy.deepcopy(actor_net).eval()  # Copie complète en mode évaluation
        for p in snap_net.parameters():             # Désactive le calcul des gradients (économise RAM & temps)
            p.requires_grad_(False)
        self.pool.append(SnapshotAdversaire(modele=snap_net, steps=steps))  # Ajoute le snapshot au pool
        if len(self.pool) > config.PFSP_TAILLE_POOL:  # Si le pool dépasse 12 snapshots
            # Supprime l'index 1 (et NON 0) pour garder à jamais le tout premier snapshot P1 + les 11 plus récents
            self.pool.pop(1)

    def resume_pfsp(self) -> str:
        """Retourne une courte chaîne de résumé pour les logs (taille du pool + taux de victoire)."""
        chaser_wr = 100.0 * self.chaser_wins / max(self.chaser_games, 1.0)
        if not self.pool:
            return f"pool=0 | vsChaser={chaser_wr:.0f}%"
        avg_wr = 100.0 * float(np.mean([s.win_rate_learner for s in self.pool]))
        return f"pool={len(self.pool)} (WR={avg_wr:.0f}%) | vsChaser={chaser_wr:.0f}%"

    def _tirer_matchup(self, agent_ids: List[str]) -> Optional[Tuple[str, int]]:
        """Choisit aléatoirement le type d'adversaire pour un nouvel épisode dans une arène."""
        if len(agent_ids) < 2:                      # Sécurité si moins de 2 voitures
            return None
        r = float(self._rng.random())               # Tirage uniforme dans [0, 1)
        opp_agent = str(agent_ids[int(self._rng.integers(0, len(agent_ids)))])  # Choisit aléatoirement Bleu ou Orange comme adversaire
        if r < config.PFSP_PROBA_BOT_SCRIPTE:       # 6 % -> adversaire = bot chaser scripté (slot -1)
            return (opp_agent, -1)
        if self.pool and r < config.PFSP_PROBA_BOT_SCRIPTE + config.PFSP_PROBA_HISTORIQUE:  # 25 % -> ancien snapshot PFSP
            # Pondération PFSP : plus notre win-rate contre un snapshot est bas, plus on l'affronte souvent !
            poids = np.array([(1.0 - s.win_rate_learner) ** 2 + 0.15 for s in self.pool], dtype=np.float64)
            poids /= poids.sum()                    # Normalise les poids en probabilités sommant à 1
            slot = int(self._rng.choice(len(self.pool), p=poids))  # Tire l'index du snapshot
            return (opp_agent, slot)
        return None                                 # 69 % -> self-play pur (les 2 voitures sont l'IA en cours d'entraînement)

    @torch.no_grad()                                # Pas de gradients pendant la phase de collecte d'expérience
    def get_actions(
        self, env_obs_data_dict: dict[int, tuple[list[str], list[np.ndarray]]]
    ) -> Mapping[int, Iterable[np.ndarray]]:
        """Calcule les actions de TOUTES les voitures actives sur toutes les arènes en parallèle."""
        # Si une arène vient de démarrer ou de reset, lui assigne un nouveau matchup
        for env_id, (agent_ids, _) in env_obs_data_dict.items():
            if env_id not in self._env_matchup:
                self._env_matchup[env_id] = self._tirer_matchup(agent_ids)

        learn_agents: List[str] = []                # Agents contrôlés par le modèle en cours d'entraînement
        learn_obs: List[np.ndarray] = []            # Leurs observations à passer en 1 batch GPU
        learn_map: List[Tuple[int, int]] = []       # Permet de replacer chaque action dans (env_id, index_local)

        # Regroupe les observations par snapshot historique afin de les inférer en batch sur GPU
        pool_batches: Dict[int, Tuple[List[Tuple[int, int]], List[np.ndarray]]] = {}
        env_actions: Dict[int, List[Optional[np.ndarray]]] = {}      # Actions finales renvoyées aux workers
        env_log_probs_slots: Dict[int, List[int]] = {}               # Index des log-probs des agents apprenants

        for env_id, (agent_ids, obs_list) in env_obs_data_dict.items():
            env_actions[env_id] = [None] * len(agent_ids)
            env_log_probs_slots[env_id] = []
            matchup = self._env_matchup.get(env_id)

            for idx, (ag, ob) in enumerate(zip(agent_ids, obs_list)):
                if matchup is not None and ag == matchup[0]:  # Cette voiture est l'adversaire gelé/scripté
                    slot = matchup[1]
                    if slot == -1:                  # Bot chaser scripté -> calcul instantané sur CPU
                        env_actions[env_id][idx] = action_bot_chaser(ob)
                    elif 0 <= slot < len(self.pool):# Snapshot historique -> ajouté au batch de son slot
                        entry = pool_batches.setdefault(slot, ([], []))
                        entry[0].append((env_id, idx))
                        entry[1].append(ob)
                    else:                           # Sécurité si le pool a changé -> joue en apprenant
                        learn_agents.append(ag)
                        learn_obs.append(ob)
                        learn_map.append((env_id, idx))
                        env_log_probs_slots[env_id].append(len(learn_map) - 1)
                else:                               # Voiture contrôlée par l'IA en cours d'entraînement
                    learn_agents.append(ag)
                    learn_obs.append(ob)
                    learn_map.append((env_id, idx))
                    env_log_probs_slots[env_id].append(len(learn_map) - 1)

        # 1. Inférence batchée GPU pour tous les agents apprenants + mémorisation de leurs log-probs pour PPO
        if learn_agents:
            actions_l, log_probs_l = self.learner.actor_critic.get_actions(learn_agents, learn_obs)
            if log_probs_l.dim() == 0:              # Sécurité si un seul agent dans le batch (tenseur 0D -> 1D)
                log_probs_l = log_probs_l.unsqueeze(0)
            lp_np = log_probs_l.cpu().numpy()       # Copie les log-probs sur CPU pour le buffer d'expérience
            actions_list = list(actions_l)
            for k, (env_id, local_idx) in enumerate(learn_map):  # Redistribue les actions dans chaque arène
                env_actions[env_id][local_idx] = actions_list[k]
            for env_id, indices in env_log_probs_slots.items():  # Stocke les log-probs correspondants pour PPO
                self.current_env_log_probs[env_id] = [lp_np[k] for k in indices]

        # 2. Inférence batchée GPU pour chaque snapshot historique sollicité sur ce step
        for slot, (targets, obs_batch) in pool_batches.items():
            snap_net = self.pool[slot].modele       # Réseau gelé du snapshot
            dev = next(snap_net.parameters()).device
            t_obs = torch.as_tensor(np.asarray(obs_batch), dtype=torch.float32, device=dev)
            probs = snap_net(t_obs)                 # Probabilités des 92 actions
            acts = torch.multinomial(probs, 1, True).cpu().numpy()  # Échantillonnage stochastique
            for k, (env_id, local_idx) in enumerate(targets):
                env_actions[env_id][local_idx] = acts[k]

        return cast(Mapping[int, Iterable[np.ndarray]], env_actions)

    def process_timestep_data(self, timestep_data: dict[int, tuple[list[Any], dict[str, Any] | None, Any]]) -> None:
        """Filtre les transitions avant de les envoyer au buffer PPO + met à jour les win-rates PFSP."""
        filtered: dict[int, tuple[list[Any], dict[str, Any] | None, Any]] = {}
        for env_id, (env_ts, shared_info, state_obj) in timestep_data.items():
            matchup = self._env_matchup.get(env_id)
            if matchup is None:                     # Self-play pur : les 2 voitures sont apprenantes -> on garde tout
                filtered[env_id] = (env_ts, shared_info, state_obj)
            else:
                opp_ag, slot = matchup              # Identifiant de l'adversaire gelé à exclure du buffer PPO
                kept = []
                for ts in env_ts:
                    if ts.agent_id != opp_ag:       # Ne garde QUE les transitions de l'agent apprenant !
                        kept.append(ts)
                        if ts.terminated:           # Un but vient de clôturer l'épisode -> met à jour le win-rate PFSP
                            if ts.reward > 15.0:    # Récompense > +15 -> notre IA a marqué (victoire)
                                if slot == -1:
                                    self.chaser_wins += 1.0
                                    self.chaser_games += 1.0
                                elif 0 <= slot < len(self.pool):
                                    self.pool[slot].wins += 1.0
                                    self.pool[slot].games += 1.0
                            elif ts.reward < -15.0: # Récompense < -15 -> notre IA a encaissé (défaite)
                                if slot == -1:
                                    self.chaser_games += 1.0
                                elif 0 <= slot < len(self.pool):
                                    self.pool[slot].games += 1.0
                filtered[env_id] = (kept, shared_info, state_obj)
        super().process_timestep_data(filtered)     # Envoie uniquement les transitions propres au PPO parent

    def process_env_actions(self, env_actions: dict[int, Any]) -> None:
        """Détecte les resets d'arènes pour tirer un nouvel adversaire à chaque nouvel épisode."""
        for env_id, env_action in env_actions.items():
            if env_action.enum_type == EnvActionType.RESET:  # L'épisode de cette arène vient de se terminer
                self._env_matchup.pop(env_id, None)          # Force `_tirer_matchup` au step suivant
        super().process_env_actions(env_actions)


# =============================================================================
# 3. ÉVALUATION MÉCANIQUE PÉRIODIQUE SUR CPU (0 Mo VRAM)
# =============================================================================
def evaluer_self_play(modele_path: str, nb_episodes: int = 16) -> dict[str, float]:
    """Joue `nb_episodes` matchs 1v1 sur CPU avec le dernier `model.pt` pour mesurer les progrès réels."""
    modele, _ = charger_modele(modele_path, device="cpu")  # Charge le modèle fraîchement exporté sur CPU
    env = creer_environnement(render=False, phase_forcee=5)  # Environnement complet (drills + kickoffs)
    rf_diag = MaRecompense(phase_forcee=5)          # Instance dédiée pour compter resets & axes même en Phase 1

    # Compteurs statistiques de l'évaluation
    buts = 0
    touches_ep = 0
    touches_air_tot = 0
    resets_tot = 0
    air_steps = 0
    supersonic_steps = 0
    total_car_steps = 0
    vitesses_but_kmh: list[float] = []
    alt_max_list: list[float] = []
    axes_list: list[int] = []

    try:                                            # Garantit `env.close()` même en cas d'interruption
        for _ in range(nb_episodes):
            obs = env.reset()                       # Démarre un nouvel épisode 1v1
            agents = sorted(obs.keys())
            rf_diag.reset(agents, env.state, {})
            a_touche = False
            max_z = 0.0
            for _ in range(300):                    # Max 300 steps = 20 secondes par épisode d'évaluation
                actions = {ag: choisir_action(modele, obs[ag], deterministe=False) for ag in agents}
                obs, _, term, trunc = env.step(actions)
                st = env.state
                rf_diag.get_rewards(agents, st, term, trunc, {})  # Met à jour les compteurs resets / axes
                if float(st.ball.position[2]) > max_z:
                    max_z = float(st.ball.position[2])
                for a in agents:                    # Inspecte chaque voiture sur ce step
                    c = st.cars[a]
                    total_car_steps += 1
                    if not c.on_ground and float(c.physics.position[2]) > config.HAUTEUR_AIR_VOITURE_UU:
                        air_steps += 1
                    if c.is_supersonic:
                        supersonic_steps += 1
                    if c.ball_touches > 0:
                        a_touche = True
                        if not c.on_ground and float(c.physics.position[2]) > config.HAUTEUR_AIR_VOITURE_UU and float(st.ball.position[2]) > config.HAUTEUR_AIR_BALLE_UU:
                            touches_air_tot += 1
                if any(term.values()) or any(trunc.values()):  # Fin d'épisode (but ou timeout)
                    if st.goal_scored:
                        buts += 1
                        vitesses_but_kmh.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)  # uu/s -> km/h
                    for a in agents:
                        tr = rf_diag._trackers[a]
                        resets_tot += tr.flip_resets
                        axes_list.append(tr.nb_axes_distincts())
                    break
            if a_touche:
                touches_ep += 1
            alt_max_list.append(max_z)
    finally:
        env.close()                                 # Libère proprement RocketSim

    return {                                        # Dictionnaire de métriques sauvegardé dans model.pt + JSON + TensorBoard
        "taux_buts_pct": round(100.0 * buts / max(nb_episodes, 1), 1),
        "taux_touches_pct": round(100.0 * touches_ep / max(nb_episodes, 1), 1),
        "vitesse_tir_moy_kmh": round(float(np.mean(vitesses_but_kmh)) if vitesses_but_kmh else 0.0, 1),
        "altitude_balle_max_uu": round(float(np.mean(alt_max_list)) if alt_max_list else 0.0, 0),
        "air_time_pct": round(100.0 * air_steps / max(total_car_steps, 1), 1),
        "supersonic_pct": round(100.0 * supersonic_steps / max(total_car_steps, 1), 1),
        "touches_air_total": float(touches_air_tot),
        "flip_resets_total": float(resets_tot),
        "axes_moy": round(float(np.mean(axes_list)) if axes_list else 0.0, 2),
    }


def _ecrire_etat_curriculum(progression: float, phase: int, nom_phase: str, steps: int) -> None:
    """Écrit atomiquement la phase active dans `exports/curriculum_state.json`."""
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    tmp = config.CHEMIN_CURRICULUM.with_suffix(".json.tmp")  # Fichier temporaire
    tmp.write_text(
        json.dumps(
            {
                "progression": round(progression, 4),
                "phase": phase,
                "nom_phase": nom_phase,
                "timesteps": steps,
                "updated_at": time.time(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(config.CHEMIN_CURRICULUM)           # Remplacement atomique


def _anneal_cosinus(debut: float, fin: float, prog: float) -> float:
    """Interpolation cosinus lisse entre `debut` (prog=0) et `fin` (prog=1)."""
    p = min(1.0, max(0.0, prog))                    # Borne la progression dans [0, 1]
    return fin + 0.5 * (debut - fin) * (1.0 + math.cos(math.pi * p))  # Courbe en S douce (0.5*(1+cos(pi*p)))


# =============================================================================
# 4. LOGGER PPO, SCHEDULE COSINUS, ARCHIVES PAR PHASE & ARRÊT PROPRE
# =============================================================================
class SuiviCurriculum1v1(PPOMetricsLogger):
    """Appelé automatiquement par `rlgym-learn` à la fin de chaque itération PPO (tous les 100k steps)."""

    def __init__(self, duree_minutes: float, run_name: str, phase_forcee: Optional[int] = None) -> None:
        super().__init__()
        self.duree_sec = max(6.0, duree_minutes * 60.0)  # Durée totale cible en secondes
        # Espace les snapshots PFSP proportionnellement sur les runs multi-jours (min 15 min)
        self.pfsp_intervalle_sec = max(config.PFSP_SNAPSHOT_TOUTES_LES_MIN * 60.0, self.duree_sec / 24.0)
        self.phase_forcee = phase_forcee
        self.t_debut = time.monotonic()             # Horloge monotone insensible aux changements d'heure système
        self.t_dernier_export = self.t_debut        # Date du dernier export 3D
        self._premier_export_fait = False           # Permet un premier export rapide à 1 min puis toutes les 5 min
        self.t_dernier_snapshot_pfsp = self.t_debut # Date du dernier snapshot ajouté au pool PFSP
        self.derniere_phase_annoncee = 0            # Permet de détecter les changements de phase (1->2->3->4->5)
        self.derniers_steps = 0                     # Compteur cumulé de timesteps
        self.coordinator: LearningCoordinator | None = None  # Référence au coordinateur (pour déclencher l'arrêt propre)
        self.controller_ref: PFSPPoolPPOController | None = None  # Référence au contrôleur PFSP (LR/entropie/snapshots)
        self.actor_ref: Any = None                  # Référence au réseau Actor courant (pour exporter model.pt)
        self.historique: List[dict[str, Any]] = []  # Liste de toutes les évaluations sauvegardée en JSON
        self._writer = SummaryWriter(log_dir=str(config.DOSSIER_LOGS / run_name))  # Writer TensorBoard

    def _appliquer_schedule(self, prog: float) -> Tuple[float, float]:
        """Met à jour en direct le learning rate d'Adam et le coefficient d'entropie selon `prog`."""
        lr = _anneal_cosinus(config.LR_DEBUT, config.LR_FIN, prog)
        ent = _anneal_cosinus(config.ENTROPY_DEBUT, config.ENTROPY_FIN, prog)
        if self.controller_ref is not None and hasattr(self.controller_ref, "learner"):
            learner = self.controller_ref.learner
            learner.config.ent_coef = ent           # Applique le nouvel ent_coef pour la prochaine itération PPO
            for opt in learner.optimizers:          # Met à jour le LR d'Adam pour Actor et Critic
                for pg in opt.param_groups:
                    pg["lr"] = lr
        return lr, ent

    def exporter(self, etiquette: str, nb_eval: int = 16) -> None:
        """Exporte `exports/model.pt`, lance une évaluation CPU et journalise les résultats."""
        if self.actor_ref is None:                  # Sécurité si appelé avant la création du réseau
            return
        ecoule_min = (time.monotonic() - self.t_debut) / 60.0
        prog, phase = lire_progression_courante(self.phase_forcee)
        _, nom_phase = calculer_phase_curriculum(prog)

        # 1. Sauvegarde immédiate pour permettre à `evaluer_self_play` de charger le fichier
        sauvegarder_modele(
            self.actor_ref,
            chemin=config.CHEMIN_MODELE,
            infos={"timesteps": self.derniers_steps, "minutes_ecoulees": round(ecoule_min, 2), "phase": phase},
        )
        # 2. Lance l'évaluation 1v1 sur CPU (n'utilise aucune VRAM)
        stats = evaluer_self_play(str(config.CHEMIN_MODELE), nb_episodes=nb_eval)
        infos = {
            "etiquette": etiquette,
            "phase": phase,
            "nom_phase": nom_phase,
            "progression_pct": round(prog * 100.0, 1),
            "timesteps": self.derniers_steps,
            "minutes_ecoulees": round(ecoule_min, 2),
            **stats,
        }
        # 3. Ré-écrit `exports/model.pt` enrichi avec les stats d'évaluation (lues par le HUD 3D de RL Forge)
        sauvegarder_modele(self.actor_ref, chemin=config.CHEMIN_MODELE, infos=infos)
        _ecrire_etat_curriculum(prog, phase, nom_phase, self.derniers_steps)

        # 4. Met à jour le fichier d'historique JSON + TensorBoard
        self.historique.append(infos)
        config.CHEMIN_HISTORIQUE.write_text(json.dumps(self.historique, indent=2), encoding="utf-8")

        self._writer.add_scalar("Curriculum/Phase", phase, self.derniers_steps)
        self._writer.add_scalar("Eval/Taux_Buts_Pct", stats["taux_buts_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_But_Kmh", stats["vitesse_tir_moy_kmh"], self.derniers_steps)
        self._writer.add_scalar("Eval/Air_Time_Pct", stats["air_time_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Supersonic_Pct", stats["supersonic_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Touches_Air", stats["touches_air_total"], self.derniers_steps)
        self._writer.add_scalar("Eval/Flip_Resets", stats["flip_resets_total"], self.derniers_steps)
        self._writer.flush()

        # 5. Affiche la ligne de bilan reconnue automatiquement par les regex de RL Forge
        pfsp_txt = self.controller_ref.resume_pfsp() if self.controller_ref else ""
        print(
            f"\n>>> [{etiquette} P{phase}/5 | {ecoule_min:.1f} min | {self.derniers_steps:,} steps] "
            f"Buts: {stats['taux_buts_pct']:.1f}% | Touches: {stats['taux_touches_pct']:.1f}% | "
            f"Tir moy: {stats['vitesse_tir_moy_kmh']:.1f} km/h | Air: {stats['air_time_pct']:.1f}% | "
            f"Supersonic: {stats['supersonic_pct']:.1f}% | AirTouch: {int(stats['touches_air_total'])} | "
            f"Resets: {int(stats['flip_resets_total'])} | {pfsp_txt}",
            flush=True,
        )

    def collect_agent_metrics(self, data: PPOAgentControllerData[Any]) -> None:
        """Hook appelé par rlgym-learn pour enregistrer les stats internes PPO de l'itération."""
        super().collect_agent_metrics(data)
        self.derniers_steps = int(data.cumulative_timesteps)  # Met à jour le nombre total de steps

    def report_metrics(self) -> None:
        """Exécuté à la fin de chaque itération PPO : logs, transitions de phase, PFSP, export et arrêt."""
        metrics = self.get_metrics()                # Dictionnaire des métriques PPO & Timing de l'itération
        ecoule = time.monotonic() - self.t_debut    # Secondes écoulées depuis le démarrage
        restant = max(0.0, self.duree_sec - ecoule) # Secondes restantes
        prog, phase = lire_progression_courante(self.phase_forcee)
        _, nom_phase = calculer_phase_curriculum(prog)

        lr_cur, ent_cur = self._appliquer_schedule(prog)  # Met à jour LR & ent_coef

        # Détecte un changement de phase (ex. passage de P1 à P2 à 20 %)
        if phase != self.derniere_phase_annoncee:
            if self.derniere_phase_annoncee > 0 and self.actor_ref is not None:
                # Archive le modèle de fin de phase dans `exports/model_phase_<1..4>.pt`
                archive = config.DOSSIER_EXPORTS / f"model_phase_{self.derniere_phase_annoncee}.pt"
                sauvegarder_modele(
                    self.actor_ref,
                    chemin=archive,
                    infos={
                        "etiquette": f"Fin Phase {self.derniere_phase_annoncee}/5",
                        "phase": self.derniere_phase_annoncee,
                        "timesteps": self.derniers_steps,
                        "minutes_ecoulees": round(ecoule / 60.0, 2),
                    },
                )
                print(f"  [Archive] Snapshot sauvegardé -> {archive.name}", flush=True)
                if self.controller_ref is not None: # Ajoute aussi cette fin de phase au pool d'adversaires PFSP
                    self.controller_ref.ajouter_snapshot_pool(self.actor_ref.net, self.derniers_steps)
            self.derniere_phase_annoncee = phase
            _ecrire_etat_curriculum(prog, phase, nom_phase, self.derniers_steps)
            print(f"\n=== TRANSITION CURRICULUM -> {nom_phase} ===", flush=True)

        # Ajoute périodiquement un snapshot au pool PFSP
        if (
            self.controller_ref is not None
            and self.actor_ref is not None
            and time.monotonic() - self.t_dernier_snapshot_pfsp >= self.pfsp_intervalle_sec
        ):
            self.t_dernier_snapshot_pfsp = time.monotonic()
            self.controller_ref.ajouter_snapshot_pool(self.actor_ref.net, self.derniers_steps)
            print(f"  [PFSP] Snapshot ajouté ({self.controller_ref.resume_pfsp()})", flush=True)

        # Enregistre toutes les métriques numériques PPO dans TensorBoard
        for groupe, contenu in metrics.items():
            if isinstance(contenu, dict):
                for cle, val in contenu.items():
                    if isinstance(val, (int, float, np.number)):
                        self._writer.add_scalar(f"{groupe}/{cle}", float(val), self.derniers_steps)
        self._writer.add_scalar("Schedule/LR", lr_cur, self.derniers_steps)
        self._writer.add_scalar("Schedule/EntropyCoef", ent_cur, self.derniers_steps)
        self._writer.add_scalar("Curriculum/Phase", phase, self.derniers_steps)
        self._writer.flush()

        # Extrait les 3 KPIs principaux affichés en direct dans la console & les courbes de RL Forge
        timing = metrics.get("Timing", {})
        ppo = metrics.get("PPO Metrics", {})
        sps = float(timing.get("Overall Steps per Second", 0.0))
        ret_ep = float(ppo.get("Average Undiscounted Episodic Return", 0.0))
        ent = float(ppo.get("Actor Entropy", 0.0))

        print(
            f"[{ecoule / 60.0:5.1f}/{self.duree_sec / 60.0:.1f} min | P{phase}/5 ({prog * 100:4.1f}%) | reste {restant / 60.0:4.1f}m] "
            f"steps={self.derniers_steps:>10,} | SPS={sps:>7,.0f} | return_ep={ret_ep:>7.2f} | "
            f"entropie={ent:.2f} | lr={lr_cur:.1e}",
            flush=True,
        )

        # Premier export rapide à 1 min, puis toutes les 5 min pour la Vue 3D Live
        delai_export_sec = 60.0 if not self._premier_export_fait else config.EXPORT_TOUTES_LES_MINUTES * 60.0
        if time.monotonic() - self.t_dernier_export >= delai_export_sec:
            self.t_dernier_export = time.monotonic()
            self._premier_export_fait = True
            self.exporter("Checkpoint", nb_eval=16)

        # Si la durée cible (--minutes) est atteinte, force l'arrêt propre de rlgym-learn
        if ecoule >= self.duree_sec and self.coordinator is not None:
            print(f"\nDurée cible ({self.duree_sec / 60.0:.1f} min) atteinte — arrêt propre...", flush=True)
            self.coordinator.config.base_config.timestep_limit = self.coordinator.cumulative_timesteps

    def close(self) -> None:
        """Ferme proprement le fichier de logs TensorBoard."""
        self._writer.close()


# =============================================================================
# 5. REMISE À ZÉRO & ORCHESTRATION PRINCIPALE
# =============================================================================
def reinitialiser_artefacts_zero() -> None:
    """Purge tous les anciens modèles, historiques et checkpoints pour garantir un départ 100 % vierge."""
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    for motif in ("*.pt", "*.pt.tmp", "*.json"):    # Efface tous les anciens fichiers exportés (garde .gitkeep)
        for f in config.DOSSIER_EXPORTS.glob(motif):
            try:
                f.unlink()
            except OSError:
                pass
    if config.DOSSIER_CHECKPOINTS.exists():         # Efface tous les anciens dossiers de checkpoints PPO
        for enfant in config.DOSSIER_CHECKPOINTS.iterdir():
            try:
                if enfant.is_dir():
                    shutil.rmtree(enfant)
                else:
                    enfant.unlink()
            except OSError:
                pass
    config.CHEMIN_HISTORIQUE.write_text("[]", encoding="utf-8")  # Historique vide
    _, nom_p1 = calculer_phase_curriculum(0.0)
    _ecrire_etat_curriculum(0.0, 1, nom_p1, 0)      # État curriculum remis à 0 % / Phase 1


def entrainer(nb_arenes: int, duree_minutes: float, run_name: str, phase_forcee: Optional[int] = None) -> None:
    """Assemble et lance une session complète RL-test-1 v2 depuis zéro."""
    reinitialiser_artefacts_zero()                  # 1. Nettoie tout vestige d'une session précédente

    # 2. Publie l'horloge du curriculum dans l'environnement avant de créer les sous-processus workers
    os.environ["RL_CURRICULUM_START_TS"] = str(time.time())
    os.environ["RL_CURRICULUM_DURATION_SEC"] = str(max(6.0, duree_minutes * 60.0))
    if phase_forcee is not None:
        os.environ["RL_CURRICULUM_FORCE_PHASE"] = str(phase_forcee)
    else:
        os.environ.pop("RL_CURRICULUM_FORCE_PHASE", None)

    seed = int(time.time_ns() % (2**31 - 1))        # Nouvelle graine aléatoire unique à chaque lancement
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"  # Utilise la RTX 5060 si disponible
    suivi = SuiviCurriculum1v1(duree_minutes=duree_minutes, run_name=run_name, phase_forcee=phase_forcee)

    def creer_reseaux(
        obs_space: tuple[str, int],                 # ("real", 115) fourni par MonObservation.get_obs_space()
        action_space: tuple[str, int],              # ("discrete", 92) fourni par ParseurActionsAvecMemoire
        dtype: _dtype,
        device: _device,
        agent_controller: str | None,
    ) -> ActorCritic[str, np.ndarray, np.ndarray]:
        """Factory appelée par rlgym-learn pour instancier Actor + Critic sur GPU."""
        actor, critic = creer_resnet_actor_critic(obs_space[1], action_space[1], dtype, device)
        suivi.actor_ref = actor                     # Donne au logger un accès direct au réseau pour les exports
        # Exporte IMMÉDIATEMENT les poids vierges (step 0) afin que la Vue 3D recharge à zéro en < 2 s
        sauvegarder_modele(
            actor,
            chemin=config.CHEMIN_MODELE,
            infos={
                "etiquette": "Départ zéro (step 0)",
                "phase": 1,
                "progression_pct": 0.0,
                "timesteps": 0,
                "minutes_ecoulees": 0.0,
            },
        )
        log_actor_critic_parameter_counts(actor, critic, agent_controller)  # Affiche le décompte des paramètres
        return SeparateActorCritic(actor, critic)   # Emballe Actor et Critic sans partage de poids

    def creer_optimiseurs(
        actor_critic: ActorCritic[str, np.ndarray, np.ndarray],
        kwargs_opt: dict[str, dict[str, JsonValue]],
        agent_controller: str | None,
    ) -> list[Optimizer]:
        """Factory appelée par rlgym-learn pour créer un optimiseur Adam pour l'Actor et un pour le Critic."""
        ac = cast(SeparateActorCritic[str, np.ndarray, np.ndarray], actor_critic)
        return [
            Adam(ac.actor.parameters(), **kwargs_opt["actor"]),  # type: ignore[arg-type]
            Adam(ac.critic.parameters(), **kwargs_opt["critic"]),  # type: ignore[arg-type]
        ]

    # 3. Configuration complète de rlgym-learn (IPC, parallélisme, PPO, GAE, checkpoints)
    cfg_learn = LearningCoordinatorConfigModel(
        base_config=BaseConfigModel(
            serde_types=SerdeTypesModel(            # Déclare les types exacts transférés entre workers CPU et GPU
                agent_id_serde_type=PyAnySerdeType.STRING(),
                action_serde_type=PyAnySerdeType.NUMPY(np.int64),
                obs_serde_type=PyAnySerdeType.NUMPY(np.float32),
                reward_serde_type=PyAnySerdeType.FLOAT(),
                obs_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
                action_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
            ),
            random_seed=seed,                       # Graine aléatoire du coordinateur
            timestep_limit=1_000_000_000_000,       # 1 trillion -> seul `--minutes` décide de l'arrêt (multi-jours OK)
        ),
        process_config=ProcessConfigModel(n_proc=nb_arenes),  # Lance `nb_arenes` processus RocketSim en parallèle
        agent_controller_config=PPOAgentControllerConfigModel(
            run_name=run_name,                      # Nom du sous-dossier dans checkpoints/
            run_suffix="",                          # Pas de suffixe timestamp supplémentaire
            random_seed=seed,                       # Graine aléatoire de PPO
            timesteps_per_iteration=config.TIMESTEPS_PAR_ITERATION,  # 100 000 steps entre deux mises à jour PPO
            save_every_ts=config.SAVE_CHECKPOINT_EVERY_TS,           # Checkpoint disque tous les 15 M steps
            checkpoint_load_folder=None,            # None = ne reprend AUCUN ancien checkpoint (départ de zéro)
            learner_config=PPOLearnerConfigModel(
                n_epochs=config.EPOCHS_PPO,         # 3 passes par batch
                batch_size=config.BATCH_SIZE,       # Batch de 100 000 transitions
                n_minibatches=config.NB_MINIBATCHES,# 5 minibatches de 20 000 transitions
                ent_coef=config.ENTROPY_DEBUT,      # Entropie initiale (ensuite pilotée par `_appliquer_schedule`)
                optimizer_named_parameter_group_kwargs={
                    "actor": {"lr": config.LR_DEBUT},
                    "critic": {"lr": config.LR_DEBUT},
                },
                device=device_str,  # type: ignore[arg-type]
            ),
            experience_buffer_config=ExperienceBufferConfigModel(
                max_size=config.TAILLE_BUFFER,      # Tampon de 250 000 transitions en RAM CPU
                trajectory_processor_config=GAETrajectoryProcessorConfigModel(
                    gamma=config.GAE_GAMMA,         # 0.995
                    lmbda=config.GAE_LAMBDA,        # 0.95
                    reward_clip=config.REWARD_CLIP, # 15.0
                ),
                device="cpu",  # type: ignore[arg-type]
            ),
        ),
        agent_controller_save_folder=str(config.DOSSIER_CHECKPOINTS),
    )

    # Affiche le récapitulatif lisible en haut des logs RL Forge
    print(
        f"=== RL-test-1 v2 | 1v1 Self-Play PFSP + ResNet-MLP + Drills + 5 × 20 % ===\n"
        f"  Durée      : {duree_minutes / 60.0:.2f} h ({duree_minutes:.1f} min -> {duree_minutes / 5.0:.1f} min/phase)\n"
        f"  Arènes     : {nb_arenes} matchs 1v1 ({nb_arenes * 2} voitures) | Device : {device_str}\n"
        f"  Réseau     : ResNet-MLP {TAILLE_OBSERVATION}D -> {config.RESNET_BLOCS}×Bloc({config.RESNET_DIM}) LayerNorm+SiLU -> {NB_ACTIONS} actions (+stalls)\n"
        f"  PPO / GAE  : gamma={config.GAE_GAMMA}, batch={config.BATCH_SIZE:,}, LR {config.LR_DEBUT:.0e}->{config.LR_FIN:.0e}, Ent {config.ENTROPY_DEBUT}->{config.ENTROPY_FIN}\n"
        f"  Adversaires: 69% self-play | 25% pool PFSP (max {config.PFSP_TAILLE_POOL}, snapshot/{suivi.pfsp_intervalle_sec / 60.0:.0f}m) | 6% bot chaser\n"
        f"  Export 3D  : {config.CHEMIN_MODELE} (départ de zéro)\n",
        flush=True,
    )

    # 4. Instancie notre contrôleur PFSP personnalisé et le coordinateur rlgym-learn
    controller = PFSPPoolPPOController(
        actor_critic_factory=creer_reseaux,
        optimizers_factory=creer_optimiseurs,
        experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
        metrics_logger=suivi,
        obs_standardizer=None,                      # Pas de normalisation CPU supplémentaire (LayerNorm sur GPU)
    )
    suivi.controller_ref = controller

    coordinator = LearningCoordinator(
        creer_environnement,                        # Fonction de fabrique d'arène appelée dans chaque worker CPU
        agent_controller=controller,
        config=cfg_learn,
    )
    suivi.coordinator = coordinator

    # 5. Lance la boucle principale dans un `try ... finally` pour garantir la sauvegarde même sur SIGINT (bouton Stop)
    try:
        coordinator.start()
    finally:
        suivi.exporter("FIN DE SESSION", nb_eval=24)  # Exporte et évalue le modèle final dans exports/model.pt
        suivi.close()                               # Ferme proprement TensorBoard


def parse_args() -> argparse.Namespace:
    """Déclare les options en ligne de commande (les 3 premières sont détectées automatiquement par RL Forge)."""
    parser = argparse.ArgumentParser(description="RL-test-1 v2 — 1v1 Pro Freestyle Self-Play 5 h")
    parser.add_argument("--n-proc", type=int, default=config.NB_ARENES_DEFAUT, help="Arènes 1v1 en parallèle")
    parser.add_argument("--minutes", type=float, default=config.DUREE_MINUTES_DEFAUT, help="Durée totale en minutes (défaut: 300 = 5h)")
    parser.add_argument("--heures", type=float, default=None, help="Durée totale en heures (remplace --minutes)")
    parser.add_argument("--run-name", type=str, default="rl_test_1_v2_5h", help="Nom de la session")
    parser.add_argument("--phase", type=int, default=None, choices=[1, 2, 3, 4, 5], help="Force une phase fixe (debug)")
    return parser.parse_args()


def main() -> None:
    """Point d'entrée principal exécuté lorsque le script est lancé directement."""
    args = parse_args()                             # Lit les arguments CLI
    duree_minutes = args.heures * 60.0 if args.heures is not None else args.minutes  # Convertit --heures si fourni
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    entrainer(                                      # Démarre l'entraînement complet
        nb_arenes=args.n_proc,
        duree_minutes=duree_minutes,
        run_name=args.run_name,
        phase_forcee=args.phase,
    )


if __name__ == "__main__":                          # N'exécute main() que si lancé en script (pas lors d'un import pytest)
    main()
