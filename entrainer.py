"""Entraînement PPO 1v1 Self-Play v2 : ResNet-MLP + PFSP Opponent Pool + Schedule LR/Entropie + 5 × 1 h.

Toutes les améliorations v2 réunies dans un seul script propre compatible RL Forge :
  1. Architecture ResNet-MLP (LayerNorm + SiLU + Skip) -> plasticité conservée sur des centaines de M steps.
  2. GAE long horizon (`gamma=0.995`, `reward_clip=15`) -> relie décollage mur / air-dribble / reset au but.
  3. Historical Opponent Pool (PFSP) + bot chaser scripté -> élimine le cyclage et l'oubli défensif.
  4. Schedule cosinus sur `lr` (`3e-4 -> 6e-5`) et `ent_coef` (`0.010 -> 0.003`).
  5. Curriculum progressif 5 × 20 % (5 h = 1 h/phase) + archive `model_phase_<1..4>.pt` + export live `exports/model.pt`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import math
import shutil
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
from pydantic import JsonValue
from rlgym_learn import (
    BaseConfigModel,
    EnvActionType,
    LearningCoordinator,
    LearningCoordinatorConfigModel,
    ProcessConfigModel,
    SerdeTypesModel,
)
from rlgym_learn.pyany_serde import PyAnySerdeType
from rlgym_learn_algos.ppo import (
    ActorCritic,
    ExperienceBufferConfigModel,
    GAETrajectoryProcessor,
    GAETrajectoryProcessorConfigModel,
    NumpyExperienceBuffer,
    PPOAgentController,
    PPOAgentControllerConfigModel,
    PPOAgentControllerData,
    PPOLearnerConfigModel,
    PPOMetricsLogger,
    SeparateActorCritic,
    log_actor_critic_parameter_counts,
)
from torch import device as _device
from torch import dtype as _dtype
from torch.optim import Adam, Optimizer
from torch.utils.tensorboard import SummaryWriter

import config
from env_jeu import NB_ACTIONS, TABLE_ACTIONS_92, TAILLE_OBSERVATION, creer_environnement
from modele import (
    MonModele,
    charger_modele,
    choisir_action,
    creer_resnet_actor_critic,
    sauvegarder_modele,
)
from recompenses import MaRecompense, calculer_phase_curriculum, lire_progression_courante


# =============================================================================
# BOT SCRIPTÉ AGRESSIF (6 % DES MATCHS — ANTI-OUBLI DÉFENSIF)
# =============================================================================
def _trouver_index_action(throttle: float, steer: float, boost: float, jump: float = 0.0) -> int:
    cible = np.array([throttle, steer, 0.0, steer, 0.0, jump, boost, 0.0], dtype=np.float32)
    dists = np.sum((TABLE_ACTIONS_92 - cible) ** 2, axis=1)
    return int(np.argmin(dists))


_ACT_BOOST_STRAIGHT = _trouver_index_action(1.0, 0.0, 1.0)
_ACT_BOOST_LEFT = _trouver_index_action(1.0, -1.0, 1.0)
_ACT_BOOST_RIGHT = _trouver_index_action(1.0, 1.0, 1.0)
_ACT_DRIVE_LEFT = _trouver_index_action(1.0, -1.0, 0.0)
_ACT_DRIVE_RIGHT = _trouver_index_action(1.0, 1.0, 0.0)
_ACT_JUMP_HIT = _trouver_index_action(1.0, 0.0, 1.0, jump=1.0)


def action_bot_chaser(obs: np.ndarray) -> np.ndarray:
    """Bot chaser rapide ultra-léger (lit obs[71:76] : car_to_ball & visée locale)."""
    dist_norm = float(np.linalg.norm(obs[71:74]))
    dot_fwd = float(obs[74])
    dot_right = float(obs[75])
    if dot_fwd > 0.88 and dist_norm < 0.09:
        idx = _ACT_JUMP_HIT
    elif dot_fwd > 0.85:
        idx = _ACT_BOOST_STRAIGHT
    elif dot_right > 0.15:
        idx = _ACT_BOOST_RIGHT if dot_fwd > 0.2 else _ACT_DRIVE_RIGHT
    elif dot_right < -0.15:
        idx = _ACT_BOOST_LEFT if dot_fwd > 0.2 else _ACT_DRIVE_LEFT
    else:
        idx = _ACT_BOOST_RIGHT
    return np.array([idx], dtype=np.int64)


# =============================================================================
# CONTROLEUR PPO AVEC HISTORICAL OPPONENT POOL (PFSP)
# =============================================================================
@dataclass
class SnapshotAdversaire:
    modele: MonModele
    steps: int
    wins: float = 1.0   # Lissage de Laplace (prior 50 %)
    games: float = 2.0

    @property
    def win_rate_learner(self) -> float:
        return self.wins / max(self.games, 1.0)


class PFSPPoolPPOController(PPOAgentController):
    """Étend PPOAgentController avec un pool d'anciens checkpoints (PFSP) + bot chaser.

    Dans les arènes contre un adversaire gelé/scripté :
      - Seul l'agent apprenant génère des transitions PPO (0 % contamination off-policy).
      - Le taux de victoire contre chaque snapshot pilote sa probabilité de tirage PFSP :
        p(i) ∝ (1 - win_rate_i)^2 + 0.15 -> on affronte davantage les adversaires qui nous battent !
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pool: List[SnapshotAdversaire] = []
        # env_id -> (opp_agent_id, slot_idx) où slot_idx == -1 désigne le bot chaser scripté
        self._env_matchup: Dict[int, Optional[Tuple[str, int]]] = {}
        self._rng = np.random.default_rng(42)
        self.chaser_wins: float = 1.0
        self.chaser_games: float = 2.0

    def ajouter_snapshot_pool(self, actor_net: MonModele, steps: int) -> None:
        snap_net = copy.deepcopy(actor_net).eval()
        for p in snap_net.parameters():
            p.requires_grad_(False)
        self.pool.append(SnapshotAdversaire(modele=snap_net, steps=steps))
        if len(self.pool) > config.PFSP_TAILLE_POOL:
            # Conserve toujours le plus ancien (anti-oubli P1 !) + les plus récents
            self.pool.pop(1)

    def resume_pfsp(self) -> str:
        chaser_wr = 100.0 * self.chaser_wins / max(self.chaser_games, 1.0)
        if not self.pool:
            return f"pool=0 | vsChaser={chaser_wr:.0f}%"
        avg_wr = 100.0 * float(np.mean([s.win_rate_learner for s in self.pool]))
        return f"pool={len(self.pool)} (WR={avg_wr:.0f}%) | vsChaser={chaser_wr:.0f}%"

    def _tirer_matchup(self, agent_ids: List[str]) -> Optional[Tuple[str, int]]:
        if len(agent_ids) < 2:
            return None
        r = float(self._rng.random())
        opp_agent = str(agent_ids[int(self._rng.integers(0, len(agent_ids)))])
        if r < config.PFSP_PROBA_BOT_SCRIPTE:
            return (opp_agent, -1)
        if self.pool and r < config.PFSP_PROBA_BOT_SCRIPTE + config.PFSP_PROBA_HISTORIQUE:
            poids = np.array([(1.0 - s.win_rate_learner) ** 2 + 0.15 for s in self.pool], dtype=np.float64)
            poids /= poids.sum()
            slot = int(self._rng.choice(len(self.pool), p=poids))
            return (opp_agent, slot)
        return None  # Self-play pur latest-vs-latest

    @torch.no_grad()
    def get_actions(
        self, env_obs_data_dict: dict[int, tuple[list[str], list[np.ndarray]]]
    ) -> Mapping[int, Iterable[np.ndarray]]:
        # Assigne un matchup à toute nouvelle arène (ou arène tout juste réinitialisée)
        for env_id, (agent_ids, _) in env_obs_data_dict.items():
            if env_id not in self._env_matchup:
                self._env_matchup[env_id] = self._tirer_matchup(agent_ids)

        learn_agents: List[str] = []
        learn_obs: List[np.ndarray] = []
        learn_map: List[Tuple[int, int]] = []  # (env_id, local_idx)

        pool_batches: Dict[int, Tuple[List[Tuple[int, int]], List[np.ndarray]]] = {}
        env_actions: Dict[int, List[Optional[np.ndarray]]] = {}
        env_log_probs_slots: Dict[int, List[int]] = {}

        for env_id, (agent_ids, obs_list) in env_obs_data_dict.items():
            env_actions[env_id] = [None] * len(agent_ids)
            env_log_probs_slots[env_id] = []
            matchup = self._env_matchup.get(env_id)

            for idx, (ag, ob) in enumerate(zip(agent_ids, obs_list)):
                if matchup is not None and ag == matchup[0]:
                    slot = matchup[1]
                    if slot == -1:
                        env_actions[env_id][idx] = action_bot_chaser(ob)
                    elif 0 <= slot < len(self.pool):
                        entry = pool_batches.setdefault(slot, ([], []))
                        entry[0].append((env_id, idx))
                        entry[1].append(ob)
                    else:
                        learn_agents.append(ag)
                        learn_obs.append(ob)
                        learn_map.append((env_id, idx))
                        env_log_probs_slots[env_id].append(len(learn_map) - 1)
                else:
                    learn_agents.append(ag)
                    learn_obs.append(ob)
                    learn_map.append((env_id, idx))
                    env_log_probs_slots[env_id].append(len(learn_map) - 1)

        # Inférence batchée pour tous les agents apprenants
        if learn_agents:
            actions_l, log_probs_l = self.learner.actor_critic.get_actions(learn_agents, learn_obs)
            if log_probs_l.dim() == 0:
                log_probs_l = log_probs_l.unsqueeze(0)
            lp_np = log_probs_l.cpu().numpy()
            actions_list = list(actions_l)
            for k, (env_id, local_idx) in enumerate(learn_map):
                env_actions[env_id][local_idx] = actions_list[k]
            for env_id, indices in env_log_probs_slots.items():
                self.current_env_log_probs[env_id] = [lp_np[k] for k in indices]

        # Inférence batchée GPU pour les adversaires historiques du pool PFSP
        for slot, (targets, obs_batch) in pool_batches.items():
            snap_net = self.pool[slot].modele
            dev = next(snap_net.parameters()).device
            t_obs = torch.as_tensor(np.asarray(obs_batch), dtype=torch.float32, device=dev)
            probs = snap_net(t_obs)
            acts = torch.multinomial(probs, 1, True).cpu().numpy()
            for k, (env_id, local_idx) in enumerate(targets):
                env_actions[env_id][local_idx] = acts[k]

        return cast(Mapping[int, Iterable[np.ndarray]], env_actions)

    def process_timestep_data(self, timestep_data: dict[int, tuple[list[Any], dict[str, Any] | None, Any]]) -> None:
        filtered: dict[int, tuple[list[Any], dict[str, Any] | None, Any]] = {}
        for env_id, (env_ts, shared_info, state_obj) in timestep_data.items():
            matchup = self._env_matchup.get(env_id)
            if matchup is None:
                filtered[env_id] = (env_ts, shared_info, state_obj)
            else:
                opp_ag, slot = matchup
                kept = []
                for ts in env_ts:
                    if ts.agent_id != opp_ag:
                        kept.append(ts)
                        if ts.terminated:
                            # Met à jour le taux de victoire PFSP quand un but termine l'épisode
                            if ts.reward > 15.0:
                                if slot == -1:
                                    self.chaser_wins += 1.0
                                    self.chaser_games += 1.0
                                elif 0 <= slot < len(self.pool):
                                    self.pool[slot].wins += 1.0
                                    self.pool[slot].games += 1.0
                            elif ts.reward < -15.0:
                                if slot == -1:
                                    self.chaser_games += 1.0
                                elif 0 <= slot < len(self.pool):
                                    self.pool[slot].games += 1.0
                filtered[env_id] = (kept, shared_info, state_obj)
        super().process_timestep_data(filtered)

    def process_env_actions(self, env_actions: dict[int, Any]) -> None:
        for env_id, env_action in env_actions.items():
            if env_action.enum_type == EnvActionType.RESET:
                # Re-tirera un nouvel adversaire au prochain step
                self._env_matchup.pop(env_id, None)
        super().process_env_actions(env_actions)


# =============================================================================
# ÉVALUATION MÉCANIQUE COMPLÈTE (BUTS, VITESSE, AIR%, SUPERSONIC%, RESETS, AXES)
# =============================================================================
def evaluer_self_play(modele_path: str, nb_episodes: int = 16) -> dict[str, float]:
    modele, _ = charger_modele(modele_path, device="cpu")
    env = creer_environnement(render=False, phase_forcee=5)
    rf_diag = MaRecompense(phase_forcee=5)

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

    try:
        for _ in range(nb_episodes):
            obs = env.reset()
            agents = sorted(obs.keys())
            rf_diag.reset(agents, env.state, {})
            a_touche = False
            max_z = 0.0
            for _ in range(300):
                actions = {ag: choisir_action(modele, obs[ag], deterministe=False) for ag in agents}
                obs, _, term, trunc = env.step(actions)
                st = env.state
                rf_diag.get_rewards(agents, st, term, trunc, {})
                if float(st.ball.position[2]) > max_z:
                    max_z = float(st.ball.position[2])
                for a in agents:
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
                if any(term.values()) or any(trunc.values()):
                    if st.goal_scored:
                        buts += 1
                        vitesses_but_kmh.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                    for a in agents:
                        tr = rf_diag._trackers[a]
                        resets_tot += tr.flip_resets
                        axes_list.append(tr.nb_axes_distincts())
                    break
            if a_touche:
                touches_ep += 1
            alt_max_list.append(max_z)
    finally:
        env.close()

    return {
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
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    tmp = config.CHEMIN_CURRICULUM.with_suffix(".json.tmp")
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
    tmp.replace(config.CHEMIN_CURRICULUM)


def _anneal_cosinus(debut: float, fin: float, prog: float) -> float:
    p = min(1.0, max(0.0, prog))
    return fin + 0.5 * (debut - fin) * (1.0 + math.cos(math.pi * p))


class SuiviCurriculum1v1(PPOMetricsLogger):
    """Suit les 5 phases de 1 h, pilote le schedule LR/entropie, alimente le pool PFSP et exporte."""

    def __init__(self, duree_minutes: float, run_name: str, phase_forcee: Optional[int] = None) -> None:
        super().__init__()
        self.duree_sec = max(6.0, duree_minutes * 60.0)
        self.pfsp_intervalle_sec = max(config.PFSP_SNAPSHOT_TOUTES_LES_MIN * 60.0, self.duree_sec / 24.0)
        self.phase_forcee = phase_forcee
        self.t_debut = time.monotonic()
        self.t_dernier_export = self.t_debut
        self._premier_export_fait = False
        self.t_dernier_snapshot_pfsp = self.t_debut
        self.derniere_phase_annoncee = 0
        self.derniers_steps = 0
        self.coordinator: LearningCoordinator | None = None
        self.controller_ref: PFSPPoolPPOController | None = None
        self.actor_ref: Any = None
        self.historique: List[dict[str, Any]] = []
        self._writer = SummaryWriter(log_dir=str(config.DOSSIER_LOGS / run_name))

    def _appliquer_schedule(self, prog: float) -> Tuple[float, float]:
        lr = _anneal_cosinus(config.LR_DEBUT, config.LR_FIN, prog)
        ent = _anneal_cosinus(config.ENTROPY_DEBUT, config.ENTROPY_FIN, prog)
        if self.controller_ref is not None and hasattr(self.controller_ref, "learner"):
            learner = self.controller_ref.learner
            learner.config.ent_coef = ent
            for opt in learner.optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = lr
        return lr, ent

    def exporter(self, etiquette: str, nb_eval: int = 16) -> None:
        if self.actor_ref is None:
            return
        ecoule_min = (time.monotonic() - self.t_debut) / 60.0
        prog, phase = lire_progression_courante(self.phase_forcee)
        _, nom_phase = calculer_phase_curriculum(prog)

        sauvegarder_modele(
            self.actor_ref,
            chemin=config.CHEMIN_MODELE,
            infos={"timesteps": self.derniers_steps, "minutes_ecoulees": round(ecoule_min, 2), "phase": phase},
        )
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
        sauvegarder_modele(self.actor_ref, chemin=config.CHEMIN_MODELE, infos=infos)
        _ecrire_etat_curriculum(prog, phase, nom_phase, self.derniers_steps)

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
        super().collect_agent_metrics(data)
        self.derniers_steps = int(data.cumulative_timesteps)

    def report_metrics(self) -> None:
        metrics = self.get_metrics()
        ecoule = time.monotonic() - self.t_debut
        restant = max(0.0, self.duree_sec - ecoule)
        prog, phase = lire_progression_courante(self.phase_forcee)
        _, nom_phase = calculer_phase_curriculum(prog)

        lr_cur, ent_cur = self._appliquer_schedule(prog)

        if phase != self.derniere_phase_annoncee:
            if self.derniere_phase_annoncee > 0 and self.actor_ref is not None:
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
                if self.controller_ref is not None:
                    self.controller_ref.ajouter_snapshot_pool(self.actor_ref.net, self.derniers_steps)
            self.derniere_phase_annoncee = phase
            _ecrire_etat_curriculum(prog, phase, nom_phase, self.derniers_steps)
            print(f"\n=== TRANSITION CURRICULUM -> {nom_phase} ===", flush=True)

        # Ajout périodique au pool PFSP (adapté automatiquement aux runs multi-jours)
        if (
            self.controller_ref is not None
            and self.actor_ref is not None
            and time.monotonic() - self.t_dernier_snapshot_pfsp >= self.pfsp_intervalle_sec
        ):
            self.t_dernier_snapshot_pfsp = time.monotonic()
            self.controller_ref.ajouter_snapshot_pool(self.actor_ref.net, self.derniers_steps)
            print(f"  [PFSP] Snapshot ajouté ({self.controller_ref.resume_pfsp()})", flush=True)

        for groupe, contenu in metrics.items():
            if isinstance(contenu, dict):
                for cle, val in contenu.items():
                    if isinstance(val, (int, float, np.number)):
                        self._writer.add_scalar(f"{groupe}/{cle}", float(val), self.derniers_steps)
        self._writer.add_scalar("Schedule/LR", lr_cur, self.derniers_steps)
        self._writer.add_scalar("Schedule/EntropyCoef", ent_cur, self.derniers_steps)
        self._writer.add_scalar("Curriculum/Phase", phase, self.derniers_steps)
        self._writer.flush()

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

        delai_export_sec = 60.0 if not self._premier_export_fait else config.EXPORT_TOUTES_LES_MINUTES * 60.0
        if time.monotonic() - self.t_dernier_export >= delai_export_sec:
            self.t_dernier_export = time.monotonic()
            self._premier_export_fait = True
            self.exporter("Checkpoint", nb_eval=16)

        if ecoule >= self.duree_sec and self.coordinator is not None:
            print(f"\nDurée cible ({self.duree_sec / 60.0:.1f} min) atteinte — arrêt propre...", flush=True)
            self.coordinator.config.base_config.timestep_limit = self.coordinator.cumulative_timesteps

    def close(self) -> None:
        self._writer.close()


def reinitialiser_artefacts_zero() -> None:
    """Purge tous les anciens modèles, historiques et checkpoints pour garantir un départ 100 % vierge."""
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    for motif in ("*.pt", "*.pt.tmp", "*.json"):
        for f in config.DOSSIER_EXPORTS.glob(motif):
            try:
                f.unlink()
            except OSError:
                pass
    if config.DOSSIER_CHECKPOINTS.exists():
        for enfant in config.DOSSIER_CHECKPOINTS.iterdir():
            try:
                if enfant.is_dir():
                    shutil.rmtree(enfant)
                else:
                    enfant.unlink()
            except OSError:
                pass
    config.CHEMIN_HISTORIQUE.write_text("[]", encoding="utf-8")
    _, nom_p1 = calculer_phase_curriculum(0.0)
    _ecrire_etat_curriculum(0.0, 1, nom_p1, 0)


def entrainer(nb_arenes: int, duree_minutes: float, run_name: str, phase_forcee: Optional[int] = None) -> None:
    """Lance RL-test-1 v2 de zéro (purge exports/checkpoints + modèle step 0 immédiat pour le viewer 3D)."""
    reinitialiser_artefacts_zero()

    os.environ["RL_CURRICULUM_START_TS"] = str(time.time())
    os.environ["RL_CURRICULUM_DURATION_SEC"] = str(max(6.0, duree_minutes * 60.0))
    if phase_forcee is not None:
        os.environ["RL_CURRICULUM_FORCE_PHASE"] = str(phase_forcee)
    else:
        os.environ.pop("RL_CURRICULUM_FORCE_PHASE", None)

    seed = int(time.time_ns() % (2**31 - 1))
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    suivi = SuiviCurriculum1v1(duree_minutes=duree_minutes, run_name=run_name, phase_forcee=phase_forcee)

    def creer_reseaux(
        obs_space: tuple[str, int],
        action_space: tuple[str, int],
        dtype: _dtype,
        device: _device,
        agent_controller: str | None,
    ) -> ActorCritic[str, np.ndarray, np.ndarray]:
        actor, critic = creer_resnet_actor_critic(obs_space[1], action_space[1], dtype, device)
        suivi.actor_ref = actor
        # Exporte immédiatement le réseau vierge (step 0) afin que le viewer 3D recharge tout de suite à zéro !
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
        log_actor_critic_parameter_counts(actor, critic, agent_controller)
        return SeparateActorCritic(actor, critic)

    def creer_optimiseurs(
        actor_critic: ActorCritic[str, np.ndarray, np.ndarray],
        kwargs_opt: dict[str, dict[str, JsonValue]],
        agent_controller: str | None,
    ) -> list[Optimizer]:
        ac = cast(SeparateActorCritic[str, np.ndarray, np.ndarray], actor_critic)
        return [
            Adam(ac.actor.parameters(), **kwargs_opt["actor"]),  # type: ignore[arg-type]
            Adam(ac.critic.parameters(), **kwargs_opt["critic"]),  # type: ignore[arg-type]
        ]

    cfg_learn = LearningCoordinatorConfigModel(
        base_config=BaseConfigModel(
            serde_types=SerdeTypesModel(
                agent_id_serde_type=PyAnySerdeType.STRING(),
                action_serde_type=PyAnySerdeType.NUMPY(np.int64),
                obs_serde_type=PyAnySerdeType.NUMPY(np.float32),
                reward_serde_type=PyAnySerdeType.FLOAT(),
                obs_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
                action_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
            ),
            random_seed=seed,
            timestep_limit=1_000_000_000_000,
        ),
        process_config=ProcessConfigModel(n_proc=nb_arenes),
        agent_controller_config=PPOAgentControllerConfigModel(
            run_name=run_name,
            run_suffix="",
            random_seed=seed,
            timesteps_per_iteration=config.TIMESTEPS_PAR_ITERATION,
            save_every_ts=config.SAVE_CHECKPOINT_EVERY_TS,
            checkpoint_load_folder=None,  # Départ garanti de zéro !
            learner_config=PPOLearnerConfigModel(
                n_epochs=config.EPOCHS_PPO,
                batch_size=config.BATCH_SIZE,
                n_minibatches=config.NB_MINIBATCHES,
                ent_coef=config.ENTROPY_DEBUT,
                optimizer_named_parameter_group_kwargs={
                    "actor": {"lr": config.LR_DEBUT},
                    "critic": {"lr": config.LR_DEBUT},
                },
                device=device_str,  # type: ignore[arg-type]
            ),
            experience_buffer_config=ExperienceBufferConfigModel(
                max_size=config.TAILLE_BUFFER,
                trajectory_processor_config=GAETrajectoryProcessorConfigModel(
                    gamma=config.GAE_GAMMA,
                    lmbda=config.GAE_LAMBDA,
                    reward_clip=config.REWARD_CLIP,
                ),
                device="cpu",  # type: ignore[arg-type]
            ),
        ),
        agent_controller_save_folder=str(config.DOSSIER_CHECKPOINTS),
    )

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

    controller = PFSPPoolPPOController(
        actor_critic_factory=creer_reseaux,
        optimizers_factory=creer_optimiseurs,
        experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
        metrics_logger=suivi,
        obs_standardizer=None,
    )
    suivi.controller_ref = controller

    coordinator = LearningCoordinator(
        creer_environnement,
        agent_controller=controller,
        config=cfg_learn,
    )
    suivi.coordinator = coordinator

    try:
        coordinator.start()
    finally:
        suivi.exporter("FIN DE SESSION", nb_eval=24)
        suivi.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL-test-1 v2 — 1v1 Pro Freestyle Self-Play 5 h")
    parser.add_argument("--n-proc", type=int, default=config.NB_ARENES_DEFAUT, help="Arènes 1v1 en parallèle")
    parser.add_argument("--minutes", type=float, default=config.DUREE_MINUTES_DEFAUT, help="Durée totale en minutes (défaut: 300 = 5h)")
    parser.add_argument("--heures", type=float, default=None, help="Durée totale en heures (remplace --minutes)")
    parser.add_argument("--run-name", type=str, default="rl_test_1_v2_5h", help="Nom de la session")
    parser.add_argument("--phase", type=int, default=None, choices=[1, 2, 3, 4, 5], help="Force une phase fixe (debug)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    duree_minutes = args.heures * 60.0 if args.heures is not None else args.minutes
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    entrainer(
        nb_arenes=args.n_proc,
        duree_minutes=duree_minutes,
        run_name=args.run_name,
        phase_forcee=args.phase,
    )


if __name__ == "__main__":
    main()
