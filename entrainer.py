"""Entraînement PPO 1v1 Self-Play avec curriculum progressif 5 × 20 % (compatible RL Forge).

Gère automatiquement :
  - le 1v1 contre lui-même (Bleu et Orange partagent le même modèle PPO),
  - la bascule synchronisée des 5 phases de récompense (20 %, 40 %, 60 %, 80 %, 100 % de `--minutes`),
  - les courbes SVG temps réel dans RL Forge + TensorBoard,
  - l'export atomique périodique et final dans `exports/model.pt` (visible en 3D à chaud !),
  - l'arrêt propre sur fin de durée ou `SIGINT` (bouton « Arrêter proprement »).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
from typing import Any, List, Optional, Tuple, cast

import numpy as np
import torch
from pydantic import JsonValue
from rlgym_learn import (
    BaseConfigModel,
    LearningCoordinator,
    LearningCoordinatorConfigModel,
    ProcessConfigModel,
    SerdeTypesModel,
)
from rlgym_learn.pyany_serde import PyAnySerdeType
from rlgym_learn_algos.ppo import (
    ActorCritic,
    BasicCritic,
    DiscreteFF,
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
from env_jeu import creer_environnement
from modele import charger_modele, choisir_action, sauvegarder_modele
from recompenses import calculer_phase_curriculum, lire_progression_courante


def evaluer_self_play(modele_path: str, nb_episodes: int = 16) -> dict[str, float]:
    """Évalue rapidement le modèle en 1v1 contre lui-même (taux de buts, touches, vitesse but)."""
    modele, _ = charger_modele(modele_path, device="cpu")
    env = creer_environnement(render=False)
    buts = 0
    touches = 0
    vitesses_but_kmh: list[float] = []
    temps_air_max_z: list[float] = []

    try:
        for _ in range(nb_episodes):
            obs = env.reset()
            agents = sorted(obs.keys())
            a_touche = False
            max_z = 0.0
            for _ in range(360):  # max 24 s par éval rapide
                actions = {ag: choisir_action(modele, obs[ag], deterministe=False) for ag in agents}
                obs, _, term, trunc = env.step(actions)
                st = env.state
                if any(st.cars[a].ball_touches > 0 for a in agents):
                    a_touche = True
                if float(st.ball.position[2]) > max_z:
                    max_z = float(st.ball.position[2])
                if any(term.values()) or any(trunc.values()):
                    if st.goal_scored:
                        buts += 1
                        vitesses_but_kmh.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                    break
            if a_touche:
                touches += 1
            temps_air_max_z.append(max_z)
    finally:
        env.close()

    return {
        "taux_buts_pct": round(100.0 * buts / max(nb_episodes, 1), 1),
        "taux_touches_pct": round(100.0 * touches / max(nb_episodes, 1), 1),
        "vitesse_tir_moy_kmh": round(float(np.mean(vitesses_but_kmh)) if vitesses_but_kmh else 0.0, 1),
        "altitude_balle_max_uu": round(float(np.mean(temps_air_max_z)) if temps_air_max_z else 0.0, 0),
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


class SuiviCurriculum1v1(PPOMetricsLogger):
    """Suit les 5 phases de 20 %, logue pour RL Forge + TensorBoard et exporte `exports/model.pt`."""

    def __init__(self, duree_minutes: float, run_name: str, phase_forcee: Optional[int] = None) -> None:
        super().__init__()
        self.duree_sec = max(6.0, duree_minutes * 60.0)
        self.phase_forcee = phase_forcee
        self.t_debut = time.monotonic()
        self.t_dernier_export = self.t_debut
        self.derniere_phase_annoncee = 0
        self.derniers_steps = 0
        self.coordinator: LearningCoordinator | None = None
        self.actor_ref: DiscreteFF | None = None
        self.historique: List[dict[str, Any]] = []
        self._writer = SummaryWriter(log_dir=str(config.DOSSIER_LOGS / run_name))

    def exporter(self, etiquette: str, nb_eval: int = 16) -> None:
        if self.actor_ref is None:
            return
        ecoule_min = (time.monotonic() - self.t_debut) / 60.0
        prog, phase = lire_progression_courante(self.phase_forcee)
        _, nom_phase = calculer_phase_curriculum(prog)

        # Sauvegarde initiale puis évaluation 1v1 rapide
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
        self._writer.add_scalar("Eval/Taux_Touches_Pct", stats["taux_touches_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_But_Kmh", stats["vitesse_tir_moy_kmh"], self.derniers_steps)
        self._writer.flush()

        # Format reconnu automatiquement par les courbes SVG temps réel de RL Forge
        print(
            f"\n>>> [{etiquette} P{phase}/5 | {ecoule_min:.1f} min | {self.derniers_steps:,} steps] "
            f"Buts: {stats['taux_buts_pct']:.1f}% | Touches: {stats['taux_touches_pct']:.1f}% | "
            f"Tir moy: {stats['vitesse_tir_moy_kmh']:.1f} km/h | Alt max: {stats['altitude_balle_max_uu']:.0f} uu",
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

        if phase != self.derniere_phase_annoncee:
            if self.derniere_phase_annoncee > 0 and self.actor_ref is not None:
                # Archive un snapshot dédié à la fin de chaque tranche de 20 % (1 h sur 5 h)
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
            self.derniere_phase_annoncee = phase
            _ecrire_etat_curriculum(prog, phase, nom_phase, self.derniers_steps)
            print(f"\n=== TRANSITION CURRICULUM -> {nom_phase} ===", flush=True)

        for groupe, contenu in metrics.items():
            if isinstance(contenu, dict):
                for cle, val in contenu.items():
                    if isinstance(val, (int, float, np.number)):
                        self._writer.add_scalar(f"{groupe}/{cle}", float(val), self.derniers_steps)
        self._writer.add_scalar("Curriculum/Phase", phase, self.derniers_steps)
        self._writer.flush()

        timing = metrics.get("Timing", {})
        ppo = metrics.get("PPO Metrics", {})
        sps = float(timing.get("Overall Steps per Second", 0.0))
        ret_ep = float(ppo.get("Average Undiscounted Episodic Return", 0.0))
        ent = float(ppo.get("Actor Entropy", 0.0))

        # Format parsé en direct par RL Forge
        print(
            f"[{ecoule / 60.0:5.1f}/{self.duree_sec / 60.0:.1f} min | P{phase}/5 ({prog * 100:4.1f}%) | reste {restant / 60.0:4.1f}m] "
            f"steps={self.derniers_steps:>10,} | SPS={sps:>7,.0f} | return_ep={ret_ep:>7.2f} | entropie={ent:.2f}",
            flush=True,
        )

        if time.monotonic() - self.t_dernier_export >= config.EXPORT_TOUTES_LES_MINUTES * 60.0:
            self.t_dernier_export = time.monotonic()
            self.exporter("Checkpoint", nb_eval=16)

        if ecoule >= self.duree_sec and self.coordinator is not None:
            print(f"\nDurée cible ({self.duree_sec / 60.0:.1f} min) atteinte — arrêt propre...", flush=True)
            self.coordinator.config.base_config.timestep_limit = self.coordinator.cumulative_timesteps

    def close(self) -> None:
        self._writer.close()


def entrainer(nb_arenes: int, duree_minutes: float, run_name: str, phase_forcee: Optional[int] = None) -> None:
    """Lance le 1v1 Self-Play avec curriculum 5 × 20 % synchronisé sur tous les workers."""
    # Synchronise l'horloge du curriculum dans l'environnement AVANT le spawn des workers
    os.environ["RL_CURRICULUM_START_TS"] = str(time.time())
    os.environ["RL_CURRICULUM_DURATION_SEC"] = str(max(6.0, duree_minutes * 60.0))
    if phase_forcee is not None:
        os.environ["RL_CURRICULUM_FORCE_PHASE"] = str(phase_forcee)
    else:
        os.environ.pop("RL_CURRICULUM_FORCE_PHASE", None)

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    suivi = SuiviCurriculum1v1(duree_minutes=duree_minutes, run_name=run_name, phase_forcee=phase_forcee)

    def creer_reseaux(
        obs_space: tuple[str, int],
        action_space: tuple[str, int],
        dtype: _dtype,
        device: _device,
        agent_controller: str | None,
    ) -> ActorCritic[str, np.ndarray, np.ndarray]:
        actor = DiscreteFF(obs_space[1], action_space[1], config.COUCHES_CACHEES, dtype, device)
        critic = BasicCritic(obs_space[1], config.COUCHES_CACHEES, dtype, device)
        suivi.actor_ref = actor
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
            timestep_limit=10_000_000_000,
        ),
        process_config=ProcessConfigModel(n_proc=nb_arenes),
        agent_controller_config=PPOAgentControllerConfigModel(
            run_name=run_name,
            run_suffix="",
            timesteps_per_iteration=config.TIMESTEPS_PAR_ITERATION,
            save_every_ts=config.SAVE_CHECKPOINT_EVERY_TS,
            learner_config=PPOLearnerConfigModel(
                n_epochs=config.EPOCHS_PPO,
                batch_size=config.BATCH_SIZE,
                n_minibatches=config.NB_MINIBATCHES,
                ent_coef=config.ENTROPY_COEF,
                optimizer_named_parameter_group_kwargs={
                    "actor": {"lr": config.LEARNING_RATE},
                    "critic": {"lr": config.LEARNING_RATE},
                },
                device=device_str,  # type: ignore[arg-type]
            ),
            experience_buffer_config=ExperienceBufferConfigModel(
                max_size=config.TAILLE_BUFFER,
                trajectory_processor_config=GAETrajectoryProcessorConfigModel(),
                device="cpu",  # type: ignore[arg-type]
            ),
        ),
        agent_controller_save_folder=str(config.DOSSIER_CHECKPOINTS),
    )

    print(
        f"=== RL-test-1 | 1v1 Self-Play + Curriculum 5 × 20 % ===\n"
        f"  Durée      : {duree_minutes / 60.0:.2f} h ({duree_minutes:.1f} min -> {duree_minutes / 5.0:.1f} min / {duree_minutes / 300.0:.2f} h par phase de 20 %)\n"
        f"  Arènes     : {nb_arenes} matchs 1v1 en parallèle ({nb_arenes * 2} voitures) | Device : {device_str}\n"
        f"  Réseau MLP : 94 -> {' -> '.join(map(str, config.COUCHES_CACHEES))} -> 90\n"
        f"  Export 3D  : {config.CHEMIN_MODELE} (toutes les {config.EXPORT_TOUTES_LES_MINUTES:.1f} min + archive par phase)\n",
        flush=True,
    )

    coordinator = LearningCoordinator(
        creer_environnement,
        agent_controller=PPOAgentController(
            actor_critic_factory=creer_reseaux,
            optimizers_factory=creer_optimiseurs,
            experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
            metrics_logger=suivi,
            obs_standardizer=None,
        ),
        config=cfg_learn,
    )
    suivi.coordinator = coordinator

    try:
        coordinator.start()
    finally:
        suivi.exporter("FIN DE SESSION", nb_eval=24)
        suivi.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL-test-1 — 1v1 Self-Play progressif 5 h (5 × 1 h)")
    parser.add_argument("--n-proc", type=int, default=config.NB_ARENES_DEFAUT, help="Arènes 1v1 en parallèle")
    parser.add_argument("--minutes", type=float, default=config.DUREE_MINUTES_DEFAUT, help="Durée totale en minutes (défaut: 300 = 5h)")
    parser.add_argument("--heures", type=float, default=None, help="Durée totale en heures (remplace --minutes si renseigné)")
    parser.add_argument("--run-name", type=str, default="rl_test_1_5h", help="Nom de la session")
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
