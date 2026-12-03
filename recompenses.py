"""Système de récompense progressif v2 en 5 phases (5 × 20 %) avec transitions douces & fondamentaux SSL.

Améliorations clés par rapport à v1 :
  - Rampe douce (`facteur_phase` 0 -> 1 sur 5 % de progression) pour éviter tout choc du Critique PPO.
  - Fondamentaux 1v1 compétitifs : économie de boost, rythme supersonic, arrêts défensifs (saves) et démos.
  - Pont continu de gradient vers le jeu aérien (`hauteur_touche_offensive`) pour briser le gouffre d'exploration.
  - Toutes les mécaniques des phases 2 à 5 (vitesse but, air time offensif, rotations 360°, touches aériennes,
    flip resets physiques, axes distincts Pitch/Yaw/Roll) restent modestes hors but et sont MASSIVEMENT
    récompensées (`BONUS_CONVERSION_BUT`) si l'action offensive occasionne un BUT.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameState

import config

CAGE_ADVERSE_CANONIQUE = np.array(
    [0.0, float(common_values.BACK_WALL_Y), float(common_values.GOAL_HEIGHT) * 0.45],
    dtype=np.float32,
)
DEUX_PI = 2.0 * math.pi


def _unitaire(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros(3, dtype=np.float32)


def calculer_phase_curriculum(progression: float) -> Tuple[int, str]:
    """Retourne `(numero_phase 1..5, libelle)` pour une progression dans `[0.0, 1.0]`."""
    p = min(1.0, max(0.0, float(progression)))
    for debut, fin, num, nom in config.PHASES_CURRICULUM:
        if debut <= p < fin:
            return num, nom
    _, _, num, nom = config.PHASES_CURRICULUM[-1]
    return num, nom


def facteur_activation_phase(progression: float, numero_phase: int, phase_forcee: Optional[int] = None) -> float:
    """Retourne un facteur doux dans `[0.0, 1.0]` pour activer progressivement la phase `numero_phase`."""
    if phase_forcee is not None:
        return 1.0 if phase_forcee >= numero_phase else 0.0
    if numero_phase <= 1:
        return 1.0
    seuil = (numero_phase - 1) * 0.20
    if progression < seuil:
        return 0.0
    rampe = max(1e-4, float(config.RAMPE_TRANSITION))
    return float(min(1.0, (progression - seuil) / rampe))


def lire_progression_courante(phase_forcee: Optional[int] = None) -> Tuple[float, int]:
    """Lit la progression [0..1] et la phase active [1..5] avec latence quasi nulle."""
    if phase_forcee is not None:
        num = max(1, min(5, int(phase_forcee)))
        return (num - 1) * 0.20 + 0.15, num

    env_force = os.environ.get("RL_CURRICULUM_FORCE_PHASE")
    if env_force:
        try:
            num = max(1, min(5, int(env_force)))
            return (num - 1) * 0.20 + 0.15, num
        except ValueError:
            pass

    start_raw = os.environ.get("RL_CURRICULUM_START_TS")
    dur_raw = os.environ.get("RL_CURRICULUM_DURATION_SEC")
    if start_raw and dur_raw:
        try:
            start_ts = float(start_raw)
            dur_sec = max(1.0, float(dur_raw))
            prog = min(1.0, max(0.0, (time.time() - start_ts) / dur_sec))
            num, _ = calculer_phase_curriculum(prog)
            return prog, num
        except ValueError:
            pass

    if config.CHEMIN_CURRICULUM.exists():
        try:
            data = json.loads(config.CHEMIN_CURRICULUM.read_text(encoding="utf-8"))
            prog = float(data.get("progression", 0.0))
            num, _ = calculer_phase_curriculum(prog)
            return prog, num
        except Exception:
            pass

    return 0.0, 1


@dataclass
class ActionOffensiveTracker:
    """Mémoire d'une action offensive en cours pour un joueur (réinitialisée si perte de possession)."""

    temps_depuis_touche: float = 999.0
    temps_air_commun: float = 0.0
    touches_air: int = 0
    rotations_air_tours: float = 0.0
    flip_resets: int = 0
    a_flip_reset_en_attente: bool = False
    cooldown_reset: float = 0.0
    # Cumuls absolus (en radians) sur les 3 axes locaux : [pitch, yaw, roll]
    cumul_axes_rad: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    nb_axes_debloques: int = 0

    def reinitialiser(self) -> None:
        self.temps_depuis_touche = 999.0
        self.temps_air_commun = 0.0
        self.touches_air = 0
        self.rotations_air_tours = 0.0
        self.flip_resets = 0
        self.a_flip_reset_en_attente = False
        self.cooldown_reset = 0.0
        self.cumul_axes_rad.fill(0.0)
        self.nb_axes_debloques = 0

    def nb_axes_distincts(self) -> int:
        return int(np.sum(self.cumul_axes_rad >= config.SEUIL_AXE_ROTATION_RAD))


class MaRecompense(RewardFunction[AgentID, GameState, float]):
    """Récompense progressive v2 en 5 phases (0-20%, 20-40%, 40-60%, 60-80%, 80-100%)."""

    def __init__(
        self,
        dt_step: float = config.TICK_SKIP / float(common_values.TICKS_PER_SECOND),
        phase_forcee: Optional[int] = None,
    ) -> None:
        self.dt_step = float(dt_step)
        self.phase_forcee = phase_forcee
        self._trackers: Dict[AgentID, ActionOffensiveTracker] = {}
        self._prev_has_flip: Dict[AgentID, bool] = {}
        self._prev_has_jumped: Dict[AgentID, bool] = {}
        self._prev_boost: Dict[AgentID, float] = {}
        self._prev_demoed: Dict[AgentID, bool] = {}
        self._prev_vit_balle_vers_cage: Dict[AgentID, float] = {}
        self._prev_ball_vy: Dict[AgentID, float] = {}

    def _etat_canonique(self, car: Car, state: GameState):
        if car.team_num == common_values.ORANGE_TEAM:
            return state.inverted_ball.position, state.inverted_ball.linear_velocity, car.inverted_physics
        return state.ball.position, state.ball.linear_velocity, car.physics

    def _vit_balle_vers_cage(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> float:
        dir_cage = _unitaire(CAGE_ADVERSE_CANONIQUE - ball_pos)
        return float(np.dot(ball_vel, dir_cage)) / float(common_values.BALL_MAX_SPEED)

    def _est_en_plein_air_hors_surfaces(self, pos: np.ndarray) -> bool:
        return (
            float(pos[2]) > 150.0
            and float(pos[2]) < float(common_values.CEILING_Z) - 160.0
            and abs(float(pos[0])) < float(common_values.SIDE_WALL_X) - 240.0
            and abs(float(pos[1])) < float(common_values.BACK_WALL_Y) - 240.0
        )

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self._trackers = {ag: ActionOffensiveTracker() for ag in agents}
        self._prev_has_flip = {}
        self._prev_has_jumped = {}
        self._prev_boost = {}
        self._prev_demoed = {}
        self._prev_vit_balle_vers_cage = {}
        self._prev_ball_vy = {}
        for ag in agents:
            car = initial_state.cars[ag]
            bp, bv, _ = self._etat_canonique(car, initial_state)
            self._prev_has_flip[ag] = bool(car.has_flip)
            self._prev_has_jumped[ag] = bool(car.has_jumped)
            self._prev_boost[ag] = float(car.boost_amount)
            self._prev_demoed[ag] = bool(car.is_demoed)
            self._prev_vit_balle_vers_cage[ag] = self._vit_balle_vers_cage(bp, bv)
            self._prev_ball_vy[ag] = float(bv[1])

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        prog, _ = lire_progression_courante(self.phase_forcee)
        f2 = facteur_activation_phase(prog, 2, self.phase_forcee)
        f3 = facteur_activation_phase(prog, 3, self.phase_forcee)
        f4 = facteur_activation_phase(prog, 4, self.phase_forcee)
        f5 = facteur_activation_phase(prog, 5, self.phase_forcee)

        shaping = config.POIDS_SHAPING
        bonus_but = config.BONUS_CONVERSION_BUT
        dt = self.dt_step

        # Coupe l'action offensive de l'adversaire si un seul joueur reprend la balle
        toucheurs = [ag for ag in agents if state.cars[ag].ball_touches > 0]
        if len(toucheurs) == 1:
            for ag in agents:
                if ag != toucheurs[0] and ag in self._trackers:
                    self._trackers[ag].reinitialiser()

        # Détecte les démolitions nouvellement survenues
        newly_demoed = {
            ag for ag in agents if state.cars[ag].is_demoed and not self._prev_demoed.get(ag, False)
        }

        rewards: Dict[AgentID, float] = {}

        for ag in agents:
            car = state.cars[ag]
            tracker = self._trackers.setdefault(ag, ActionOffensiveTracker())
            bp, bv, phys = self._etat_canonique(car, state)
            car_pos = phys.position
            car_vel = phys.linear_velocity

            tracker.temps_depuis_touche += dt
            if tracker.cooldown_reset > 0.0:
                tracker.cooldown_reset = max(0.0, tracker.cooldown_reset - dt)

            a_touche = car.ball_touches > 0
            if a_touche:
                tracker.temps_depuis_touche = 0.0
            elif tracker.temps_depuis_touche > config.FENETRE_ACTION_OFFENSIVE_SEC:
                tracker.reinitialiser()

            dist_balle = float(np.linalg.norm(bp - car_pos))
            vit_balle_cage = self._vit_balle_vers_cage(bp, bv)
            prev_vit = self._prev_vit_balle_vers_cage.get(ag, vit_balle_cage)
            delta_vit_cage = max(0.0, vit_balle_cage - prev_vit)
            self._prev_vit_balle_vers_cage[ag] = vit_balle_cage

            prev_vy = self._prev_ball_vy.get(ag, float(bv[1]))
            cur_vy = float(bv[1])
            self._prev_ball_vy[ag] = cur_vy

            en_attaque = (
                (tracker.temps_depuis_touche <= config.FENETRE_ACTION_OFFENSIVE_SEC and (float(bp[1]) > -1400.0 or cur_vy > 60.0))
                or (float(bp[1]) > -200.0 and dist_balle < config.DIST_ACTION_AERIENNE_UU)
            )
            voiture_en_air = (not car.on_ground) and (float(car_pos[2]) >= config.HAUTEUR_AIR_VOITURE_UU)
            balle_en_air = float(bp[2]) >= config.HAUTEUR_AIR_BALLE_UU

            r = 0.0

            # =================================================================
            # PHASE 1 (0-20 %) : FONDAMENTAUX 1v1 COMPÉTITIFS (SSL-READY)
            # =================================================================
            dir_car_balle = _unitaire(bp - car_pos)
            vit_vers_balle = float(np.dot(car_vel, dir_car_balle)) / float(common_values.CAR_MAX_SPEED)
            r += shaping["approcher_balle"] * vit_vers_balle
            r += shaping["vitesse_balle_vers_cage"] * vit_balle_cage
            if a_touche:
                r += shaping["touche_base"]

            # Économie de boost (toutes phases 1 à 5) : récompense proportionnelle au boost obtenu (hors respawn démo)
            cur_boost = float(car.boost_amount)
            was_demoed = self._prev_demoed.get(ag, False)
            gain_boost = max(0.0, cur_boost - self._prev_boost.get(ag, cur_boost))
            self._prev_boost[ag] = cur_boost
            if (not car.is_demoed) and (not was_demoed) and gain_boost > 1e-4:
                r += shaping["boost_ramasse"] * (gain_boost / 100.0)
            if car.is_supersonic and vit_vers_balle > 0.0:
                r += shaping["rythme_supersonic"]

            # Arrêt défensif (Save) : repousse une balle dangereuse qui fonçait vers sa propre cage
            if a_touche and float(bp[1]) < -2800.0 and prev_vy < -450.0 and cur_vy > 80.0:
                r += shaping["arret_save"]

            # Démolition de l'adversaire (permet les bumps / air-dribble bumps tactiques)
            for other in newly_demoed:
                if other != ag and state.cars[other].team_num != car.team_num:
                    r += shaping["demo_adverse"]

            # =================================================================
            # PHASE 2 (20-40 %) : + VITESSE TIR, HAUTEUR TOUCHE & AIR TIME OFFENSIF
            # =================================================================
            if f2 > 0.0:
                if a_touche and delta_vit_cage > 0.0:
                    r += f2 * shaping["impulsion_tir_vers_cage"] * delta_vit_cage
                # Pont de gradient continu vers le jeu aérien dès qu'on touche une balle haute en attaque
                if a_touche and en_attaque and float(bp[2]) > 200.0:
                    h_norm = min(1.0, float(bp[2]) / float(common_values.CEILING_Z))
                    r += f2 * shaping["hauteur_touche_offensive"] * h_norm
                if en_attaque and voiture_en_air and balle_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                    tracker.temps_air_commun = min(4.0, tracker.temps_air_commun + dt)
                    r += f2 * shaping["air_time_offensif_par_sec"] * dt

            # =================================================================
            # PHASE 3 (40-60 %) : + ROTATIONS 360° & TOUCHES AÉRIENNES OFFENSIVES
            # =================================================================
            if f3 > 0.0 and en_attaque:
                if a_touche and voiture_en_air and balle_en_air:
                    tracker.touches_air = min(6, tracker.touches_air + 1)
                    r += f3 * shaping["touche_aerienne"]

                if voiture_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                    w_norm = float(np.linalg.norm(phys.angular_velocity))
                    tours_step = (w_norm * dt) / DEUX_PI
                    if tours_step > 1e-4:
                        tracker.rotations_air_tours = min(5.0, tracker.rotations_air_tours + tours_step)
                        if vit_vers_balle > -0.15:
                            r += f3 * shaping["rotation_aerienne_par_tour"] * tours_step

            # =================================================================
            # PHASE 4 (60-80 %) : + FLIP RESETS PHYSIQUES EN PLEIN AIR
            # =================================================================
            prev_flip = self._prev_has_flip.get(ag, True)
            prev_jumped = self._prev_has_jumped.get(ag, False)
            cur_flip = bool(car.has_flip)
            cur_jumped = bool(car.has_jumped)

            if f4 > 0.0:
                en_air_libre = self._est_en_plein_air_hors_surfaces(car_pos)
                contact_4_roues_balle = sum(car.wheels_with_contact) >= 4 and dist_balle < 265.0
                regain_flip = (not prev_flip and cur_flip) or (prev_jumped and not cur_jumped and contact_4_roues_balle)

                if en_air_libre and regain_flip and dist_balle < 265.0 and tracker.cooldown_reset <= 0.0:
                    tracker.flip_resets = min(4, tracker.flip_resets + 1)
                    tracker.a_flip_reset_en_attente = True
                    tracker.cooldown_reset = config.COOLDOWN_FLIP_RESET_SEC
                    tracker.temps_depuis_touche = 0.0
                    r += f4 * shaping["flip_reset_obtenu"]

                if tracker.a_flip_reset_en_attente and car.is_flipping and a_touche:
                    tracker.a_flip_reset_en_attente = False
                    r += f4 * shaping["flip_reset_utilise"]

            self._prev_has_flip[ag] = cur_flip
            self._prev_has_jumped[ag] = cur_jumped

            # =================================================================
            # PHASE 5 (80-100 %) : + AXES DE ROTATION DISTINCTS EN AÉRIENNE
            # =================================================================
            if f5 > 0.0 and en_attaque and voiture_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                w = phys.angular_velocity
                tracker.cumul_axes_rad[0] += abs(float(np.dot(w, phys.right))) * dt    # Pitch
                tracker.cumul_axes_rad[1] += abs(float(np.dot(w, phys.up))) * dt       # Yaw
                tracker.cumul_axes_rad[2] += abs(float(np.dot(w, phys.forward))) * dt  # Roll

                axes_actifs = tracker.nb_axes_distincts()
                if axes_actifs > tracker.nb_axes_debloques:
                    nouveaux = axes_actifs - tracker.nb_axes_debloques
                    tracker.nb_axes_debloques = axes_actifs
                    if axes_actifs >= 2:
                        r += f5 * shaping["axe_supplementaire_debloque"] * float(nouveaux)

            # =================================================================
            # CONCLUSION DE BUT : MULTIPLICATION MASSIVE DE TOUTES LES MÉCANIQUES
            # =================================================================
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    r += shaping["but_marque"]
                    if f2 > 0.0:
                        vit_entree_norm = min(1.0, float(np.linalg.norm(bv)) / float(common_values.BALL_MAX_SPEED))
                        r += f2 * bonus_but["vitesse_balle_but"] * vit_entree_norm
                        r += f2 * bonus_but["air_time_offensif"] * tracker.temps_air_commun
                    if f3 > 0.0:
                        r += f3 * bonus_but["touche_aerienne"] * float(tracker.touches_air)
                        r += f3 * bonus_but["rotation_aerienne"] * tracker.rotations_air_tours
                    if f4 > 0.0:
                        r += f4 * bonus_but["flip_reset"] * float(tracker.flip_resets)
                    if f5 > 0.0:
                        r += f5 * bonus_but["axe_distinct"] * float(tracker.nb_axes_distincts())
                else:
                    r += shaping["but_encaisse"]

            self._prev_demoed[ag] = bool(car.is_demoed)
            rewards[ag] = float(r)

        return rewards
