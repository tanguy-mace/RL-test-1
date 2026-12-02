"""Système de récompense progressif en 5 phases (5 × 20 %) pour le 1v1 Self-Play.

Phases cumulatives synchronisées entre tous les workers via l'horloge du curriculum :
  - Phase 1 (0-20 %)   : Marquer et éviter d'encaisser (+ léger guidage de base 1v1).
  - Phase 2 (20-40 %)  : + Vitesse d'entrée de la balle dans les cages + temps voiture & balle
                           en l'air sur une action offensive.
  - Phase 3 (40-60 %)  : + Nombre de rotations (tours 360°) et de touches de balle dans les airs
                           sur une action offensive.
  - Phase 4 (60-80 %)  : + Nombre de flip resets (détection physique 4 roues sur la balle en l'air).
  - Phase 5 (80-100 %) : + Nombre d'axes de rotation distincts mobilisés en aérienne (Pitch/Yaw/Roll).

Dans TOUTES les phases, les récompenses de style / mécanique sont volontairement modestes hors but
et MASSIVEMENT amplifiées (`BONUS_CONVERSION_BUT`) lorsque l'action offensive occasionne un BUT.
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


def lire_progression_courante(phase_forcee: Optional[int] = None) -> Tuple[float, int]:
    """Lit la progression [0..1] et la phase active [1..5] de manière quasi-instantanée.

    Priorité :
      1. `phase_forcee` passée au constructeur (tests unitaires ou entraînement ciblé)
      2. Variable d'environnement `RL_CURRICULUM_FORCE_PHASE`
      3. Horloge partagée `RL_CURRICULUM_START_TS` + `RL_CURRICULUM_DURATION_SEC` (0 latence IPC)
      4. Fichier `exports/curriculum_state.json` en dernier recours
    """
    if phase_forcee is not None:
        num = max(1, min(5, int(phase_forcee)))
        return (num - 1) * 0.20 + 0.10, num

    env_force = os.environ.get("RL_CURRICULUM_FORCE_PHASE")
    if env_force:
        try:
            num = max(1, min(5, int(env_force)))
            return (num - 1) * 0.20 + 0.10, num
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
    """Mémoire d'une action offensive en cours pour un joueur (réinitialisée si perte de balle)."""

    temps_depuis_touche: float = 999.0
    temps_air_commun: float = 0.0
    touches_air: int = 0
    rotations_air_tours: float = 0.0
    flip_resets: int = 0
    a_flip_reset_en_attente: bool = False
    cooldown_reset: float = 0.0
    # Cumuls absolus (en radians) sur les 3 axes locaux : pitch, yaw, roll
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
    """Récompense progressive en 5 phases (0-20%, 20-40%, 40-60%, 60-80%, 80-100%) pour 1v1 Self-Play."""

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
        self._prev_vit_balle_vers_cage: Dict[AgentID, float] = {}
        self._dernier_toucheur: Optional[AgentID] = None

    def _etat_canonique(self, car: Car, state: GameState):
        """Retourne `(ball_pos, ball_vel, car_phys)` dans le repère où la cage adverse est en `+Y`."""
        if car.team_num == common_values.ORANGE_TEAM:
            return state.inverted_ball.position, state.inverted_ball.linear_velocity, car.inverted_physics
        return state.ball.position, state.ball.linear_velocity, car.physics

    def _vit_balle_vers_cage(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> float:
        dir_cage = _unitaire(CAGE_ADVERSE_CANONIQUE - ball_pos)
        return float(np.dot(ball_vel, dir_cage)) / float(common_values.BALL_MAX_SPEED)

    def _est_en_plein_air_hors_surfaces(self, pos: np.ndarray) -> bool:
        """Vrai uniquement si la voiture est en l'air loin du sol, des murs et du plafond."""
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
        self._prev_vit_balle_vers_cage = {}
        self._dernier_toucheur = None
        for ag in agents:
            car = initial_state.cars[ag]
            bp, bv, _ = self._etat_canonique(car, initial_state)
            self._prev_has_flip[ag] = bool(car.has_flip)
            self._prev_has_jumped[ag] = bool(car.has_jumped)
            self._prev_vit_balle_vers_cage[ag] = self._vit_balle_vers_cage(bp, bv)

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        _, phase = lire_progression_courante(self.phase_forcee)
        shaping = config.POIDS_SHAPING
        bonus_but = config.BONUS_CONVERSION_BUT
        dt = self.dt_step

        # Identifie si quelqu'un a touché la balle sur ce step (si l'adversaire touche -> coupe l'action offensive adverse)
        toucheurs = [ag for ag in agents if state.cars[ag].ball_touches > 0]
        if len(toucheurs) == 1:
            self._dernier_toucheur = toucheurs[0]
            for ag in agents:
                if ag != toucheurs[0] and ag in self._trackers:
                    self._trackers[ag].reinitialiser()

        rewards: Dict[AgentID, float] = {}

        for ag in agents:
            car = state.cars[ag]
            tracker = self._trackers.setdefault(ag, ActionOffensiveTracker())
            bp, bv, phys = self._etat_canonique(car, state)
            car_pos = phys.position
            car_vel = phys.linear_velocity

            # Horloges de l'action offensive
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

            # Action offensive active : possession récente ou balle dans la moitié offensive à portée
            en_attaque = (
                (tracker.temps_depuis_touche <= config.FENETRE_ACTION_OFFENSIVE_SEC and (float(bp[1]) > -1200.0 or float(bv[1]) > 80.0))
                or (float(bp[1]) > 0.0 and dist_balle < config.DIST_ACTION_AERIENNE_UU)
            )
            voiture_en_air = (not car.on_ground) and (float(car_pos[2]) >= config.HAUTEUR_AIR_VOITURE_UU)
            balle_en_air = float(bp[2]) >= config.HAUTEUR_AIR_BALLE_UU

            r = 0.0

            # =================================================================
            # PHASE 1 (0% -> 20%) : FONDAMENTAUX 1v1 — MARQUER & DÉFENDRE
            # =================================================================
            dir_car_balle = _unitaire(bp - car_pos)
            vit_vers_balle = float(np.dot(car_vel, dir_car_balle)) / float(common_values.CAR_MAX_SPEED)
            r += shaping["approcher_balle"] * vit_vers_balle
            r += shaping["vitesse_balle_vers_cage"] * vit_balle_cage
            if a_touche:
                r += shaping["touche_base"]

            # =================================================================
            # PHASE 2 (20% -> 40%) : + VITESSE DU TIR & AIR TIME OFFENSIF
            # =================================================================
            if phase >= 2:
                if a_touche and delta_vit_cage > 0.0:
                    r += shaping["impulsion_tir_vers_cage"] * delta_vit_cage
                if en_attaque and voiture_en_air and balle_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                    tracker.temps_air_commun = min(4.0, tracker.temps_air_commun + dt)
                    r += shaping["air_time_offensif_par_sec"] * dt

            # =================================================================
            # PHASE 3 (40% -> 60%) : + ROTATIONS & TOUCHES AÉRIENNES OFFENSIVES
            # =================================================================
            if phase >= 3 and en_attaque:
                if a_touche and voiture_en_air and balle_en_air:
                    tracker.touches_air = min(6, tracker.touches_air + 1)
                    r += shaping["touche_aerienne"]

                if voiture_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                    w_norm = float(np.linalg.norm(phys.angular_velocity))
                    tours_step = (w_norm * dt) / DEUX_PI
                    if tours_step > 1e-4:
                        tracker.rotations_air_tours = min(5.0, tracker.rotations_air_tours + tours_step)
                        # On ne récompense la rotation hors-but que si la voiture reste engagée vers la balle
                        if vit_vers_balle > -0.1:
                            r += shaping["rotation_aerienne_par_tour"] * tours_step

            # =================================================================
            # PHASE 4 (60% -> 80%) : + FLIP RESETS SUR LA BALLE EN L'AIR
            # =================================================================
            prev_flip = self._prev_has_flip.get(ag, True)
            prev_jumped = self._prev_has_jumped.get(ag, False)
            cur_flip = bool(car.has_flip)
            cur_jumped = bool(car.has_jumped)

            if phase >= 4:
                en_air_libre = self._est_en_plein_air_hors_surfaces(car_pos)
                contact_4_roues_balle = sum(car.wheels_with_contact) >= 4 and dist_balle < 260.0
                regain_flip = (not prev_flip and cur_flip) or (prev_jumped and not cur_jumped and contact_4_roues_balle)

                if en_air_libre and regain_flip and dist_balle < 260.0 and tracker.cooldown_reset <= 0.0:
                    tracker.flip_resets = min(4, tracker.flip_resets + 1)
                    tracker.a_flip_reset_en_attente = True
                    tracker.cooldown_reset = config.COOLDOWN_FLIP_RESET_SEC
                    tracker.temps_depuis_touche = 0.0
                    r += shaping["flip_reset_obtenu"]

                # Bonus supplémentaire si le joueur consomme ensuite son flip reset pour frapper la balle
                if tracker.a_flip_reset_en_attente and car.is_flipping and a_touche:
                    tracker.a_flip_reset_en_attente = False
                    r += shaping["flip_reset_utilise"]

            self._prev_has_flip[ag] = cur_flip
            self._prev_has_jumped[ag] = cur_jumped

            # =================================================================
            # PHASE 5 (80% -> 100%) : + AXES DE ROTATION DISTINCTS EN AÉRIENNE
            # =================================================================
            if phase >= 5 and en_attaque and voiture_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                # Décomposition dans le repère LOCAL de la voiture : [pitch, yaw, roll]
                w = phys.angular_velocity
                w_pitch = abs(float(np.dot(w, phys.right)))
                w_yaw = abs(float(np.dot(w, phys.up)))
                w_roll = abs(float(np.dot(w, phys.forward)))
                tracker.cumul_axes_rad[0] += w_pitch * dt
                tracker.cumul_axes_rad[1] += w_yaw * dt
                tracker.cumul_axes_rad[2] += w_roll * dt

                axes_actifs = tracker.nb_axes_distincts()
                if axes_actifs > tracker.nb_axes_debloques:
                    nouveaux = axes_actifs - tracker.nb_axes_debloques
                    tracker.nb_axes_debloques = axes_actifs
                    if axes_actifs >= 2:
                        r += shaping["axe_supplementaire_debloque"] * float(nouveaux)

            # =================================================================
            # CONCLUSION DE BUT : MULTIPLICATION MASSIVE DE TOUTES LES MÉCANIQUES
            # =================================================================
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    # Base but marqué (Phase 1+)
                    r += shaping["but_marque"]

                    # Phase 2+ : vitesse d'entrée dans les cages + air time offensif converti en but
                    if phase >= 2:
                        vit_entree_norm = min(1.0, float(np.linalg.norm(bv)) / float(common_values.BALL_MAX_SPEED))
                        r += bonus_but["vitesse_balle_but"] * vit_entree_norm
                        r += bonus_but["air_time_offensif"] * tracker.temps_air_commun

                    # Phase 3+ : touches aériennes + rotations 360° converties en but
                    if phase >= 3:
                        r += bonus_but["touche_aerienne"] * float(tracker.touches_air)
                        r += bonus_but["rotation_aerienne"] * tracker.rotations_air_tours

                    # Phase 4+ : flip resets convertis en but
                    if phase >= 4:
                        r += bonus_but["flip_reset"] * float(tracker.flip_resets)

                    # Phase 5 : nombre d'axes distincts mobilisés en aérienne (1..3) converti en but
                    if phase >= 5:
                        r += bonus_but["axe_distinct"] * float(tracker.nb_axes_distincts())
                else:
                    # But encaissé -> forte pénalité dans toutes les phases
                    r += shaping["but_encaisse"]

            rewards[ag] = float(r)

        return rewards
