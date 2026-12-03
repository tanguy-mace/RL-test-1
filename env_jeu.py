"""Environnement 1v1 Self-Play v2 — Observations pro (115D), Stalls (92 actions) & Drills mécaniques.

Améliorations v2 :
  - `AdvancedLookupTableAction(include_stalls=True)` : 92 actions incluant les 2 stalls freestyle (flip resets en chaîne).
  - `MonObservation` (115 floats float32, strictement symétrique Bleu/Orange) : ajoute les 4 roues individuelles
    (`wheels_with_contact`), `jump_time`, `flip_time`, `flip_torque`, `previous_action` (8 inputs),
    distances murs/plafond et `delta_hauteur` voiture <-> balle.
  - `MonSpawn` : mélange matchs 1v1 réels (kickoffs + milieu) et 3 drills mécaniques ciblés
    (Wall-to-Air-Dribble, Mid-Air Flip-Reset, Backboard Double-Tap), en alternant attaquant Bleu/Orange
    à 50/50 pour entraîner à la fois le freestyle offensif ET la défense de niveau SSL.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rlgym.api import AgentID, ObsBuilder, RLGym, StateMutator
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import RepeatAction
from rlgym.rocket_league.api import Car, GameState
from rlgym.rocket_league.done_conditions import (
    AnyCondition,
    GoalCondition,
    NoTouchTimeoutCondition,
    TimeoutCondition,
)
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
from rlgym_tools.rocket_league.action_parsers.advanced_lookup_table_action import (
    AdvancedLookupTableAction,
)

import config
from recompenses import CAGE_ADVERSE_CANONIQUE, MaRecompense, lire_progression_courante

TAILLE_OBSERVATION = 115
TABLE_ACTIONS_92 = AdvancedLookupTableAction(include_stalls=True)._lookup_table.astype(np.float32)
NB_ACTIONS = int(TABLE_ACTIONS_92.shape[0])  # 92 actions (90 classiques + 2 stalls freestyle)


def _unitaire(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros(3, dtype=np.float32)


class ParseurActionsAvecMemoire(RepeatAction):
    """Parseur 92 actions (avec stalls) qui mémorise les 8 derniers inputs dans `shared_info`."""

    def __init__(self, repeats: int = config.TICK_SKIP) -> None:
        super().__init__(AdvancedLookupTableAction(include_stalls=True), repeats=repeats)

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        super().reset(agents, initial_state, shared_info)
        shared_info["prev_actions"] = {ag: np.zeros(8, dtype=np.float32) for ag in agents}

    def parse_actions(
        self,
        actions: Dict[AgentID, Any],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, np.ndarray]:
        repeated = super().parse_actions(actions, state, shared_info)
        prev = shared_info.setdefault("prev_actions", {})
        for ag, mat in repeated.items():
            prev[ag] = np.asarray(mat[-1], dtype=np.float32)
        return repeated


class MonObservation(ObsBuilder[AgentID, np.ndarray, GameState, Tuple[str, int]]):
    """Observation 1v1 pro strictement symétrisée (115 floats float32).

    Structure détaillée :
      - Balle (9)                : pos(3), vel(3), ang_vel(3)
      - Ma voiture (35)          : pos(3), fwd(3), up(3), vel(3), ang_vel_monde(3),
                                   ang_vel_local [pitch,yaw,roll](3),
                                   [boost, on_ground, has_flip, has_jumped, is_jumping,
                                    is_flipping, air_time_norm, is_demoed](8),
                                   wheels_with_contact [FL,FR,BL,BR](4),
                                   [jump_time_norm, flip_time_norm](2), flip_torque(3)
      - Dernière action (8)      : [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
      - Adversaire (19)          : pos(3), fwd(3), up(3), vel(3), ang_vel(3),
                                   [boost, on_ground, has_flip, is_demoed](4)
      - Géométrie & surfaces (10): car_to_ball(3), [dot(ball,fwd), dot(ball,right), dot(goal,fwd)](3),
                                   [dist_mur_x, dist_mur_y, dist_plafond, delta_hauteur_balle](4)
      - Pads de boost (34)       : timers normalisés (inversés pour Orange)
    """

    POS_SCALE = np.array(
        [1.0 / common_values.SIDE_WALL_X, 1.0 / common_values.BACK_NET_Y, 1.0 / common_values.CEILING_Z],
        dtype=np.float32,
    )
    BALL_VEL_SCALE = np.float32(1.0 / common_values.BALL_MAX_SPEED)
    CAR_VEL_SCALE = np.float32(1.0 / common_values.CAR_MAX_SPEED)
    ANG_VEL_SCALE = np.float32(1.0 / common_values.CAR_MAX_ANG_VEL)
    PAD_SCALE = np.float32(1.0 / common_values.BIG_PAD_RECHARGE_SECONDS)

    def get_obs_space(self, agent: AgentID) -> Tuple[str, int]:
        return "real", TAILLE_OBSERVATION

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def _encoder_adversaire(self, enemy: Optional[Car], inverted: bool) -> np.ndarray:
        if enemy is None:
            return np.zeros(19, dtype=np.float32)
        p = enemy.inverted_physics if inverted else enemy.physics
        return np.concatenate(
            [
                p.position.astype(np.float32) * self.POS_SCALE,
                p.forward.astype(np.float32),
                p.up.astype(np.float32),
                p.linear_velocity.astype(np.float32) * self.CAR_VEL_SCALE,
                p.angular_velocity.astype(np.float32) * self.ANG_VEL_SCALE,
                np.array(
                    [
                        enemy.boost_amount / 100.0,
                        1.0 if enemy.on_ground else 0.0,
                        1.0 if enemy.has_flip else 0.0,
                        1.0 if enemy.is_demoed else 0.0,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

    def build_obs(
        self,
        agents: List[AgentID],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, np.ndarray]:
        prev_actions = shared_info.get("prev_actions", {})
        obs: Dict[AgentID, np.ndarray] = {}

        for ag in agents:
            car = state.cars[ag]
            inverted = car.team_num == common_values.ORANGE_TEAM
            ball = state.inverted_ball if inverted else state.ball
            pads = state.inverted_boost_pad_timers if inverted else state.boost_pad_timers
            phys = car.inverted_physics if inverted else car.physics

            enemy: Optional[Car] = None
            for other_id, other_car in state.cars.items():
                if other_id != ag:
                    enemy = other_car
                    break

            bpos = ball.position.astype(np.float32)
            bvel = ball.linear_velocity.astype(np.float32)
            bang = ball.angular_velocity.astype(np.float32)

            cpos = phys.position.astype(np.float32)
            fwd = phys.forward.astype(np.float32)
            right = phys.right.astype(np.float32)
            up = phys.up.astype(np.float32)
            cvel = phys.linear_velocity.astype(np.float32)
            cang = phys.angular_velocity.astype(np.float32)

            # Vitesse angulaire locale [pitch, yaw, roll]
            ang_local = (
                np.array(
                    [float(np.dot(cang, right)), float(np.dot(cang, up)), float(np.dot(cang, fwd))],
                    dtype=np.float32,
                )
                * self.ANG_VEL_SCALE
            )

            wheels = np.array([1.0 if w else 0.0 for w in car.wheels_with_contact], dtype=np.float32)
            flip_tq = (
                np.asarray(car.flip_torque, dtype=np.float32).reshape(3)
                if car.flip_torque is not None
                else np.zeros(3, dtype=np.float32)
            )
            prev_act = np.asarray(prev_actions.get(ag, np.zeros(8, dtype=np.float32)), dtype=np.float32).reshape(8)

            ego_block = np.concatenate(
                [
                    cpos * self.POS_SCALE,
                    fwd,
                    up,
                    cvel * self.CAR_VEL_SCALE,
                    cang * self.ANG_VEL_SCALE,
                    ang_local,
                    np.array(
                        [
                            car.boost_amount / 100.0,
                            1.0 if car.on_ground else 0.0,
                            1.0 if car.has_flip else 0.0,
                            1.0 if car.has_jumped else 0.0,
                            1.0 if car.is_jumping else 0.0,
                            1.0 if car.is_flipping else 0.0,
                            min(1.0, car.air_time_since_jump / float(common_values.DOUBLEJUMP_MAX_DELAY)),
                            1.0 if car.is_demoed else 0.0,
                        ],
                        dtype=np.float32,
                    ),
                    wheels,
                    np.array(
                        [
                            min(1.0, car.jump_time / float(common_values.JUMP_MAX_TIME)),
                            min(1.0, car.flip_time / float(common_values.FLIP_TORQUE_TIME)),
                        ],
                        dtype=np.float32,
                    ),
                    flip_tq,
                    prev_act,
                ]
            ).astype(np.float32)

            car_to_ball_raw = bpos - cpos
            dir_ball = _unitaire(car_to_ball_raw)
            dir_goal = _unitaire(CAGE_ADVERSE_CANONIQUE - bpos)
            surf_block = np.array(
                [
                    max(0.0, (float(common_values.SIDE_WALL_X) - abs(float(cpos[0]))) / float(common_values.SIDE_WALL_X)),
                    max(0.0, (float(common_values.BACK_WALL_Y) - abs(float(cpos[1]))) / float(common_values.BACK_WALL_Y)),
                    max(0.0, (float(common_values.CEILING_Z) - float(cpos[2])) / float(common_values.CEILING_Z)),
                    (float(bpos[2]) - float(cpos[2])) / float(common_values.CEILING_Z),
                ],
                dtype=np.float32,
            )

            aim_block = np.concatenate(
                [
                    car_to_ball_raw * self.POS_SCALE,
                    np.array(
                        [
                            float(np.dot(dir_ball, fwd)),
                            float(np.dot(dir_ball, right)),
                            float(np.dot(dir_goal, fwd)),
                        ],
                        dtype=np.float32,
                    ),
                    surf_block,
                ]
            ).astype(np.float32)

            vec = np.concatenate(
                [
                    bpos * self.POS_SCALE,
                    bvel * self.BALL_VEL_SCALE,
                    bang * self.ANG_VEL_SCALE,
                    ego_block,
                    self._encoder_adversaire(enemy, inverted),
                    aim_block,
                    pads.astype(np.float32) * self.PAD_SCALE,
                ]
            ).astype(np.float32)
            obs[ag] = vec

        return obs


class MonSpawn(StateMutator[GameState]):
    """Spawn mixte 1v1 : vrais kickoffs/matchs + 3 drills mécaniques ciblés (Wall, Flip Reset, Double-Tap).

    Répartition dynamique selon la phase :
      - Phase 1 (0-20 %) : 75 % matchs/kickoffs 1v1 + 25 % balles dynamiques / début aérien.
      - Phases 2 à 5     : 60 % matchs/kickoffs 1v1 + 40 % drills mécaniques 1v1 équilibrés
        (50 % attaquant Bleu / 50 % attaquant Orange -> apprend autant à marquer qu'à défendre !).
    """

    def __init__(self, phase_forcee: Optional[int] = None) -> None:
        self._kickoff = KickoffMutator()
        self._phase_forcee = phase_forcee

    def _placer_voiture(
        self,
        car: Car,
        pos: np.ndarray,
        vel: np.ndarray,
        euler: np.ndarray,
        boost: float,
        en_air: bool = False,
        deja_saute: bool = False,
        flip_consomme: bool = False,
    ) -> None:
        car.physics.position = pos.astype(np.float32)
        car.physics.linear_velocity = vel.astype(np.float32)
        car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        car.physics.euler_angles = euler.astype(np.float32)
        car.boost_amount = float(boost)
        car.wheels_with_contact = (False, False, False, False) if en_air else (True, True, True, True)
        car.has_jumped = deja_saute
        car.has_flipped = flip_consomme
        car.has_double_jumped = False
        car.air_time_since_jump = 1.3 if flip_consomme else (0.3 if deja_saute else 0.0)

    def _appliquer_drill(self, state: GameState, kind: str, phase: int, rng: np.random.Generator) -> None:
        # 50/50 : Bleu ou Orange attaque, l'autre défend (symétrie parfaite !)
        s = 1.0 if rng.random() < 0.5 else -1.0  # +1: Bleu attaque +Y | -1: Orange attaque -Y
        side = 1.0 if rng.random() < 0.5 else -1.0  # Mur droit (+X) ou gauche (-X)
        cars = list(state.cars.values())
        attaquant = [c for c in cars if (c.team_num == common_values.BLUE_TEAM) == (s > 0)][0]
        defenseur = [c for c in cars if c is not attaquant][0]

        if kind == "wall_air":
            # Setup Wall-to-Air-Dribble : balle + attaquant lancés vers le haut du mur latéral
            bx = side * float(rng.uniform(3750.0, 3960.0))
            by = s * float(rng.uniform(-400.0, 1800.0))
            bz = float(rng.uniform(420.0, 950.0))
            bvel = np.array([-side * float(rng.uniform(140.0, 380.0)), s * float(rng.uniform(600.0, 1050.0)), float(rng.uniform(380.0, 720.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            # Attaquant juste sous la balle, décollant du mur vers la balle
            cpos = np.array([bx - side * 120.0, by - s * 220.0, max(220.0, bz - 190.0)], dtype=np.float32)
            cvel = bvel * 0.92 + np.array([0.0, 0.0, 80.0], dtype=np.float32)
            yaw = float(math.atan2(bvel[1], bvel[0]))
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.45, yaw, 0.0]), boost=float(rng.uniform(80.0, 100.0)), en_air=True, deja_saute=True)

            # Défenseur dans sa surface de réparation face au jeu
            dpos = np.array([float(rng.uniform(-1200.0, 1200.0)), s * float(rng.uniform(3600.0, 4700.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(50.0, 100.0)))

        elif kind == "midair_reset":
            # Setup Mid-Air / Flip-Reset : attaquant déjà en vol juste sous la balle vers la cage adverse !
            bx = float(rng.uniform(-1800.0, 1800.0))
            by = s * float(rng.uniform(300.0, 2400.0))
            bz = float(rng.uniform(680.0, 1180.0))
            bvel = np.array([float(rng.uniform(-250.0, 250.0)), s * float(rng.uniform(650.0, 1150.0)), float(rng.uniform(120.0, 420.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            cpos = np.array([bx - float(rng.uniform(-140.0, 140.0)), by - s * float(rng.uniform(180.0, 320.0)), bz - float(rng.uniform(150.0, 240.0))], dtype=np.float32)
            cvel = bvel + np.array([0.0, s * 120.0, 140.0], dtype=np.float32)
            yaw = float(math.atan2(by - cpos[1], bx - cpos[0]))
            # En Phase 4+, l'attaquant a déjà consommé son flip -> toucher 4 roues déclenche immédiatement un vrai flip reset !
            flip_used = phase >= 4 and (rng.random() < 0.75)
            roll = math.pi if (flip_used and rng.random() < 0.5) else float(rng.uniform(-0.6, 0.6))
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.35, yaw, roll]), boost=float(rng.uniform(80.0, 100.0)), en_air=True, deja_saute=True, flip_consomme=flip_used)

            dpos = np.array([float(rng.uniform(-1100.0, 1100.0)), s * float(rng.uniform(3900.0, 4850.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(45.0, 100.0)))

        else:
            # Setup Backboard / Double-Tap & High Aerial Duel
            bx = float(rng.uniform(-1600.0, 1600.0))
            by = s * float(rng.uniform(1200.0, 3200.0))
            bz = float(rng.uniform(750.0, 1300.0))
            bvel = np.array([float(rng.uniform(-350.0, 350.0)), s * float(rng.uniform(900.0, 1500.0)), float(rng.uniform(100.0, 400.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            apos = np.array([bx * 0.7, by - s * float(rng.uniform(900.0, 1500.0)), 17.0], dtype=np.float32)
            ayaw = float(math.atan2(by - apos[1], bx - apos[0]))
            avel = np.array([math.cos(ayaw) * 1400.0, math.sin(ayaw) * 1400.0, 0.0], dtype=np.float32)
            self._placer_voiture(attaquant, apos, avel, np.array([0.0, ayaw, 0.0]), boost=float(rng.uniform(80.0, 100.0)))

            dpos = np.array([float(rng.uniform(-1400.0, 1400.0)), s * float(rng.uniform(3600.0, 4800.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(60.0, 100.0)))

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        rng = np.random.default_rng()
        prog, phase = lire_progression_courante(self._phase_forcee)

        # Phase 1 : 70 % kickoffs + 20 % milieux dynamiques + 10 % drills doux (prépare déjà les sauts)
        # Phases 2..5 : 45 % kickoffs + 15 % milieux dynamiques + 40 % drills mécaniques ciblés
        r = rng.random()
        p_kickoff = 0.70 if phase == 1 else 0.45
        p_mid = p_kickoff + (0.20 if phase == 1 else 0.15)

        if r < p_kickoff:
            self._kickoff.apply(state, shared_info)
            return

        if r < p_mid:
            # Milieu de terrain 1v1 symétrique avec vitesse & rebond variés
            bx = float(rng.uniform(-2200.0, 2200.0))
            bz = float(rng.uniform(93.15, 650.0)) if prog >= 0.10 else float(common_values.BALL_RESTING_HEIGHT)
            bvel = np.array([float(rng.uniform(-650.0, 650.0)), 0.0, float(rng.uniform(0.0, 350.0)) if bz > 120 else 0.0], dtype=np.float32)
            state.ball.position = np.array([bx, 0.0, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            dist_y = float(rng.uniform(1400.0, 3400.0))
            off_x = float(rng.uniform(-1500.0, 1500.0))
            boost = float(rng.uniform(50.0, 100.0))
            for car in state.cars.values():
                if car.team_num == common_values.BLUE_TEAM:
                    cx, cy = float(np.clip(bx + off_x, -3400.0, 3400.0)), -dist_y
                else:
                    cx, cy = float(np.clip(bx - off_x, -3400.0, 3400.0)), dist_y
                yaw = float(math.atan2(-cy, bx - cx))
                self._placer_voiture(car, np.array([cx, cy, 17.0]), np.zeros(3), np.array([0.0, yaw, 0.0]), boost=boost)
            return

        # Drills mécaniques ciblés (pondérés selon la phase active !)
        if phase <= 2:
            kind = str(rng.choice(["wall_air", "backboard", "midair_reset"], p=[0.45, 0.35, 0.20]))
        elif phase == 3:
            kind = str(rng.choice(["wall_air", "midair_reset", "backboard"], p=[0.40, 0.35, 0.25]))
        else:
            # Phases 4 & 5 : fort accent sur les setups Flip Reset & Wall-to-Air multi-axes
            kind = str(rng.choice(["midair_reset", "wall_air", "backboard"], p=[0.50, 0.35, 0.15]))
        self._appliquer_drill(state, kind, phase, rng)


def creer_environnement(render: bool = False, phase_forcee: Optional[int] = None) -> RLGym:
    """Assemble l'arène RocketSim 1v1 Self-Play v2 (115D obs, 92 actions + stalls, drills + 5 phases)."""
    renderer = None
    if render:
        from rlgym.rocket_league.rlviser.rlviser_renderer import RLViserRenderer

        renderer = RLViserRenderer(tick_rate=120.0 / config.TICK_SKIP)

    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1),
            MonSpawn(phase_forcee=phase_forcee),
        ),
        obs_builder=MonObservation(),
        action_parser=ParseurActionsAvecMemoire(repeats=config.TICK_SKIP),
        reward_fn=MaRecompense(phase_forcee=phase_forcee),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=config.TIMEOUT_SANS_TOUCHE_SEC),
            TimeoutCondition(timeout_seconds=config.TIMEOUT_MATCH_SEC),
        ),
        transition_engine=RocketSimEngine(rlbot_delay=True),
        renderer=renderer,
    )
