"""Environnement 1v1 Self-Play RocketSim pour RL-test-1.

Contrat respecté pour RL Forge (Vue 3D Live) :
  - `creer_environnement(render: bool = False)` retourne l'instance `RLGym` 1v1.
  - Observations strictement symétrisées Bleu/Orange (`94` floats float32) pour entraîner
    une seule politique jouant contre elle-même (self-play).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rlgym.api import AgentID, ObsBuilder, RLGym, StateMutator
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.api import Car, GameState
from rlgym.rocket_league.done_conditions import (
    AnyCondition,
    GoalCondition,
    NoTouchTimeoutCondition,
    TimeoutCondition,
)
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

import config
from recompenses import CAGE_ADVERSE_CANONIQUE, MaRecompense, lire_progression_courante

TAILLE_OBSERVATION = 94
NB_ACTIONS = 90


def _unitaire(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros(3, dtype=np.float32)


class MonObservation(ObsBuilder[AgentID, np.ndarray, GameState, Tuple[str, int]]):
    """Observation 1v1 symétrisée (94 floats float32) orientée duel + jeu aérien / flip reset.

    Structure :
      - Balle (9)                : pos(3), vel(3), ang_vel(3)
      - Ma voiture (26)          : pos(3), fwd(3), up(3), vel(3), ang_vel_monde(3),
                                   ang_vel_local [pitch,yaw,roll](3),
                                   [boost, on_ground, has_flip, has_jumped, is_jumping,
                                    is_flipping, air_time_since_jump, is_demoed](8)
      - Adversaire (19)          : pos(3), fwd(3), up(3), vel(3), ang_vel(3),
                                   [boost, on_ground, has_flip, is_demoed](4)
      - Visée locale (6)         : car_to_ball(3), dot(ball,fwd), dot(ball,right), dot(goal,fwd)
      - Pads de boost (34)       : timers normalisés (inversés pour l'équipe Orange)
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
        obs: Dict[AgentID, np.ndarray] = {}
        for ag in agents:
            car = state.cars[ag]
            inverted = car.team_num == common_values.ORANGE_TEAM
            ball = state.inverted_ball if inverted else state.ball
            pads = state.inverted_boost_pad_timers if inverted else state.boost_pad_timers
            phys = car.inverted_physics if inverted else car.physics

            # Trouve l'adversaire 1v1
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

            # Vitesses angulaires en repère LOCAL [pitch, yaw, roll] -> crucial pour rotations & multi-axes !
            ang_local = np.array(
                [
                    float(np.dot(cang, right)),
                    float(np.dot(cang, up)),
                    float(np.dot(cang, fwd)),
                ],
                dtype=np.float32,
            ) * self.ANG_VEL_SCALE

            car_to_ball_raw = bpos - cpos
            dir_ball = _unitaire(car_to_ball_raw)
            dir_goal = _unitaire(CAGE_ADVERSE_CANONIQUE - bpos)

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
                ]
            ).astype(np.float32)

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
    """Spawn 1v1 strictement symétrique adapté à la phase du curriculum.

    - 65 % : Kickoff officiel Rocket League (1v1 classique).
    - 35 % : Situations 1v1 symétriques variées (et à partir de la Phase 2, ballons
      rebondissants / poppés en l'air avec plein de boost pour multiplier les occasions
      d'aériennes, de touches en l'air, de rotations et de flip resets !).
    """

    def __init__(self, phase_forcee: Optional[int] = None) -> None:
        self._kickoff = KickoffMutator()
        self._phase_forcee = phase_forcee

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        rng = np.random.default_rng()
        _, phase = lire_progression_courante(self._phase_forcee)

        # Kickoff classique dans la majorité des épisodes
        proba_kickoff = 0.75 if phase == 1 else 0.55
        if rng.random() < proba_kickoff:
            self._kickoff.apply(state, shared_info)
            return

        # Situation 1v1 symétrique (balle centrale ou légèrement décalée + en l'air en phases 2..5)
        bx = float(rng.uniform(-1800.0, 1800.0))
        if phase >= 2 and rng.random() < 0.65:
            # Ballon poppé en l'air -> provoque directement des duels aériens & setups freestyle !
            bz = float(rng.uniform(450.0, 1150.0))
            bvel = np.array([rng.uniform(-350.0, 350.0), 0.0, rng.uniform(150.0, 480.0)], dtype=np.float32)
            boost = float(rng.uniform(75.0, 100.0))
        else:
            bz = float(common_values.BALL_RESTING_HEIGHT)
            bvel = np.array([rng.uniform(-500.0, 500.0), 0.0, 0.0], dtype=np.float32)
            boost = float(rng.uniform(45.0, 100.0))

        state.ball.position = np.array([bx, 0.0, bz], dtype=np.float32)
        state.ball.linear_velocity = bvel
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        dist_y = float(rng.uniform(1400.0, 3200.0))
        offset_x = float(rng.uniform(-1400.0, 1400.0))

        for car in state.cars.values():
            if car.team_num == common_values.BLUE_TEAM:
                cx = float(np.clip(bx + offset_x, -3400.0, 3400.0))
                cy = -dist_y
            else:
                cx = float(np.clip(bx - offset_x, -3400.0, 3400.0))
                cy = dist_y
            yaw = float(np.arctan2(-cy, bx - cx))
            car.physics.position = np.array([cx, cy, 17.0], dtype=np.float32)
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.physics.euler_angles = np.array([0.0, yaw, 0.0], dtype=np.float32)
            car.boost_amount = boost


def creer_environnement(render: bool = False, phase_forcee: Optional[int] = None) -> RLGym:
    """Assemble l'arène RocketSim 1v1 Self-Play avec curriculum 5 phases."""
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
        action_parser=RepeatAction(LookupTableAction(), repeats=config.TICK_SKIP),
        reward_fn=MaRecompense(phase_forcee=phase_forcee),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=config.TIMEOUT_SANS_TOUCHE_SEC),
            TimeoutCondition(timeout_seconds=config.TIMEOUT_MATCH_SEC),
        ),
        transition_engine=RocketSimEngine(rlbot_delay=True),
        renderer=renderer,
    )
