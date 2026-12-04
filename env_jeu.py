"""Environnement 1v1 Self-Play v2 — Observations pro (115D), Stalls (92 actions) & Drills mécaniques.

Ce fichier définit TOUT ce qui touche à la simulation du terrain Rocket League :
  1. `ParseurActionsAvecMemoire` : convertit un entier 0..91 en 8 inputs manette répétés sur 8 ticks.
  2. `MonObservation`            : transforme l'état physique (`GameState`) en vecteur de 115 nombres
                                   strictement symétrique entre Bleu et Orange.
  3. `MonSpawn`                  : place les voitures et la balle au début de chaque épisode (matchs + drills).
  4. `creer_environnement`       : assemble l'objet `RLGym` complet (contrat obligatoire RL Forge).
"""

from __future__ import annotations  # Annotations de types modernes

import math                         # Fonctions trigonométriques (atan2, cos, sin, pi) pour orienter les voitures
from typing import Any, Dict, List, Optional, Tuple  # Annotations de types Python

import numpy as np                  # Tableaux numériques float32 pour l'observation et la table d'actions
from rlgym.api import AgentID, ObsBuilder, RLGym, StateMutator  # Interfaces de base RLGym v2
from rlgym.rocket_league import common_values  # Dimensions officielles du stade et vitesses max Rocket League
from rlgym.rocket_league.action_parsers import RepeatAction  # Répète la même action pendant `TICK_SKIP` ticks physiques
from rlgym.rocket_league.api import Car, GameState  # Objets décrivant une voiture et l'état global du terrain
from rlgym.rocket_league.done_conditions import (
    AnyCondition,                   # Déclenche si AU MOINS UNE des sous-conditions est vraie (OU logique)
    GoalCondition,                  # Termine l'épisode dès qu'un but est marqué (`terminated = True`)
    NoTouchTimeoutCondition,        # Coupe l'épisode si personne ne touche la balle pendant N secondes (`truncated = True`)
    TimeoutCondition,               # Coupe l'épisode si la durée max du match est atteinte (`truncated = True`)
)
from rlgym.rocket_league.sim import RocketSimEngine  # Moteur physique C++ RocketSim (120 Hz ultra-rapide)
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence  # Placement initial
from rlgym_tools.rocket_league.action_parsers.advanced_lookup_table_action import (
    AdvancedLookupTableAction,      # Table d'actions pro de 92 combinaisons (90 classiques + 2 stalls gauche/droite)
)

import config                       # Constantes du projet (TICK_SKIP, timeouts...)
from recompenses import CAGE_ADVERSE_CANONIQUE, MaRecompense, lire_progression_courante  # Récompenses et phase active

TAILLE_OBSERVATION = 115            # Nombre exact de floats en sortie de `MonObservation` (et en entrée du réseau)
# Matrice (92, 8) des 92 actions manette : [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
TABLE_ACTIONS_92 = AdvancedLookupTableAction(include_stalls=True)._lookup_table.astype(np.float32)
NB_ACTIONS = int(TABLE_ACTIONS_92.shape[0])  # Taille de sortie du réseau Actor : 92 actions


def _unitaire(v: np.ndarray) -> np.ndarray:
    """Retourne un vecteur directionnel de norme 1 (ou vecteur nul si longueur ~ 0)."""
    n = float(np.linalg.norm(v))    # Longueur euclidienne du vecteur
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros(3, dtype=np.float32)  # Évite division par zéro


class ParseurActionsAvecMemoire(RepeatAction):
    """Parseur 92 actions (avec stalls) qui mémorise les 8 derniers inputs dans `shared_info`.

    Pourquoi mémoriser la dernière action ? Pour permettre à `MonObservation` de donner au réseau
    ses 8 propres inputs du step précédent (`previous_action`), ce qui stabilise énormément les
    enchaînements rapides (double sauts, flips, stalls, air-roll).
    """

    def __init__(self, repeats: int = config.TICK_SKIP) -> None:
        # Enveloppe la table de 92 actions dans RepeatAction pour maintenir chaque action `repeats` ticks (8 ticks = 15 Hz)
        super().__init__(AdvancedLookupTableAction(include_stalls=True), repeats=repeats)

    def reset(
        self,
        agents: List[AgentID],                      # Liste des voitures de l'épisode
        initial_state: GameState,                   # État physique initial
        shared_info: Dict[str, Any],                # Dictionnaire partagé avec `MonObservation`
    ) -> None:
        super().reset(agents, initial_state, shared_info)  # Réinitialise RepeatAction
        # Au début d'un épisode, aucune action n'a encore été jouée -> 8 zéros par voiture
        shared_info["prev_actions"] = {ag: np.zeros(8, dtype=np.float32) for ag in agents}

    def parse_actions(
        self,
        actions: Dict[AgentID, Any],                # Dictionnaire `{agent_id: array([index 0..91])}` fourni par l'IA
        state: GameState,                           # État courant du terrain
        shared_info: Dict[str, Any],                # Dictionnaire partagé
    ) -> Dict[AgentID, np.ndarray]:
        # Transforme chaque index 0..91 en matrice (8 ticks, 8 contrôles manette) pour RocketSim
        repeated = super().parse_actions(actions, state, shared_info)
        prev = shared_info.setdefault("prev_actions", {})  # Récupère le dictionnaire de mémoire
        for ag, mat in repeated.items():            # Pour chaque voiture
            prev[ag] = np.asarray(mat[-1], dtype=np.float32)  # Sauvegarde le vecteur de 8 inputs exécuté au dernier tick
        return repeated                             # Transmet les contrôles manette à RocketSimEngine


class MonObservation(ObsBuilder[AgentID, np.ndarray, GameState, Tuple[str, int]]):
    """Observation 1v1 pro strictement symétrisée (115 floats float32).

    Découpage exact des 115 valeurs (toutes normalisées autour de [-1, +1]) :
      - [0..8]    Balle (9)          : position(3), vitesse(3), vitesse angulaire(3)
      - [9..43]   Ma voiture (35)    : pos(3), forward(3), up(3), vel(3), ang_vel_monde(3),
                                       ang_vel_local [pitch,yaw,roll](3),
                                       [boost, on_ground, has_flip, has_jumped, is_jumping,
                                        is_flipping, air_time_norm, is_demoed](8),
                                       4 roues `wheels_with_contact` [FL,FR,BL,BR](4),
                                       [jump_time_norm, flip_time_norm](2), flip_torque(3)
      - [44..51]  Dernière action(8) : [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
      - [52..70]  Adversaire (19)    : pos(3), fwd(3), up(3), vel(3), ang_vel(3),
                                       [boost, on_ground, has_flip, is_demoed](4)
      - [71..80]  Géométrie (10)     : vecteur car->balle(3), alignements [ball·fwd, ball·right, goal·fwd](3),
                                       distances aux surfaces [mur_x, mur_y, plafond, delta_hauteur](4)
      - [81..114] Pads de boost (34) : timers normalisés (0 = disponible, 1 = vient d'être pris)
    """

    # Facteurs de normalisation pré-calculés une seule fois pour éviter les divisions répétées
    POS_SCALE = np.array(
        [1.0 / common_values.SIDE_WALL_X, 1.0 / common_values.BACK_NET_Y, 1.0 / common_values.CEILING_Z],
        dtype=np.float32,
    )
    BALL_VEL_SCALE = np.float32(1.0 / common_values.BALL_MAX_SPEED)         # Ramène la vitesse balle dans [-1, 1]
    CAR_VEL_SCALE = np.float32(1.0 / common_values.CAR_MAX_SPEED)           # Ramène la vitesse voiture dans [-1, 1]
    ANG_VEL_SCALE = np.float32(1.0 / common_values.CAR_MAX_ANG_VEL)         # Ramène la vitesse angulaire dans [-1, 1]
    PAD_SCALE = np.float32(1.0 / common_values.BIG_PAD_RECHARGE_SECONDS)    # Ramène les timers des 34 pads dans [0, 1]

    def get_obs_space(self, agent: AgentID) -> Tuple[str, int]:
        """Indique à RLGym et rlgym-learn la forme de sortie : un vecteur réel de 115 floats."""
        return "real", TAILLE_OBSERVATION

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        """Aucune mémoire interne à réinitialiser dans MonObservation (tout vient de `state` et `shared_info`)."""
        pass

    def _encoder_adversaire(self, enemy: Optional[Car], inverted: bool) -> np.ndarray:
        """Encode l'état de la voiture adverse en 19 floats normalisés dans le repère du joueur courant."""
        if enemy is None:                           # Sécurité si l'environnement n'a qu'une seule voiture (1v0)
            return np.zeros(19, dtype=np.float32)
        p = enemy.inverted_physics if inverted else enemy.physics  # Inversion à 180° si le joueur courant est Orange
        return np.concatenate(
            [
                p.position.astype(np.float32) * self.POS_SCALE,           # Position adverse (3)
                p.forward.astype(np.float32),                             # Direction avant adverse (3)
                p.up.astype(np.float32),                                  # Direction toit adverse (3)
                p.linear_velocity.astype(np.float32) * self.CAR_VEL_SCALE,# Vitesse linéaire adverse (3)
                p.angular_velocity.astype(np.float32) * self.ANG_VEL_SCALE,# Vitesse de rotation adverse (3)
                np.array(
                    [
                        enemy.boost_amount / 100.0,                       # Boost adverse dans [0, 1]
                        1.0 if enemy.on_ground else 0.0,                  # L'adversaire est-il au sol ?
                        1.0 if enemy.has_flip else 0.0,                   # L'adversaire a-t-il son flip ?
                        1.0 if enemy.is_demoed else 0.0,                  # L'adversaire est-il démoli ?
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

    def build_obs(
        self,
        agents: List[AgentID],                      # Liste des voitures à observer sur ce step
        state: GameState,                           # État physique global RocketSim
        shared_info: Dict[str, Any],                # Contient `prev_actions` rempli par `ParseurActionsAvecMemoire`
    ) -> Dict[AgentID, np.ndarray]:
        """Construit le dictionnaire `{agent_id: vecteur_float32(115,)}` pour chaque joueur."""
        prev_actions = shared_info.get("prev_actions", {})  # Derniers inputs joués par chaque voiture
        obs: Dict[AgentID, np.ndarray] = {}         # Résultat retourné au modèle

        for ag in agents:                           # Construit le vecteur propre à chaque voiture
            car = state.cars[ag]                    # Objet voiture courant
            inverted = car.team_num == common_values.ORANGE_TEAM  # True si Orange -> on retourne tout le terrain à 180°
            ball = state.inverted_ball if inverted else state.ball  # Balle toujours vue en attaquant vers +Y
            pads = state.inverted_boost_pad_timers if inverted else state.boost_pad_timers  # 34 pads symétrisés
            phys = car.inverted_physics if inverted else car.physics  # Physique de ma voiture symétrisée

            enemy: Optional[Car] = None             # Recherche la voiture adverse dans `state.cars`
            for other_id, other_car in state.cars.items():
                if other_id != ag:
                    enemy = other_car
                    break

            # Extraction des vecteurs balle en float32
            bpos = ball.position.astype(np.float32)
            bvel = ball.linear_velocity.astype(np.float32)
            bang = ball.angular_velocity.astype(np.float32)

            # Extraction des vecteurs voiture en float32 (repère local : fwd, right, up)
            cpos = phys.position.astype(np.float32)
            fwd = phys.forward.astype(np.float32)
            right = phys.right.astype(np.float32)
            up = phys.up.astype(np.float32)
            cvel = phys.linear_velocity.astype(np.float32)
            cang = phys.angular_velocity.astype(np.float32)

            # Projette la vitesse angulaire monde sur les 3 axes locaux de la voiture : [pitch, yaw, roll]
            # Indispensable pour que l'IA « sente » sur quels axes elle tourne en l'air (Phase 5)
            ang_local = (
                np.array(
                    [float(np.dot(cang, right)), float(np.dot(cang, up)), float(np.dot(cang, fwd))],
                    dtype=np.float32,
                )
                * self.ANG_VEL_SCALE
            )

            # État individuel des 4 roues (indispensable pour détecter/contrôler les 4 roues d'un flip reset)
            wheels = np.array([1.0 if w else 0.0 for w in car.wheels_with_contact], dtype=np.float32)
            # Couple de flip actif pendant une esquive (3 floats)
            flip_tq = (
                np.asarray(car.flip_torque, dtype=np.float32).reshape(3)
                if car.flip_torque is not None
                else np.zeros(3, dtype=np.float32)
            )
            # 8 inputs manette joués au step précédent
            prev_act = np.asarray(prev_actions.get(ag, np.zeros(8, dtype=np.float32)), dtype=np.float32).reshape(8)

            # Assemblage du bloc « Ma voiture + dernière action » (35 + 8 = 43 floats)
            ego_block = np.concatenate(
                [
                    cpos * self.POS_SCALE,          # Position voiture normalisée (3)
                    fwd,                            # Vecteur avant (3)
                    up,                             # Vecteur toit (3)
                    cvel * self.CAR_VEL_SCALE,      # Vitesse linéaire normalisée (3)
                    cang * self.ANG_VEL_SCALE,      # Vitesse angulaire monde normalisée (3)
                    ang_local,                      # Vitesse angulaire locale [pitch, yaw, roll] (3)
                    np.array(
                        [
                            car.boost_amount / 100.0,                                               # Boost [0..1]
                            1.0 if car.on_ground else 0.0,                                          # Au sol ?
                            1.0 if car.has_flip else 0.0,                                           # Flip disponible ?
                            1.0 if car.has_jumped else 0.0,                                         # A sauté ?
                            1.0 if car.is_jumping else 0.0,                                         # En impulsion de saut ?
                            1.0 if car.is_flipping else 0.0,                                        # En cours de flip ?
                            min(1.0, car.air_time_since_jump / float(common_values.DOUBLEJUMP_MAX_DELAY)),  # Fenêtre de 2e saut
                            1.0 if car.is_demoed else 0.0,                                          # Démolie ?
                        ],
                        dtype=np.float32,
                    ),
                    wheels,                         # Contact des 4 roues (4)
                    np.array(
                        [
                            min(1.0, car.jump_time / float(common_values.JUMP_MAX_TIME)),           # Durée maintenue du saut
                            min(1.0, car.flip_time / float(common_values.FLIP_TORQUE_TIME)),        # Progression du flip
                        ],
                        dtype=np.float32,
                    ),
                    flip_tq,                        # Direction du flip en cours (3)
                    prev_act,                       # Dernière action manette (8)
                ]
            ).astype(np.float32)

            # Bloc géométrie relative & proximité des surfaces (10 floats)
            car_to_ball_raw = bpos - cpos           # Vecteur relatif allant de la voiture vers la balle
            dir_ball = _unitaire(car_to_ball_raw)   # Direction unitaire vers la balle
            dir_goal = _unitaire(CAGE_ADVERSE_CANONIQUE - bpos)  # Direction unitaire balle -> cage adverse
            surf_block = np.array(
                [
                    max(0.0, (float(common_values.SIDE_WALL_X) - abs(float(cpos[0]))) / float(common_values.SIDE_WALL_X)),  # Distance mur latéral
                    max(0.0, (float(common_values.BACK_WALL_Y) - abs(float(cpos[1]))) / float(common_values.BACK_WALL_Y)),  # Distance mur de fond
                    max(0.0, (float(common_values.CEILING_Z) - float(cpos[2])) / float(common_values.CEILING_Z)),           # Distance plafond
                    (float(bpos[2]) - float(cpos[2])) / float(common_values.CEILING_Z),                                     # Différence d'altitude balle - voiture
                ],
                dtype=np.float32,
            )

            aim_block = np.concatenate(
                [
                    car_to_ball_raw * self.POS_SCALE,  # Position relative balle - voiture normalisée (3)
                    np.array(
                        [
                            float(np.dot(dir_ball, fwd)),    # +1 si le nez vise la balle, -1 si dos à la balle
                            float(np.dot(dir_ball, right)),  # +1 si la balle est à droite, -1 si à gauche
                            float(np.dot(dir_goal, fwd)),    # +1 si le nez est aligné avec la direction de tir vers la cage
                        ],
                        dtype=np.float32,
                    ),
                    surf_block,                     # 4 distances murs/plafond/hauteur
                ]
            ).astype(np.float32)

            # Concaténation finale des 6 blocs -> vecteur exactement de longueur 115 (9 + 43 + 19 + 10 + 34 = 115)
            vec = np.concatenate(
                [
                    bpos * self.POS_SCALE,                  # Balle position (3)
                    bvel * self.BALL_VEL_SCALE,             # Balle vitesse (3)
                    bang * self.ANG_VEL_SCALE,              # Balle spin (3)
                    ego_block,                              # Ma voiture + dernière action (43)
                    self._encoder_adversaire(enemy, inverted),  # Adversaire (19)
                    aim_block,                              # Géométrie & surfaces (10)
                    pads.astype(np.float32) * self.PAD_SCALE,   # 34 pads de boost (34)
                ]
            ).astype(np.float32)
            obs[ag] = vec                           # Enregistre l'observation finale pour cet agent

        return obs                                  # Retourne `{blue_id: array(115,), orange_id: array(115,)}`


class MonSpawn(StateMutator[GameState]):
    """Spawn mixte 1v1 : vrais kickoffs/matchs + 3 drills mécaniques ciblés (Wall, Flip Reset, Backboard).

    Permet à l'IA de rencontrer des situations aériennes dès la Phase 2 au lieu d'attendre des
    centaines de millions de steps qu'une balle monte par hasard depuis un kickoff.
    """

    def __init__(self, phase_forcee: Optional[int] = None) -> None:
        self._kickoff = KickoffMutator()            # Générateur officiel des 5 positions de kickoff Rocket League
        self._phase_forcee = phase_forcee           # Phase fixe optionnelle (tests unitaires / debug)

    def _placer_voiture(
        self,
        car: Car,                                   # Objet voiture RocketSim à positionner
        pos: np.ndarray,                            # Position [x, y, z] en Unreal Units
        vel: np.ndarray,                            # Vitesse linéaire [vx, vy, vz]
        euler: np.ndarray,                          # Orientation [pitch, yaw, roll] en radians
        boost: float,                               # Niveau de boost initial [0..100]
        en_air: bool = False,                       # True si la voiture démarre en vol
        deja_saute: bool = False,                   # True si le premier saut a déjà été effectué
        flip_consomme: bool = False,                # True si le flip a déjà été dépensé (utile pour drill flip reset)
    ) -> None:
        """Configure proprement la physique et les drapeaux de saut/flip d'une voiture."""
        car.physics.position = pos.astype(np.float32)
        car.physics.linear_velocity = vel.astype(np.float32)
        car.physics.angular_velocity = np.zeros(3, dtype=np.float32)  # Pas de rotation parasite au départ
        car.physics.euler_angles = euler.astype(np.float32)
        car.boost_amount = float(boost)
        # 4 roues sans contact si en l'air, 4 roues au sol sinon
        car.wheels_with_contact = (False, False, False, False) if en_air else (True, True, True, True)
        car.has_jumped = deja_saute
        car.has_flipped = flip_consomme
        car.has_double_jumped = False
        # Met à jour `air_time_since_jump` pour que `car.has_flip` reflète fidèlement la physique RocketSim
        car.air_time_since_jump = 1.3 if flip_consomme else (0.3 if deja_saute else 0.0)

    def _appliquer_drill(self, state: GameState, kind: str, phase: int, rng: np.random.Generator) -> None:
        """Installe un scénario mécanique 1v1 équilibré (50 % attaquant Bleu, 50 % attaquant Orange)."""
        s = 1.0 if rng.random() < 0.5 else -1.0     # +1 : Bleu attaque vers +Y | -1 : Orange attaque vers -Y
        side = 1.0 if rng.random() < 0.5 else -1.0  # +1 : mur droit (+X) | -1 : mur gauche (-X)
        cars = list(state.cars.values())            # Les 2 voitures du match 1v1
        attaquant = [c for c in cars if (c.team_num == common_values.BLUE_TEAM) == (s > 0)][0]
        defenseur = [c for c in cars if c is not attaquant][0]

        if kind == "wall_air":
            # --- DRILL 1 : Wall-to-Air-Dribble ---
            # Place la balle près d'un mur latéral, lancée vers l'intérieur et vers la cage adverse
            bx = side * float(rng.uniform(3750.0, 3960.0))
            by = s * float(rng.uniform(-400.0, 1800.0))
            bz = float(rng.uniform(420.0, 950.0))
            bvel = np.array([-side * float(rng.uniform(140.0, 380.0)), s * float(rng.uniform(600.0, 1050.0)), float(rng.uniform(380.0, 720.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            # Place l'attaquant en vol juste sous la balle, déjà lancé dans la même direction
            cpos = np.array([bx - side * 120.0, by - s * 220.0, max(220.0, bz - 190.0)], dtype=np.float32)
            cvel = bvel * 0.92 + np.array([0.0, 0.0, 80.0], dtype=np.float32)
            yaw = float(math.atan2(bvel[1], bvel[0]))  # Oriente le nez dans la direction de la vitesse balle
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.45, yaw, 0.0]), boost=float(rng.uniform(80.0, 100.0)), en_air=True, deja_saute=True)

            # Place le défenseur dans sa surface, tourné face à la balle pour défendre
            dpos = np.array([float(rng.uniform(-1200.0, 1200.0)), s * float(rng.uniform(3600.0, 4700.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(50.0, 100.0)))

        elif kind == "midair_reset":
            # --- DRILL 2 : Mid-Air / Flip-Reset ---
            # Place la balle en plein air au centre/attaque en direction de la cage adverse
            bx = float(rng.uniform(-1800.0, 1800.0))
            by = s * float(rng.uniform(300.0, 2400.0))
            bz = float(rng.uniform(680.0, 1180.0))
            bvel = np.array([float(rng.uniform(-250.0, 250.0)), s * float(rng.uniform(650.0, 1150.0)), float(rng.uniform(120.0, 420.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            # Place l'attaquant en vol juste sous la balle
            cpos = np.array([bx - float(rng.uniform(-140.0, 140.0)), by - s * float(rng.uniform(180.0, 320.0)), bz - float(rng.uniform(150.0, 240.0))], dtype=np.float32)
            cvel = bvel + np.array([0.0, s * 120.0, 140.0], dtype=np.float32)
            yaw = float(math.atan2(by - cpos[1], bx - cpos[0]))
            # En Phase 4+, retire le flip dans 75 % des cas et place souvent la voiture sur le dos (roll = pi)
            # pour que le contact des 4 roues sous la balle déclenche immédiatement un vrai flip reset !
            flip_used = phase >= 4 and (rng.random() < 0.75)
            roll = math.pi if (flip_used and rng.random() < 0.5) else float(rng.uniform(-0.6, 0.6))
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.35, yaw, roll]), boost=float(rng.uniform(80.0, 100.0)), en_air=True, deja_saute=True, flip_consomme=flip_used)

            # Défenseur devant sa cage
            dpos = np.array([float(rng.uniform(-1100.0, 1100.0)), s * float(rng.uniform(3900.0, 4850.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(45.0, 100.0)))

        else:
            # --- DRILL 3 : Backboard / Double-Tap & Duel aérien haut ---
            bx = float(rng.uniform(-1600.0, 1600.0))
            by = s * float(rng.uniform(1200.0, 3200.0))
            bz = float(rng.uniform(750.0, 1300.0))
            bvel = np.array([float(rng.uniform(-350.0, 350.0)), s * float(rng.uniform(900.0, 1500.0)), float(rng.uniform(100.0, 400.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            # Attaquant lancé au sol à pleine vitesse (1400 uu/s) derrière la balle pour décoller vers le backboard
            apos = np.array([bx * 0.7, by - s * float(rng.uniform(900.0, 1500.0)), 17.0], dtype=np.float32)
            ayaw = float(math.atan2(by - apos[1], bx - apos[0]))
            avel = np.array([math.cos(ayaw) * 1400.0, math.sin(ayaw) * 1400.0, 0.0], dtype=np.float32)
            self._placer_voiture(attaquant, apos, avel, np.array([0.0, ayaw, 0.0]), boost=float(rng.uniform(80.0, 100.0)))

            # Défenseur dans sa surface
            dpos = np.array([float(rng.uniform(-1400.0, 1400.0)), s * float(rng.uniform(3600.0, 4800.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(60.0, 100.0)))

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        """Appelé par RLGym au tout début de chaque épisode pour choisir le scénario de départ."""
        rng = np.random.default_rng()               # Générateur aléatoire indépendant pour cet épisode
        prog, phase = lire_progression_courante(self._phase_forcee)  # Phase active du curriculum (1..5)

        # Répartition selon la phase :
        # - Phase 1 : 70 % kickoffs + 20 % milieux + 10 % drills doux
        # - Phases 2..5 : 45 % kickoffs + 15 % milieux + 40 % drills mécaniques ciblés
        r = rng.random()
        p_kickoff = 0.70 if phase == 1 else 0.45
        p_mid = p_kickoff + (0.20 if phase == 1 else 0.15)

        if r < p_kickoff:
            self._kickoff.apply(state, shared_info) # Applique un kickoff officiel Rocket League
            return

        if r < p_mid:
            # Scénario milieu de terrain 1v1 symétrique (balle au centre Y=0 avec position X et rebond aléatoires)
            bx = float(rng.uniform(-2200.0, 2200.0))
            bz = float(rng.uniform(93.15, 650.0)) if prog >= 0.10 else float(common_values.BALL_RESTING_HEIGHT)
            bvel = np.array([float(rng.uniform(-650.0, 650.0)), 0.0, float(rng.uniform(0.0, 350.0)) if bz > 120 else 0.0], dtype=np.float32)
            state.ball.position = np.array([bx, 0.0, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            # Place Bleu et Orange en miroir de part et d'autre de la ligne médiane, tournés vers la balle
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

        # Sinon : tire l'un des 3 drills mécaniques avec des probabilités adaptées à la phase courante
        if phase <= 2:
            kind = str(rng.choice(["wall_air", "backboard", "midair_reset"], p=[0.45, 0.35, 0.20]))
        elif phase == 3:
            kind = str(rng.choice(["wall_air", "midair_reset", "backboard"], p=[0.40, 0.35, 0.25]))
        else:
            kind = str(rng.choice(["midair_reset", "wall_air", "backboard"], p=[0.50, 0.35, 0.15]))
        self._appliquer_drill(state, kind, phase, rng)


def creer_environnement(render: bool = False, phase_forcee: Optional[int] = None) -> RLGym:
    """Assemble l'arène RocketSim 1v1 complète (fonction obligatoire du contrat RL Forge)."""
    renderer = None
    if render:                                      # Si on lance une visualisation locale avec l'application RLViser
        from rlgym.rocket_league.rlviser.rlviser_renderer import RLViserRenderer

        renderer = RLViserRenderer(tick_rate=120.0 / config.TICK_SKIP)  # Cadence d'affichage = 15 FPS

    return RLGym(
        state_mutator=MutatorSequence(              # Enchaîne 2 mutateurs au début de chaque épisode :
            FixedTeamSizeMutator(blue_size=1, orange_size=1),  # 1. Crée 1 voiture Bleue + 1 voiture Orange
            MonSpawn(phase_forcee=phase_forcee),               # 2. Place les voitures et la balle (kickoff/drill)
        ),
        obs_builder=MonObservation(),               # Transforme l'état en vecteur 115D symétrique
        action_parser=ParseurActionsAvecMemoire(repeats=config.TICK_SKIP),  # 92 actions maintenues 8 ticks
        reward_fn=MaRecompense(phase_forcee=phase_forcee),     # Récompenses progressives 5 phases
        termination_cond=GoalCondition(),           # `terminated = True` dès qu'un but est marqué (V(s') = 0)
        truncation_cond=AnyCondition(               # `truncated = True` (PPO bootstrappe V(s')) si :
            NoTouchTimeoutCondition(timeout_seconds=config.TIMEOUT_SANS_TOUCHE_SEC),  # 10 s sans touche
            TimeoutCondition(timeout_seconds=config.TIMEOUT_MATCH_SEC),               # ou 75 s écoulées
        ),
        transition_engine=RocketSimEngine(rlbot_delay=True),   # Simule le léger délai manette réel de Rocket League
        renderer=renderer,                          # None pendant l'entraînement (headless) et la Vue 3D RL Forge
    )
