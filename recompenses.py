"""Système de récompense progressif v2 en 5 phases (5 × 20 %) avec transitions douces & fondamentaux SSL.

Ce fichier décide de combien de points (positifs ou négatifs) chaque voiture reçoit à chaque step.
Principes clés :
  - Rampe douce (`facteur_phase` 0 -> 1 sur 5 % de progression) pour éviter tout choc du Critique PPO.
  - Fondamentaux 1v1 compétitifs actifs sur toutes les phases : buts, défense, boost, saves, démos.
  - Mécaniques freestyle (phases 2 à 5) modestement récompensées pendant le jeu et MASSIVEMENT
    amplifiées (`BONUS_CONVERSION_BUT`) si l'action aboutit à un BUT.
"""

from __future__ import annotations  # Annotations de types modernes

import json                         # Lecture du fichier JSON de secours curriculum_state.json
import math                         # Constante pi (conversion radians -> tours 360°)
import os                           # Lecture des variables d'environnement partagées avec les workers
import time                         # Horodatage temps réel pour calculer l'avancement du curriculum
from dataclasses import dataclass, field  # Structuration propre de la mémoire par joueur
from typing import Any, Dict, List, Optional, Tuple  # Types Python

import numpy as np                  # Calculs vectoriels (normes, produits scalaires)
from rlgym.api import AgentID, RewardFunction  # Classe de base d'une fonction de récompense RLGym v2
from rlgym.rocket_league import common_values  # Constantes officielles du stade Rocket League
from rlgym.rocket_league.api import Car, GameState  # Structures d'état d'une voiture et du terrain

import config                       # Tous les seuils et poids définis dans config.py

# Centre de la cage adverse dans le repère CANONIQUE (où l'on attaque toujours vers +Y)
CAGE_ADVERSE_CANONIQUE = np.array(
    [0.0, float(common_values.BACK_WALL_Y), float(common_values.GOAL_HEIGHT) * 0.45],
    dtype=np.float32,
)
DEUX_PI = 2.0 * math.pi             # 1 tour complet (360°) en radians


def _unitaire(v: np.ndarray) -> np.ndarray:
    """Retourne le vecteur normalisé de norme 1 (ou vecteur nul si `v` est trop petit)."""
    n = float(np.linalg.norm(v))    # Calcule la longueur euclidienne ||v||
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros(3, dtype=np.float32)  # Évite division par zéro


def calculer_phase_curriculum(progression: float) -> Tuple[int, str]:
    """Retourne `(numero_phase 1..5, libelle)` pour une progression dans `[0.0, 1.0]`."""
    p = min(1.0, max(0.0, float(progression)))      # Borne la progression entre 0 % et 100 %
    for debut, fin, num, nom in config.PHASES_CURRICULUM:  # Parcourt les 5 tranches de 20 %
        if debut <= p < fin:                        # Si la progression tombe dans cette tranche
            return num, nom                         # Retourne le numéro (1..5) et le texte descriptif
    _, _, num, nom = config.PHASES_CURRICULUM[-1]   # Cas limite exact p == 1.0 : renvoie la phase 5
    return num, nom


def facteur_activation_phase(progression: float, numero_phase: int, phase_forcee: Optional[int] = None) -> float:
    """Retourne un coefficient continu dans `[0.0, 1.0]` activant doucement la phase `numero_phase`.

    Exemple : la phase 2 commence à 20 % (0.20) et monte linéairement de 0.0 à 1.0 entre 20 % et 25 %
    (car RAMPE_TRANSITION = 0.05). Cela évite une discontinuité brutale des récompenses.
    """
    if phase_forcee is not None:                    # Mode debug/test : activation binaire nette
        return 1.0 if phase_forcee >= numero_phase else 0.0
    if numero_phase <= 1:                           # La phase 1 est toujours active à 100 % dès le départ
        return 1.0
    seuil = (numero_phase - 1) * 0.20               # Phase 2 -> 0.20, Phase 3 -> 0.40, Phase 4 -> 0.60, Phase 5 -> 0.80
    if progression < seuil:                         # Avant le seuil, la phase est totalement inactive
        return 0.0
    rampe = max(1e-4, float(config.RAMPE_TRANSITION))  # Largeur de la rampe de montée (0.05 = 5 %)
    return float(min(1.0, (progression - seuil) / rampe))  # Interpolation linéaire plafonnée à 1.0


def lire_progression_courante(phase_forcee: Optional[int] = None) -> Tuple[float, int]:
    """Lit la progression `[0..1]` et la phase active `[1..5]` sans accès disque pendant l'entraînement.

    Les variables d'environnement `RL_CURRICULUM_START_TS` et `RL_CURRICULUM_DURATION_SEC` sont
    définies une fois au démarrage par `entrainer.py` et héritées par tous les workers CPU.
    """
    if phase_forcee is not None:                    # Si une phase fixe est passée en argument (ex. tests unitaires)
        num = max(1, min(5, int(phase_forcee)))
        return (num - 1) * 0.20 + 0.15, num         # Renvoie un point au milieu de cette phase (rampe déjà à 1.0)

    env_force = os.environ.get("RL_CURRICULUM_FORCE_PHASE")  # Option CLI --phase (debug)
    if env_force:
        try:
            num = max(1, min(5, int(env_force)))
            return (num - 1) * 0.20 + 0.15, num
        except ValueError:
            pass

    start_raw = os.environ.get("RL_CURRICULUM_START_TS")     # Timestamp Unix du début de l'entraînement
    dur_raw = os.environ.get("RL_CURRICULUM_DURATION_SEC")   # Durée totale cible en secondes
    if start_raw and dur_raw:
        try:
            start_ts = float(start_raw)
            dur_sec = max(1.0, float(dur_raw))
            prog = min(1.0, max(0.0, (time.time() - start_ts) / dur_sec))  # Ratio temps écoulé / durée totale
            num, _ = calculer_phase_curriculum(prog)
            return prog, num
        except ValueError:
            pass

    if config.CHEMIN_CURRICULUM.exists():           # Repli : lit le JSON si exécuté hors entrainer.py (ex. viewer 3D)
        try:
            data = json.loads(config.CHEMIN_CURRICULUM.read_text(encoding="utf-8"))
            prog = float(data.get("progression", 0.0))
            num, _ = calculer_phase_curriculum(prog)
            return prog, num
        except Exception:
            pass

    return 0.0, 1                                   # Valeur par défaut sûre : début de Phase 1


@dataclass
class ActionOffensiveTracker:
    """Mémoire d'une action offensive en cours pour un joueur (remise à zéro si perte de possession).

    Ces compteurs accumulent le style réalisé pendant l'action afin de verser un gros
    `BONUS_CONVERSION_BUT` au moment exact où la balle franchit la ligne de but.
    """

    temps_depuis_touche: float = 999.0              # Temps écoulé (s) depuis le dernier contact du joueur avec la balle
    temps_air_commun: float = 0.0                   # Temps cumulé (s) où voiture + balle sont en l'air ensemble
    touches_air: int = 0                            # Nombre de touches aériennes dans l'action offensive
    rotations_air_tours: float = 0.0                # Nombre cumulé de tours 360° réalisés en l'air
    flip_resets: int = 0                            # Nombre de flip resets physiques obtenus dans l'action
    a_flip_reset_en_attente: bool = False           # True si le joueur vient d'obtenir un reset pas encore consommé
    cooldown_reset: float = 0.0                     # Temps restant avant de pouvoir compter un nouveau flip reset
    cumul_axes_rad: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))  # Radians cumulés [pitch, yaw, roll]
    nb_axes_debloques: int = 0                      # Nombre d'axes locaux ayant déjà dépassé 90° dans cette action

    def reinitialiser(self) -> None:
        """Remet tous les compteurs d'action offensive à zéro (ex. perte de balle ou timeout)."""
        self.temps_depuis_touche = 999.0
        self.temps_air_commun = 0.0
        self.touches_air = 0
        self.rotations_air_tours = 0.0
        self.flip_resets = 0
        self.a_flip_reset_en_attente = False
        self.cooldown_reset = 0.0
        self.cumul_axes_rad.fill(0.0)               # Remet les 3 cumuls d'angles à 0 sans réallouer le tableau
        self.nb_axes_debloques = 0

    def nb_axes_distincts(self) -> int:
        """Compte combien d'axes locaux (0, 1, 2 ou 3) ont cumulé au moins 90° (pi/2 rad)."""
        return int(np.sum(self.cumul_axes_rad >= config.SEUIL_AXE_ROTATION_RAD))


class MaRecompense(RewardFunction[AgentID, GameState, float]):
    """Fonction de récompense progressive v2 en 5 phases (0-20 %, 20-40 %, 40-60 %, 60-80 %, 80-100 %)."""

    def __init__(
        self,
        dt_step: float = config.TICK_SKIP / float(common_values.TICKS_PER_SECOND),  # Durée physique d'1 step (8/120 = 0.0667 s)
        phase_forcee: Optional[int] = None,         # Permet de figer une phase en tests unitaires
    ) -> None:
        self.dt_step = float(dt_step)               # Pas de temps (en secondes) entre deux appels à get_rewards()
        self.phase_forcee = phase_forcee            # Phase forcée éventuelle (None = automatique selon le temps)
        self._trackers: Dict[AgentID, ActionOffensiveTracker] = {}  # Mémoire d'action offensive par joueur
        self._prev_has_flip: Dict[AgentID, bool] = {}       # État `has_flip` au step précédent (détection regain de flip)
        self._prev_has_jumped: Dict[AgentID, bool] = {}     # État `has_jumped` au step précédent
        self._prev_boost: Dict[AgentID, float] = {}         # Quantité de boost au step précédent (calcul du gain de boost)
        self._prev_demoed: Dict[AgentID, bool] = {}         # État `is_demoed` au step précédent (anti-faux boost au respawn)
        self._prev_vit_balle_vers_cage: Dict[AgentID, float] = {}  # Vitesse balle vers cage précédente (calcul de l'impulsion tir)
        self._prev_ball_vy: Dict[AgentID, float] = {}       # Vitesse Y précédente de la balle (détection des saves)

    def _etat_canonique(self, car: Car, state: GameState):
        """Retourne `(ball_pos, ball_vel, car_physics)` toujours orientés pour attaquer vers +Y.

        Pour Orange, RLGym fournit des versions déjà tournées à 180° (`inverted_ball`, `inverted_physics`),
        ce qui permet d'écrire toute la logique de récompense une seule fois pour les deux équipes.
        """
        if car.team_num == common_values.ORANGE_TEAM:
            return state.inverted_ball.position, state.inverted_ball.linear_velocity, car.inverted_physics
        return state.ball.position, state.ball.linear_velocity, car.physics

    def _vit_balle_vers_cage(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> float:
        """Projette la vitesse de la balle sur la direction de la cage adverse, normalisée dans [-1, +1]."""
        dir_cage = _unitaire(CAGE_ADVERSE_CANONIQUE - ball_pos)  # Vecteur unitaire balle -> centre cage adverse
        return float(np.dot(ball_vel, dir_cage)) / float(common_values.BALL_MAX_SPEED)  # Produit scalaire normalisé

    def _est_en_plein_air_hors_surfaces(self, pos: np.ndarray) -> bool:
        """Retourne True uniquement si la voiture est en plein air, loin du sol, du plafond et des 4 murs.

        Indispensable pour garantir qu'un flip reset vient bien de la BALLE et pas d'un mur ou du sol.
        """
        return (
            float(pos[2]) > 150.0                                       # Au-dessus du sol
            and float(pos[2]) < float(common_values.CEILING_Z) - 160.0  # Sous le plafond
            and abs(float(pos[0])) < float(common_values.SIDE_WALL_X) - 240.0  # Loin des murs latéraux
            and abs(float(pos[1])) < float(common_values.BACK_WALL_Y) - 240.0  # Loin des murs de fond
        )

    def reset(
        self,
        agents: List[AgentID],                      # Liste des identifiants des voitures présentes dans l'arène
        initial_state: GameState,                   # État initial au début de l'épisode (kickoff ou drill)
        shared_info: Dict[str, Any],                # Dictionnaire partagé entre obs/spawn/reward
    ) -> None:
        """Réinitialise toutes les mémoires internes au début de chaque nouvel épisode."""
        self._trackers = {ag: ActionOffensiveTracker() for ag in agents}  # Nouveau tracker vierge par joueur
        self._prev_has_flip = {}
        self._prev_has_jumped = {}
        self._prev_boost = {}
        self._prev_demoed = {}
        self._prev_vit_balle_vers_cage = {}
        self._prev_ball_vy = {}
        for ag in agents:                           # Enregistre l'état initial de chaque voiture comme « step précédent »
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
        agents: List[AgentID],                      # Liste des agents à noter sur ce step
        state: GameState,                           # Nouvel état physique après exécution des actions
        is_terminated: Dict[AgentID, bool],         # True si l'épisode vient de se terminer (but marqué)
        is_truncated: Dict[AgentID, bool],          # True si l'épisode vient d'être coupé (timeout)
        shared_info: Dict[str, Any],                # Dictionnaire partagé de l'épisode
    ) -> Dict[AgentID, float]:
        """Calcule et retourne la récompense `{agent_id: float}` pour chaque joueur sur le step courant."""
        prog, _ = lire_progression_courante(self.phase_forcee)           # Progression globale [0.0..1.0]
        f2 = facteur_activation_phase(prog, 2, self.phase_forcee)        # Facteur doux [0..1] de la phase 2 (20-40 %)
        f3 = facteur_activation_phase(prog, 3, self.phase_forcee)        # Facteur doux [0..1] de la phase 3 (40-60 %)
        f4 = facteur_activation_phase(prog, 4, self.phase_forcee)        # Facteur doux [0..1] de la phase 4 (60-80 %)
        f5 = facteur_activation_phase(prog, 5, self.phase_forcee)        # Facteur doux [0..1] de la phase 5 (80-100 %)

        shaping = config.POIDS_SHAPING              # Alias local vers les poids step-by-step
        bonus_but = config.BONUS_CONVERSION_BUT     # Alias local vers les gros bonus de conversion sur but
        dt = self.dt_step                           # Durée du pas de temps (0.0667 s)

        # Si un seul joueur touche la balle, il reprend la possession -> on coupe le tracker offensif de l'adversaire
        toucheurs = [ag for ag in agents if state.cars[ag].ball_touches > 0]
        if len(toucheurs) == 1:
            for ag in agents:
                if ag != toucheurs[0] and ag in self._trackers:
                    self._trackers[ag].reinitialiser()

        # Identifie les voitures qui viennent tout juste d'être démolies sur CE step précis
        newly_demoed = {
            ag for ag in agents if state.cars[ag].is_demoed and not self._prev_demoed.get(ag, False)
        }

        rewards: Dict[AgentID, float] = {}          # Dictionnaire résultat retourné à RLGym

        for ag in agents:                           # Calcule la récompense indépendamment pour Bleu puis Orange
            car = state.cars[ag]                    # Objet voiture du joueur courant
            tracker = self._trackers.setdefault(ag, ActionOffensiveTracker())  # Tracker offensif du joueur
            bp, bv, phys = self._etat_canonique(car, state)  # Position/vitesse balle & physique voiture en repère +Y
            car_pos = phys.position                 # Position [x, y, z] de la voiture
            car_vel = phys.linear_velocity          # Vitesse [vx, vy, vz] de la voiture

            tracker.temps_depuis_touche += dt       # Incrémente le temps écoulé depuis la dernière touche
            if tracker.cooldown_reset > 0.0:        # Décrémente le cooldown anti double-détection de flip reset
                tracker.cooldown_reset = max(0.0, tracker.cooldown_reset - dt)

            a_touche = car.ball_touches > 0         # True si la voiture a touché la balle durant ce step
            if a_touche:
                tracker.temps_depuis_touche = 0.0   # Rafraîchit la fenêtre d'action offensive
            elif tracker.temps_depuis_touche > config.FENETRE_ACTION_OFFENSIVE_SEC:
                tracker.reinitialiser()             # Action offensive expirée (> 5.5 s sans contact)

            dist_balle = float(np.linalg.norm(bp - car_pos))  # Distance euclidienne voiture <-> balle
            vit_balle_cage = self._vit_balle_vers_cage(bp, bv)  # Vitesse actuelle de la balle vers la cage adverse
            prev_vit = self._prev_vit_balle_vers_cage.get(ag, vit_balle_cage)  # Vitesse au step précédent
            delta_vit_cage = max(0.0, vit_balle_cage - prev_vit)  # Gain positif d'impulsion vers la cage adverse
            self._prev_vit_balle_vers_cage[ag] = vit_balle_cage   # Mémorise pour le step suivant

            prev_vy = self._prev_ball_vy.get(ag, float(bv[1]))  # Composante Y précédente de la vitesse balle
            cur_vy = float(bv[1])                               # Composante Y courante (> 0 vers cage adverse, < 0 vers la nôtre)
            self._prev_ball_vy[ag] = cur_vy                     # Mémorise pour le step suivant

            # Considère le joueur « en attaque » s'il a touché la balle récemment en moitié offensive / vers l'avant
            en_attaque = (
                (tracker.temps_depuis_touche <= config.FENETRE_ACTION_OFFENSIVE_SEC and (float(bp[1]) > -1400.0 or cur_vy > 60.0))
                or (float(bp[1]) > -200.0 and dist_balle < config.DIST_ACTION_AERIENNE_UU)
            )
            voiture_en_air = (not car.on_ground) and (float(car_pos[2]) >= config.HAUTEUR_AIR_VOITURE_UU)  # Voiture en vol
            balle_en_air = float(bp[2]) >= config.HAUTEUR_AIR_BALLE_UU                                     # Balle en l'air

            r = 0.0                                 # Accumulateur de récompense pour ce joueur sur ce step

            # =================================================================
            # PHASE 1 (0-20 %, active sur TOUTES les phases) : FONDAMENTAUX 1v1
            # =================================================================
            dir_car_balle = _unitaire(bp - car_pos) # Direction unitaire voiture -> balle
            vit_vers_balle = float(np.dot(car_vel, dir_car_balle)) / float(common_values.CAR_MAX_SPEED)  # Vitesse signée vers la balle
            r += shaping["approcher_balle"] * vit_vers_balle           # Encourage à aller vers la balle (+), punit de reculer (-)
            r += shaping["vitesse_balle_vers_cage"] * vit_balle_cage   # Encourage à envoyer la balle vers la cage adverse
            if a_touche:
                r += shaping["touche_base"]                            # Petite prime de contact balle

            # Économie de boost (toutes phases 1 à 5) : récompense proportionnelle au boost obtenu (hors respawn démo)
            cur_boost = float(car.boost_amount)                        # Boost courant sur [0.0..100.0]
            was_demoed = self._prev_demoed.get(ag, False)              # Était-on démoli au step précédent ?
            gain_boost = max(0.0, cur_boost - self._prev_boost.get(ag, cur_boost))  # Boost gagné sur ce step
            self._prev_boost[ag] = cur_boost                           # Mémorise le boost courant
            if (not car.is_demoed) and (not was_demoed) and gain_boost > 1e-4:      # Exclut le respawn démo (0 -> 33.3)
                r += shaping["boost_ramasse"] * (gain_boost / 100.0)   # +0.12 petit pad / +1.00 gros pad
            if car.is_supersonic and vit_vers_balle > 0.0:             # Récompense le jeu rapide lorsqu'on attaque la balle
                r += shaping["rythme_supersonic"]

            # Arrêt défensif (Save) : touche dans notre surface (-Y) renvoyant une balle rapide qui venait vers notre cage
            if a_touche and float(bp[1]) < -2800.0 and prev_vy < -450.0 and cur_vy > 80.0:
                r += shaping["arret_save"]

            # Démolition d'un adversaire : récompense les bumps / démos tactiques
            for other in newly_demoed:
                if other != ag and state.cars[other].team_num != car.team_num:
                    r += shaping["demo_adverse"]

            # =================================================================
            # PHASE 2 (20-40 %) : + VITESSE TIR, HAUTEUR TOUCHE & AIR TIME OFFENSIF
            # =================================================================
            if f2 > 0.0:                            # Exécuté uniquement dès que la phase 2 s'active (>= 20 %)
                if a_touche and delta_vit_cage > 0.0:                  # Récompense les frappes puissantes vers la cage
                    r += f2 * shaping["impulsion_tir_vers_cage"] * delta_vit_cage
                # Pont de gradient continu vers le jeu aérien : plus on touche la balle haut, plus ça paie
                if a_touche and en_attaque and float(bp[2]) > 200.0:
                    h_norm = min(1.0, float(bp[2]) / float(common_values.CEILING_Z))
                    r += f2 * shaping["hauteur_touche_offensive"] * h_norm
                # Cumule le temps passé ensemble en l'air (voiture + balle proches) en phase offensive
                if en_attaque and voiture_en_air and balle_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                    tracker.temps_air_commun = min(4.0, tracker.temps_air_commun + dt)  # Plafonné à 4 s
                    r += f2 * shaping["air_time_offensif_par_sec"] * dt

            # =================================================================
            # PHASE 3 (40-60 %) : + ROTATIONS 360° & TOUCHES AÉRIENNES OFFENSIVES
            # =================================================================
            if f3 > 0.0 and en_attaque:             # Exécuté dès 40 % uniquement en phase offensive
                if a_touche and voiture_en_air and balle_en_air:       # Contact aérien voiture + balle en l'air
                    tracker.touches_air = min(6, tracker.touches_air + 1)  # Compte jusqu'à 6 touches aériennes par action
                    r += f3 * shaping["touche_aerienne"]

                if voiture_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:  # Rotation aérienne proche de la balle
                    w_norm = float(np.linalg.norm(phys.angular_velocity))  # Vitesse angulaire totale (rad/s)
                    tours_step = (w_norm * dt) / DEUX_PI                   # Fraction de tour 360° accomplie sur ce step
                    if tours_step > 1e-4:
                        tracker.rotations_air_tours = min(5.0, tracker.rotations_air_tours + tours_step)  # Plafonné à 5 tours
                        if vit_vers_balle > -0.15:                         # Uniquement si on reste orienté vers l'action
                            r += f3 * shaping["rotation_aerienne_par_tour"] * tours_step

            # =================================================================
            # PHASE 4 (60-80 %) : + FLIP RESETS PHYSIQUES EN PLEIN AIR
            # =================================================================
            prev_flip = self._prev_has_flip.get(ag, True)      # Avait-on son flip au step précédent ?
            prev_jumped = self._prev_has_jumped.get(ag, False) # Avait-on déjà sauté au step précédent ?
            cur_flip = bool(car.has_flip)                      # A-t-on son flip maintenant ?
            cur_jumped = bool(car.has_jumped)                  # Est-on en état « a sauté » maintenant ?

            if f4 > 0.0:                            # Exécuté dès 60 %
                en_air_libre = self._est_en_plein_air_hors_surfaces(car_pos)  # Exclut sol, plafond et murs
                contact_4_roues_balle = sum(car.wheels_with_contact) >= 4 and dist_balle < 265.0  # 4 roues posées sur la balle
                regain_flip = (not prev_flip and cur_flip) or (prev_jumped and not cur_jumped and contact_4_roues_balle)

                # Si on est en plein air, qu'on regagne son flip contre la balle et hors cooldown -> vrai flip reset !
                if en_air_libre and regain_flip and dist_balle < 265.0 and tracker.cooldown_reset <= 0.0:
                    tracker.flip_resets = min(4, tracker.flip_resets + 1)  # Compte jusqu'à 4 resets par action
                    tracker.a_flip_reset_en_attente = True                 # Arme le bonus d'utilisation du reset
                    tracker.cooldown_reset = config.COOLDOWN_FLIP_RESET_SEC
                    tracker.temps_depuis_touche = 0.0
                    r += f4 * shaping["flip_reset_obtenu"]

                # Si le joueur utilise ensuite son flip obtenu en frappant la balle -> gros bonus !
                if tracker.a_flip_reset_en_attente and car.is_flipping and a_touche:
                    tracker.a_flip_reset_en_attente = False
                    r += f4 * shaping["flip_reset_utilise"]

            self._prev_has_flip[ag] = cur_flip      # Met à jour la mémoire flip pour le step suivant
            self._prev_has_jumped[ag] = cur_jumped  # Met à jour la mémoire saut pour le step suivant

            # =================================================================
            # PHASE 5 (80-100 %) : + AXES DE ROTATION DISTINCTS EN AÉRIENNE
            # =================================================================
            if f5 > 0.0 and en_attaque and voiture_en_air and dist_balle <= config.DIST_ACTION_AERIENNE_UU:
                w = phys.angular_velocity           # Vitesse angulaire dans le repère du terrain (rad/s)
                # Projette `w` sur les 3 axes locaux de la voiture pour isoler Pitch, Yaw et Roll séparément
                tracker.cumul_axes_rad[0] += abs(float(np.dot(w, phys.right))) * dt    # Axe 0 : Pitch (tangage avant/arrière)
                tracker.cumul_axes_rad[1] += abs(float(np.dot(w, phys.up))) * dt       # Axe 1 : Yaw (lacet gauche/droite)
                tracker.cumul_axes_rad[2] += abs(float(np.dot(w, phys.forward))) * dt  # Axe 2 : Roll (tonneau)

                axes_actifs = tracker.nb_axes_distincts()  # Nombre d'axes ayant franchi 90° (0, 1, 2 ou 3)
                if axes_actifs > tracker.nb_axes_debloques:
                    nouveaux = axes_actifs - tracker.nb_axes_debloques     # Combien de nouveaux axes débloqués sur ce step
                    tracker.nb_axes_debloques = axes_actifs
                    if axes_actifs >= 2:            # Récompense le fait de combiner 2 puis 3 axes en l'air
                        r += f5 * shaping["axe_supplementaire_debloque"] * float(nouveaux)

            # =================================================================
            # CONCLUSION DE BUT : MULTIPLICATION MASSIVE DE TOUTES LES MÉCANIQUES
            # =================================================================
            if state.goal_scored:                   # Un but vient d'être marqué sur ce step
                if state.scoring_team == car.team_num:  # C'est NOTRE équipe qui a marqué !
                    r += shaping["but_marque"]      # Base +30.0
                    if f2 > 0.0:                    # Phase 2+ : bonus vitesse du but + air time converti en but
                        vit_entree_norm = min(1.0, float(np.linalg.norm(bv)) / float(common_values.BALL_MAX_SPEED))
                        r += f2 * bonus_but["vitesse_balle_but"] * vit_entree_norm
                        r += f2 * bonus_but["air_time_offensif"] * tracker.temps_air_commun
                    if f3 > 0.0:                    # Phase 3+ : bonus touches aériennes + rotations 360° converties en but
                        r += f3 * bonus_but["touche_aerienne"] * float(tracker.touches_air)
                        r += f3 * bonus_but["rotation_aerienne"] * tracker.rotations_air_tours
                    if f4 > 0.0:                    # Phase 4+ : gros bonus flip resets convertis en but
                        r += f4 * bonus_but["flip_reset"] * float(tracker.flip_resets)
                    if f5 > 0.0:                    # Phase 5 : bonus multi-axes (1, 2 ou 3 axes) convertis en but
                        r += f5 * bonus_but["axe_distinct"] * float(tracker.nb_axes_distincts())
                else:                               # C'est l'ADVERSAIRE qui a marqué -> pénalité symétrique -30.0
                    r += shaping["but_encaisse"]

            self._prev_demoed[ag] = bool(car.is_demoed)  # Mémorise l'état de démolition pour le step suivant
            rewards[ag] = float(r)                  # Enregistre la récompense finale scalaire pour cet agent

        return rewards                              # Retourne `{blue_id: float, orange_id: float}` à RLGym
