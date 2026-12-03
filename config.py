"""Configuration complète de RL-test-1 v2 — 1v1 Self-Play PFSP + ResNet-MLP + Drills + Curriculum 5 × 1 h.

Améliorations v2 intégrées :
  - ResNet-MLP avec LayerNorm + SiLU (garde la plasticité sur plusieurs centaines de millions de steps)
  - Horizon GAE long (gamma=0.995, reward_clip=15) pour relier le décollage mur/aérien au but 6 s plus tard
  - Schedule LR & entropie décroissant (3e-4 -> 6e-5 ; 0.010 -> 0.003)
  - Historical Opponent Pool (PFSP) + bot scripté agressif (zéro oubli catastrophique)
  - Drills mécaniques ciblés (wall-to-air, mid-air flip reset, backboard double-tap) + matchs 1v1 complets
  - Transitions douces entre phases (rampe sur 5 %) + boost / saves / supersonic / démos
"""

from pathlib import Path

# --- Chemins standards RL Forge ---
DOSSIER_PROJET = Path(__file__).resolve().parent
DOSSIER_EXPORTS = DOSSIER_PROJET / "exports"
CHEMIN_MODELE = DOSSIER_EXPORTS / "model.pt"
CHEMIN_CURRICULUM = DOSSIER_EXPORTS / "curriculum_state.json"
CHEMIN_HISTORIQUE = DOSSIER_EXPORTS / "historique_entrainement.json"
DOSSIER_CHECKPOINTS = DOSSIER_PROJET / "checkpoints"
DOSSIER_LOGS = DOSSIER_PROJET / "runs"

# --- Paramètres 1v1 & Simulation (5 h totales = 1 h par phase de 20 %) ---
NB_PHASES = 5
DUREE_PAR_PHASE_MINUTES = 60.0
DUREE_MINUTES_DEFAUT = NB_PHASES * DUREE_PAR_PHASE_MINUTES  # 300.0 min = 5 h 00
NB_ARENES_DEFAUT = 12
TICK_SKIP = 8                         # 120 Hz / 8 = 15 Hz (stable & rapide)
TIMEOUT_SANS_TOUCHE_SEC = 10.0        # Reset dynamique si aucun contact pendant 10 s
TIMEOUT_MATCH_SEC = 75.0              # Durée max d'une séquence 1v1 avant reset
EXPORT_TOUTES_LES_MINUTES = 5.0       # Export modèle + éval mécanique toutes les 5 min
SAVE_CHECKPOINT_EVERY_TS = 15_000_000 # Checkpoint PPO complet toutes les 15 M steps

# --- Architecture ResNet-MLP (LayerNorm + SiLU + Skip connections) ---
RESNET_DIM = 512
RESNET_BLOCS = 3

# --- Hyperparamètres PPO (calibrés pour actions longues aériennes + 1v1 SSL) ---
GAE_GAMMA = 0.995                     # Horizon ~13 s (indispensable pour wall -> air -> reset -> but)
GAE_LAMBDA = 0.95
REWARD_CLIP = 15.0                    # Laisse passer les gros bonus de conversion sur but
LR_DEBUT = 3e-4                       # Décroissance cosinus vers LR_FIN
LR_FIN = 6e-5
ENTROPY_DEBUT = 0.010                 # Décroissance douce vers ENTROPY_FIN (précision aérienne)
ENTROPY_FIN = 0.003
TIMESTEPS_PAR_ITERATION = 100_000
BATCH_SIZE = 100_000
NB_MINIBATCHES = 5                    # Minibatches de 20 000 transitions
EPOCHS_PPO = 3
TAILLE_BUFFER = 250_000

# --- Historical Opponent Pool (PFSP — Prioritized Fictitious Self-Play) ---
PFSP_TAILLE_POOL = 12                 # Jusqu'à 12 anciens checkpoints gelés en VRAM (~35 Mo total)
PFSP_PROBA_HISTORIQUE = 0.25          # 25 % des arènes affrontent un ancien checkpoint priorisé
PFSP_PROBA_BOT_SCRIPTE = 0.06         # 6 % affrontent un bot chaser agressif (anti-oubli défensif)
PFSP_SNAPSHOT_TOUTES_LES_MIN = 15.0   # Ajoute un snapshot au pool toutes les 15 min

# --- Curriculum Progressif (5 phases × 20 % = 1 h chacune sur 5 h, rampe douce) ---
RAMPE_TRANSITION = 0.05               # Rampe douce 0 -> 1 sur 5 % de la durée (évite les chocs critic)
PHASES_CURRICULUM = (
    (0.00, 0.20, 1, "Phase 1/5 (0-20% | 0h-1h) : Fondamentaux 1v1 (Buts, Défense, Boost, Rythme)"),
    (0.20, 0.40, 2, "Phase 2/5 (20-40% | 1h-2h) : + Vitesse du but & Air time offensif + Drills"),
    (0.40, 0.60, 3, "Phase 3/5 (40-60% | 2h-3h) : + Rotations 360° & Touches aériennes"),
    (0.60, 0.80, 4, "Phase 4/5 (60-80% | 3h-4h) : + Flip Resets (4 roues en plein air + stalls)"),
    (0.80, 1.01, 5, "Phase 5/5 (80-100% | 4h-5h) : + Multi-axes aériens (Pitch/Yaw/Roll)"),
)

# --- Paramètres physiques de détection mécanique ---
FENETRE_ACTION_OFFENSIVE_SEC = 5.5
HAUTEUR_AIR_VOITURE_UU = 190.0
HAUTEUR_AIR_BALLE_UU = 230.0
DIST_ACTION_AERIENNE_UU = 1750.0
COOLDOWN_FLIP_RESET_SEC = 0.45
SEUIL_AXE_ROTATION_RAD = 1.5708       # pi/2 rad (90°) cumulés sur un axe local

# --- Récompenses pendant le jeu (shaping équilibré, sans reward-hacking) ---
POIDS_SHAPING = {
    # Phase 1+ : fondamentaux 1v1 niveau compétitif
    "but_marque": 30.0,               # But marqué (base)
    "but_encaisse": -30.0,            # But encaissé (défense stricte)
    "approcher_balle": 0.03,          # Signé (+ vers la balle, - en s'éloignant)
    "touche_base": 0.35,              # Contact balle
    "vitesse_balle_vers_cage": 0.45,  # Signé (+ vers cage adverse, - vers sa propre cage)
    "boost_ramasse": 1.00,            # Toutes phases : proportionnel au boost obtenu (+0.12 petit pad / +1.00 gros pad)
    "rythme_supersonic": 0.025,       # Légère prime de rythme quand la voiture est rapide / supersonic
    "arret_save": 4.0,                # Bonus défensif lorsqu'on dégage une balle dangereuse devant sa cage
    "demo_adverse": 2.5,              # Démolition tactique (ex. air-dribble bump)

    # Phase 2+ : puissance tir + pont continu vers le jeu aérien + air time offensif
    "impulsion_tir_vers_cage": 0.70,
    "hauteur_touche_offensive": 1.40, # * (ball_z / CEILING_Z) -> pont de gradient pour oser décoller !
    "air_time_offensif_par_sec": 0.25,

    # Phase 3+ : touches aériennes multiples + rotations aériennes 360°
    "touche_aerienne": 2.00,
    "rotation_aerienne_par_tour": 0.40,

    # Phase 4+ : flip resets (détection physique 4 roues sur balle en plein air)
    "flip_reset_obtenu": 5.50,
    "flip_reset_utilise": 4.00,

    # Phase 5 : déblocage d'axes de rotation distincts en aérienne (2e / 3e axe)
    "axe_supplementaire_debloque": 1.00,
}

# --- GROS BONUS DE CONVERSION SUR BUT (toutes phases : mécaniques massivement payées SI BUT !) ---
BONUS_CONVERSION_BUT = {
    # Phase 2+ : vitesse d'entrée dans les cages + air time offensif converti en but
    "vitesse_balle_but": 28.0,        # * (||ball_vel|| / BALL_MAX_SPEED) au passage de la ligne
    "air_time_offensif": 14.0,        # * min(temps_air_commun_sec, 4.0)

    # Phase 3+ : touches aériennes + tours 360° convertis en but
    "touche_aerienne": 12.0,          # * min(nb_touches_air, 6)
    "rotation_aerienne": 9.0,         # * min(nb_tours_360, 5.0)

    # Phase 4+ : flip resets convertis en but
    "flip_reset": 26.0,               # * min(nb_flip_resets, 4)

    # Phase 5 : nombre d'axes distincts mobilisés en aérienne (1, 2 ou 3) converti en but
    "axe_distinct": 12.0,             # * nb_axes_distincts (jusqu'à +36 pour un but 3-axes !)
}
