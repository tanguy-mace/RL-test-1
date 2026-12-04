"""Configuration complète de RL-test-1 v2 — 1v1 Self-Play PFSP + ResNet-MLP + Drills + Curriculum 5 × 1 h.

Ce fichier centralise TOUS les chemins, hyperparamètres du réseau, réglages PPO,
paramètres du curriculum et poids des récompenses afin que toute l'équipe puisse
lire ou ajuster un réglage sans fouiller dans plusieurs scripts.
"""

from pathlib import Path  # Manipulation propre et portable des chemins de fichiers/dossiers

# =============================================================================
# 1. CHEMINS STANDARDS ATTENDUS PAR RL FORGE
# =============================================================================
DOSSIER_PROJET = Path(__file__).resolve().parent        # Dossier racine du dépôt (là où se trouve ce config.py)
DOSSIER_EXPORTS = DOSSIER_PROJET / "exports"            # Dossier surveillé par la Vue 3D et le mode Jouer 1v1
CHEMIN_MODELE = DOSSIER_EXPORTS / "model.pt"            # Fichier principal du modèle rechargé à chaud par RL Forge
CHEMIN_CURRICULUM = DOSSIER_EXPORTS / "curriculum_state.json"  # Fichier JSON décrivant la phase active (1..5)
CHEMIN_HISTORIQUE = DOSSIER_EXPORTS / "historique_entrainement.json"  # Historique des évaluations périodiques
DOSSIER_CHECKPOINTS = DOSSIER_PROJET / "checkpoints"    # Checkpoints complets PPO (poids + optimiseurs + buffer)
DOSSIER_LOGS = DOSSIER_PROJET / "runs"                  # Logs TensorBoard générés pendant l'entraînement

# =============================================================================
# 2. PARAMÈTRES 1v1 & SIMULATION ROCKETSIM
# =============================================================================
NB_PHASES = 5                                           # Nombre total de phases progressives du curriculum
DUREE_PAR_PHASE_MINUTES = 60.0                          # Durée par phase par défaut (1 h)
DUREE_MINUTES_DEFAUT = NB_PHASES * DUREE_PAR_PHASE_MINUTES  # Durée totale par défaut : 5 × 60 = 300 min (5 h)
NB_ARENES_DEFAUT = 12                                   # Nombre d'arènes 1v1 simulées en parallèle par défaut
TICK_SKIP = 8                                           # Nombre de ticks RocketSim (120 Hz) par décision -> 120/8 = 15 Hz (66.7 ms/step)
TIMEOUT_SANS_TOUCHE_SEC = 10.0                          # Coupe l'épisode si aucune voiture ne touche la balle pendant 10 s
TIMEOUT_MATCH_SEC = 75.0                                # Durée maximale d'un épisode avant reset (évite les blocages infinis)
EXPORT_TOUTES_LES_MINUTES = 5.0                         # Fréquence d'export dans exports/model.pt + évaluation CPU (en minutes)
SAVE_CHECKPOINT_EVERY_TS = 15_000_000                   # Sauvegarde un checkpoint PPO complet tous les 15 millions de steps

# =============================================================================
# 3. ARCHITECTURE DU RÉSEAU DE NEURONES (ResNet-MLP)
# =============================================================================
RESNET_DIM = 512                                        # Largeur (nombre de neurones) des couches cachées du ResNet
RESNET_BLOCS = 3                                        # Nombre de blocs résiduels empilés (2 couches linéaires par bloc)

# =============================================================================
# 4. HYPERPARAMÈTRES PPO (Algorithme d'apprentissage par renforcement)
# =============================================================================
GAE_GAMMA = 0.995                                       # Facteur d'actualisation : à 15 Hz, 0.995 donne un horizon ~13 s (relie décollage et but)
GAE_LAMBDA = 0.95                                       # Lissage GAE (compromis biais/variance pour l'estimation des avantages)
REWARD_CLIP = 15.0                                      # Borne les récompenses dans [-15, +15] pour éviter les gradients explosifs
LR_DEBUT = 3e-4                                         # Learning rate initial d'Adam (décroissance cosinus sur toute la durée)
LR_FIN = 6e-5                                           # Learning rate final (plus fin en fin d'entraînement pour stabiliser les mécaniques)
ENTROPY_DEBUT = 0.010                                   # Coefficient d'entropie initial (favorise l'exploration au début)
ENTROPY_FIN = 0.003                                     # Coefficient d'entropie final (favorise la précision aérienne en fin de run)
TIMESTEPS_PAR_ITERATION = 100_000                       # Nombre de steps collectés avant chaque mise à jour PPO
BATCH_SIZE = 100_000                                    # Taille totale du batch consommé par une itération PPO
NB_MINIBATCHES = 5                                      # Découpe le batch en 5 minibatches de 20 000 transitions sur GPU
EPOCHS_PPO = 3                                          # Nombre de passes complètes sur le batch à chaque itération PPO
TAILLE_BUFFER = 250_000                                 # Capacité maximale du tampon d'expérience en RAM CPU

# =============================================================================
# 5. HISTORICAL OPPONENT POOL (PFSP — Prioritized Fictitious Self-Play)
# =============================================================================
PFSP_TAILLE_POOL = 12                                   # Nombre maximal d'anciens modèles adverses gardés en mémoire GPU (~35 Mo)
PFSP_PROBA_HISTORIQUE = 0.25                            # 25 % des matchs 1v1 opposent l'IA à un ancien checkpoint du pool
PFSP_PROBA_BOT_SCRIPTE = 0.06                           # 6 % des matchs opposent l'IA à un bot chaser scripté (anti-oubli défensif)
PFSP_SNAPSHOT_TOUTES_LES_MIN = 15.0                     # Intervalle minimal (en minutes) entre deux ajouts de snapshots au pool

# =============================================================================
# 6. CURRICULUM PROGRESSIF (5 PHASES × 20 %, TRANSITION DOUCE)
# =============================================================================
RAMPE_TRANSITION = 0.05                                 # Transition progressive de 0 à 1 sur 5 % de la durée (évite les chocs du Critic)
PHASES_CURRICULUM = (
    # Format de chaque tuple : (début_pct, fin_pct, numéro_phase, libellé_affiché_dans_les_logs)
    (0.00, 0.20, 1, "Phase 1/5 (0-20%) : Fondamentaux 1v1 (Buts, Défense, Boost, Rythme)"),
    (0.20, 0.40, 2, "Phase 2/5 (20-40%) : + Vitesse du but & Air time offensif + Drills"),
    (0.40, 0.60, 3, "Phase 3/5 (40-60%) : + Rotations 360° & Touches aériennes"),
    (0.60, 0.80, 4, "Phase 4/5 (60-80%) : + Flip Resets (4 roues en plein air + stalls)"),
    (0.80, 1.01, 5, "Phase 5/5 (80-100%) : + Multi-axes aériens (Pitch/Yaw/Roll)"),
)

# =============================================================================
# 7. SEUILS PHYSIQUES UTILISÉS POUR DÉTECTER LES MÉCANIQUES (en Unreal Units)
# =============================================================================
FENETRE_ACTION_OFFENSIVE_SEC = 5.5                      # Durée max (s) après une touche où l'action reste considérée offensive
HAUTEUR_AIR_VOITURE_UU = 190.0                          # Altitude minimale Z de la voiture pour être considérée « en l'air »
HAUTEUR_AIR_BALLE_UU = 230.0                            # Altitude minimale Z de la balle pour être considérée « en l'air »
DIST_ACTION_AERIENNE_UU = 1750.0                        # Distance maximale voiture <-> balle pour compter l'air-time/rotations offensifs
COOLDOWN_FLIP_RESET_SEC = 0.45                          # Temps mort (s) entre deux détections de flip reset (évite le double-comptage)
SEUIL_AXE_ROTATION_RAD = 1.5708                         # Angle cumulé requis (pi/2 rad = 90°) pour valider la mobilisation d'un axe local

# =============================================================================
# 8. POIDS DES RÉCOMPENSES PENDANT LE JEU (SHAPING STEP PAR STEP)
# =============================================================================
POIDS_SHAPING = {
    # --- Phase 1+ (actifs de 0 % à 100 % de l'entraînement) ---
    "but_marque": 30.0,                                 # Récompense principale lorsqu'on marque un but
    "but_encaisse": -30.0,                              # Pénalité symétrique lorsqu'on encaisse un but (force la défense)
    "approcher_balle": 0.03,                            # Récompense signée (+ vers la balle, - en s'en éloignant)
    "touche_base": 0.35,                                # Petite prime à chaque contact voiture <-> balle
    "vitesse_balle_vers_cage": 0.45,                    # Récompense signée (+ si la balle va vers la cage adverse, - vers la nôtre)
    "boost_ramasse": 1.00,                              # Proportionnel au boost obtenu (+0.12 petit pad / +1.00 gros pad), toutes phases
    "rythme_supersonic": 0.025,                         # Légère prime lorsqu'on est supersonique en allant vers la balle
    "arret_save": 4.0,                                  # Bonus défensif lorsqu'on repousse une balle dangereuse devant notre cage
    "demo_adverse": 2.5,                                # Bonus tactique en cas de démolition de l'adversaire

    # --- Phase 2+ (activés doucement entre 20 % et 25 %) ---
    "impulsion_tir_vers_cage": 0.70,                    # Bonus sur touche proportionnel au gain de vitesse de balle vers la cage
    "hauteur_touche_offensive": 1.40,                   # Pont continu : plus la balle est touchée haut en attaque, plus c'est récompensé
    "air_time_offensif_par_sec": 0.25,                  # Petit shaping par seconde passée en l'air avec la balle en attaque

    # --- Phase 3+ (activés doucement entre 40 % et 45 %) ---
    "touche_aerienne": 2.00,                            # Bonus pour chaque contact voiture + balle tous deux en l'air
    "rotation_aerienne_par_tour": 0.40,                 # Petit bonus par tour complet (360°) effectué en l'air vers la balle

    # --- Phase 4+ (activés doucement entre 60 % et 65 %) ---
    "flip_reset_obtenu": 5.50,                          # Bonus lorsqu'on obtient physiquement un flip reset (4 roues sur balle en plein air)
    "flip_reset_utilise": 4.00,                         # Bonus supplémentaire lorsqu'on utilise ce flip en touchant la balle

    # --- Phase 5 (activé doucement entre 80 % et 85 %) ---
    "axe_supplementaire_debloque": 1.00,                # Bonus dès qu'un 2e puis un 3e axe local (Pitch/Yaw/Roll) dépasse 90° en l'air
}

# =============================================================================
# 9. GROS BONUS DE CONVERSION SUR BUT (payés UNIQUEMENT si l'action aboutit à un BUT)
# =============================================================================
BONUS_CONVERSION_BUT = {
    # --- Phase 2+ ---
    "vitesse_balle_but": 28.0,                          # Multiplié par (vitesse_balle / BALL_MAX_SPEED) au franchissement de la ligne
    "air_time_offensif": 14.0,                          # Multiplié par min(temps_air_commun_sec, 4.0) accumulé avant le but

    # --- Phase 3+ ---
    "touche_aerienne": 12.0,                            # Multiplié par min(nb_touches_air, 6) réalisées durant l'action
    "rotation_aerienne": 9.0,                           # Multiplié par min(nb_tours_360, 5.0) réalisés durant l'action

    # --- Phase 4+ ---
    "flip_reset": 26.0,                                 # Multiplié par min(nb_flip_resets, 4) obtenus avant le but

    # --- Phase 5 ---
    "axe_distinct": 12.0,                               # Multiplié par le nombre d'axes distincts mobilisés (1, 2 ou 3 -> jusqu'à +36)
}
