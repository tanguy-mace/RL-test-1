"""Configuration complète de RL-test-1 — 1v1 Self-Play avec curriculum progressif en 5 phases (5 × 20 %).

Modifie librement ces paramètres : chaque poids de phase et multiplicateur de but est isolé ici.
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
DUREE_PAR_PHASE_MINUTES = 60.0   # 1 h d'entraînement par tranche de 20 %
DUREE_MINUTES_DEFAUT = NB_PHASES * DUREE_PAR_PHASE_MINUTES  # 300.0 min = 5 h 00
NB_ARENES_DEFAUT = 12
TICK_SKIP = 8                    # 120 Hz / 8 = 15 décisions/sec
TIMEOUT_SANS_TOUCHE_SEC = 12.0   # Reset si aucun contact balle pendant 12 s
TIMEOUT_MATCH_SEC = 90.0         # Durée max d'une séquence 1v1 avant reset
EXPORT_TOUTES_LES_MINUTES = 5.0  # Sauvegarde modèle + éval 1v1 toutes les 5 min (12 pts/heure)
SAVE_CHECKPOINT_EVERY_TS = 10_000_000  # Checkpoint PPO complet toutes les 10 M steps

# --- Réseau PyTorch & Hyperparamètres PPO ---
COUCHES_CACHEES = (512, 512, 256)  # Capacité adaptée au 1v1 + mécanique aérienne/freestyle
LEARNING_RATE = 2e-4
ENTROPY_COEF = 0.008
TIMESTEPS_PAR_ITERATION = 60_000
BATCH_SIZE = 60_000
NB_MINIBATCHES = 6
EPOCHS_PPO = 3
TAILLE_BUFFER = 180_000

# --- Seuils du Curriculum Progressif (5 phases exactes de 20 % = 1 h chacune sur 5 h) ---
# Progression p = temps_ecoule / duree_totale in [0.0, 1.0]
PHASES_CURRICULUM = (
    (0.00, 0.20, 1, "Phase 1/5 (0-20% | 0h-1h) : Marquer & défendre"),
    (0.20, 0.40, 2, "Phase 2/5 (20-40% | 1h-2h) : + Vitesse du but & Air time offensif"),
    (0.40, 0.60, 3, "Phase 3/5 (40-60% | 2h-3h) : + Rotations & Touches aériennes"),
    (0.60, 0.80, 4, "Phase 4/5 (60-80% | 3h-4h) : + Flip Resets"),
    (0.80, 1.01, 5, "Phase 5/5 (80-100% | 4h-5h) : + Multi-axes aériens (Pitch/Yaw/Roll)"),
)

# --- Paramètres physiques de détection d'action offensive & mécanique ---
FENETRE_ACTION_OFFENSIVE_SEC = 5.0  # Durée de mémoire d'une action offensive avant reset du compteur
HAUTEUR_AIR_VOITURE_UU = 200.0      # Altitude min voiture pour compter comme en l'air
HAUTEUR_AIR_BALLE_UU = 240.0        # Altitude min balle pour compter comme en l'air
DIST_ACTION_AERIENNE_UU = 1650.0    # Distance max voiture-balle pour une action aérienne offensive
COOLDOWN_FLIP_RESET_SEC = 0.50      # Anti double-comptage sur un même contact 4 roues
SEUIL_AXE_ROTATION_RAD = 1.5708     # pi/2 rad (90°) cumulés sur un axe pour le compter comme mobilisé

# --- Poids des récompenses pendant le jeu (shaping modéré pour guider sans reward-hacking) ---
POIDS_SHAPING = {
    # Phase 1+ : fondamentaux 1v1
    "but_marque": 30.0,              # But marqué (base)
    "but_encaisse": -30.0,           # But encaissé (zéro-somme stricte)
    "approcher_balle": 0.03,         # Signé (+ vers balle, - loin de la balle)
    "touche_base": 0.35,             # Contact balle au sol ou en l'air
    "vitesse_balle_vers_cage": 0.40, # Signé (+ vers cage adverse, - vers sa propre cage)

    # Phase 2+ : puissance tir + air time offensif (shaping doux pendant l'action)
    "impulsion_tir_vers_cage": 0.60,
    "air_time_offensif_par_sec": 0.12,

    # Phase 3+ : touches aériennes + rotations aériennes (shaping doux pendant l'action)
    "touche_aerienne": 1.40,
    "rotation_aerienne_par_tour": 0.30,

    # Phase 4+ : flip reset (shaping doux pendant l'action)
    "flip_reset_obtenu": 3.50,
    "flip_reset_utilise": 2.50,

    # Phase 5 : nouveaux axes distincts débloqués en aérienne (shaping doux)
    "axe_supplementaire_debloque": 0.80,
}

# --- GROS BONUS DE CONVERSION SUR BUT (toutes phases : mécaniques massivement récompensées SI BUT !) ---
# Plafonds par action offensive pour garder un signal PPO stable (sans explosion de variance)
BONUS_CONVERSION_BUT = {
    # Phase 2+ : vitesse d'entrée dans les cages + air time offensif converti en but
    "vitesse_balle_but": 25.0,       # * (||ball_vel|| / BALL_MAX_SPEED) au passage de la ligne
    "air_time_offensif": 12.0,       # * min(temps_air_commun_sec, 4.0)

    # Phase 3+ : touches aériennes + tours 360° convertis en but
    "touche_aerienne": 10.0,         # * min(nb_touches_air, 6)
    "rotation_aerienne": 8.0,        # * min(nb_tours_360, 5.0)

    # Phase 4+ : flip resets convertis en but
    "flip_reset": 22.0,              # * min(nb_flip_resets, 4)

    # Phase 5 : nombre d'axes distincts mobilisés en aérienne (1, 2 ou 3) converti en but
    "axe_distinct": 10.0,            # * nb_axes_distincts (jusqu'à +30 si Pitch + Yaw + Roll !)
}
