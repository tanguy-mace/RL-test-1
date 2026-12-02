# RL-test-1 — 1v1 Self-Play avec Curriculum Progressif (5 × 20 %)

Basé sur `RL-template` et 100 % compatible avec **RL Forge** (suivi live, gestion CPU/VRAM et rendu **3D WebGL 1v1** dans le navigateur).

## Mode de jeu
- **1v1 contre lui-même (Self-Play)** : les deux voitures (Bleue et Orange) partagent la même politique PPO (`94 -> 512 -> 512 -> 256 -> 90`) avec des observations strictement symétrisées.

## Système de récompense progressif (5 h totales = 1 h par tranche de 20 %)

| Tranche & Horaire | Phase | Objectifs actifs | Bonus majeur sur **BUT** |
| --- | --- | --- | --- |
| **0 % → 20 % (`0h → 1h`)** | Phase 1 | Marquer (`+30`) et éviter d'encaisser (`-30`) | Base `+30` / `-30` |
| **20 % → 40 % (`1h → 2h`)** | Phase 2 | + Vitesse d'entrée dans les cages + air time commun (voiture + balle en l'air sur action offensive) | `+25 × vitesse_norm` + `+12 × temps_air` |
| **40 % → 60 % (`2h → 3h`)** | Phase 3 | + Rotations 360° en l'air & nombre de touches aériennes offensives | `+10 × touches_air` + `+8 × tours_360` |
| **60 % → 80 % (`3h → 4h`)** | Phase 4 | + Nombre de **flip resets** (4 roues sur la balle en plein air) | `+22 × flip_resets` |
| **80 % → 100 % (`4h → 5h`)** | Phase 5 | + Nombre d'**axes de rotation distincts** en aérienne (`Pitch`, `Yaw`, `Roll` ≥ 90°) | `+10 × nb_axes_actifs` (jusqu'à `+30`) |

Dans toutes les phases, le shaping pendant l'action reste modéré pour éviter le *reward hacking*, tandis que la **conversion en but** multiplie massivement toutes les mécaniques réalisées sur l'action offensive. Un snapshot `exports/model_phase_<1..4>.pt` est archivé automatiquement à la fin de chaque heure, et `exports/model.pt` est mis à jour toutes les 5 min pour la Vue 3D Live.

## Lancer & Tester

- **Depuis RL Forge** : onglet *Entraînements* → choisir `RL-test-1` (durée pré-remplie à **300 min = 5 h**), régler les cœurs CPU et la VRAM → cliquer sur **Démarrer** puis **Voir en 3D**.
- **En ligne de commande** : `python entrainer.py` (défaut 5 h = 300 min, ou `--heures 5` / `--minutes 300`).
- **Tests unitaires** : `pytest tests_unitaires.py`
