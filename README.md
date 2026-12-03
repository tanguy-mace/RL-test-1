# RL-test-1 v2 — 1v1 Self-Play Pro & Freestyle (5 h = 5 × 1 h)

Architecture repensée à partir de l'autopsie réelle de la première session de 5 h pour briser le plafond aérien et éliminer l'oubli défensif :

## Améliorations clés intégrées (v2)
1. **Drills mécaniques 1v1 intégrés (`MonSpawn`)** : 60 % matchs 1v1 réels + 40 % setups ciblés (*Wall-to-Air-Dribble*, *Mid-Air Flip Reset*, *Backboard Double-Tap*), en alternant attaquant Bleu/Orange à 50/50 pour apprendre à la fois l'attaque freestyle et la défense SSL.
2. **Historical Opponent Pool (PFSP) + Bot Chaser** (`PFSPPoolPPOController`) : 69 % self-play courant, 25 % contre des checkpoints historiques priorisés par taux de défaite (PFSP), 6 % contre un chaser agressif — zéro oubli catastrophique.
3. **ResNet-MLP `LayerNorm + SiLU`** (`115D → 3×BlocResNet(512) → 92 actions avec Stalls`) : conserve sa plasticité sur des centaines de millions de steps et supporte les **stalls** freestyle pour les flip resets en chaîne.
4. **Observations enrichies (115D strictement symétriques)** : ajoute les 4 roues individuelles (`wheels_with_contact`), `jump_time`, `flip_time`, `flip_torque`, `previous_action` (8 inputs), distances murs/plafond et `delta_hauteur` voiture ↔ balle.
5. **GAE long horizon & Schedule cosinus** : `gamma = 0.995` (~13 s d'horizon), `reward_clip = 15`, `batch = 100 000`, `LR 3e-4 → 6e-5`, `ent_coef 0.010 → 0.003`.
6. **Récompenses pro + transitions douces (5 × 1 h)** : rampe 0→1 sur 5 % à chaque phase, économie de boost, rythme supersonic, arrêts (saves), démos, pont de hauteur offensive, et **gros multiplicateurs de conversion sur BUT**.

## Calendrier des 5 phases (300 min = 5 h)

| Tranche & Horaire | Phase | Objectifs actifs | Conversion sur **BUT** |
| --- | --- | --- | --- |
| **0 % → 20 % (`0h → 1h`)** | Phase 1 | Buts (`+30`), Défense (`-30`), Boost, Supersonic, Saves, Démos | Base `+30` / `-30` |
| **20 % → 40 % (`1h → 2h`)** | Phase 2 | + Vitesse du but, hauteur de touche offensive & air time commun + Drills | `+28 × v_norm` + `+14/s air` |
| **40 % → 60 % (`2h → 3h`)** | Phase 3 | + Rotations 360° & touches aériennes offensives | `+12/touche` + `+9/tour` |
| **60 % → 80 % (`3h → 4h`)** | Phase 4 | + Flip Resets physiques (4 roues plein air + stalls) | `+26/reset` |
| **80 % → 100 % (`4h → 5h`)** | Phase 5 | + Axes de rotation distincts (`Pitch`, `Yaw`, `Roll` ≥ 90°) | `+12/axe` (jusqu'à `+36`) |
