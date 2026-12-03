"""Tests unitaires v2 pour RL-test-1 : 115D symétrique, 92 actions (+stalls), drills, ResNet, PFSP & 5 phases."""

from __future__ import annotations

import math

import numpy as np
import torch
from rlgym.rocket_league import common_values

import config
from entrainer import action_bot_chaser
from env_jeu import NB_ACTIONS, TAILLE_OBSERVATION, MonSpawn, creer_environnement
from modele import MonModele, charger_modele, choisir_action, creer_resnet_actor_critic, sauvegarder_modele
from recompenses import MaRecompense, calculer_phase_curriculum, facteur_activation_phase


def _invalider_caches(st) -> None:
    st._inverted_ball = None
    st._inverted_boost_pad_timers = None
    for c in st.cars.values():
        c._inverted_physics = None


def _reset_etat_base(env):
    env.reset()
    st = env.state
    agents = sorted(st.cars.keys())
    return st, agents


def _marquer_but_bleu(st, vy: float = 1000.0) -> None:
    st.ball.position = np.array([0.0, 5350.0, 300.0], dtype=np.float32)
    st.ball.linear_velocity = np.array([0.0, vy, 0.0], dtype=np.float32)
    st.goal_scored = True
    _invalider_caches(st)


def test_curriculum_5_heures_et_rampe_douce():
    assert config.NB_PHASES == 5
    assert config.DUREE_PAR_PHASE_MINUTES == 60.0
    assert config.DUREE_MINUTES_DEFAUT == 300.0
    assert calculer_phase_curriculum(0.00)[0] == 1
    assert calculer_phase_curriculum(0.199)[0] == 1
    assert calculer_phase_curriculum(0.20)[0] == 2
    assert calculer_phase_curriculum(0.40)[0] == 3
    assert calculer_phase_curriculum(0.60)[0] == 4
    assert calculer_phase_curriculum(0.80)[0] == 5
    # Vérifie la rampe douce (0 -> 1 sur 5 % de progression)
    assert facteur_activation_phase(0.19, 2) == 0.0
    assert abs(facteur_activation_phase(0.225, 2) - 0.5) < 1e-6
    assert abs(facteur_activation_phase(0.25, 2) - 1.0) < 1e-6


def test_symetrie_observation_115d_et_92_actions_stalls():
    assert TAILLE_OBSERVATION == 115
    assert NB_ACTIONS == 92

    env = creer_environnement(render=False, phase_forcee=1)
    try:
        st, agents = _reset_etat_base(env)
        assert len(agents) == 2
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        orange_id = [a for a in agents if st.cars[a].team_num == common_values.ORANGE_TEAM][0]

        st.ball.position = np.array([0.0, 0.0, 93.15], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        st.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        st.boost_pad_timers = np.zeros(34, dtype=np.float32)

        cb, co = st.cars[blue_id], st.cars[orange_id]
        cb.physics.position = np.array([500.0, -2000.0, 17.0], dtype=np.float32)
        cb.physics.euler_angles = np.array([0.0, math.pi / 2, 0.0], dtype=np.float32)
        cb.physics.linear_velocity = np.array([0.0, 500.0, 0.0], dtype=np.float32)
        cb.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        cb.boost_amount = 65.0
        cb.wheels_with_contact = (True, True, True, True)
        cb.flip_torque = np.zeros(3, dtype=np.float32)

        co.physics.position = np.array([-500.0, 2000.0, 17.0], dtype=np.float32)
        co.physics.euler_angles = np.array([0.0, -math.pi / 2, 0.0], dtype=np.float32)
        co.physics.linear_velocity = np.array([0.0, -500.0, 0.0], dtype=np.float32)
        co.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        co.boost_amount = 65.0
        co.wheels_with_contact = (True, True, True, True)
        co.flip_torque = np.zeros(3, dtype=np.float32)
        _invalider_caches(st)

        shared = {"prev_actions": {blue_id: np.array([1, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32), orange_id: np.array([1, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32)}}
        obs = env.obs_builder.build_obs(agents, st, shared)
        assert obs[blue_id].shape == (115,)
        assert obs[blue_id].dtype == np.float32
        assert np.all(np.isfinite(obs[blue_id]))
        assert np.allclose(obs[blue_id], obs[orange_id], atol=1e-4)

        # Vérifie que le bot chaser retourne une action valide
        act_c = action_bot_chaser(obs[blue_id])
        assert act_c.shape == (1,) and 0 <= int(act_c[0]) < NB_ACTIONS
    finally:
        env.close()


def test_drills_mecaniques_wall_reset_backboard():
    env = creer_environnement(render=False, phase_forcee=4)
    try:
        st, _ = _reset_etat_base(env)
        sp = MonSpawn(phase_forcee=4)
        rng = np.random.default_rng(7)
        for kind in ("wall_air", "midair_reset", "backboard"):
            sp._appliquer_drill(st, kind, phase=4, rng=rng)
            assert st.ball.position[2] > 350.0
            cars = list(st.cars.values())
            assert all(abs(c.physics.position[0]) <= common_values.SIDE_WALL_X for c in cars)
            assert all(abs(c.physics.position[1]) <= common_values.BACK_WALL_Y for c in cars)
    finally:
        env.close()


def test_phase1_but_defense_boost_et_save():
    env = creer_environnement(render=False, phase_forcee=1)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        orange_id = [a for a in agents if st.cars[a].team_num == common_values.ORANGE_TEAM][0]
        rf = MaRecompense(phase_forcee=1)
        st.goal_scored = False
        st.ball.position = np.array([0.0, -3500.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, -1200.0, 0.0], dtype=np.float32)
        st.cars[blue_id].boost_amount = 20.0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        # Save défensif + boost ramassé
        st.ball.linear_velocity = np.array([0.0, 600.0, 0.0], dtype=np.float32)
        st.cars[blue_id].ball_touches = 1
        st.cars[blue_id].boost_amount = 100.0
        _invalider_caches(st)
        rew_save = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rew_save[blue_id] > 4.0  # Save (+4.0) + boost (+0.52)

        # But Bleu sans bonus vitesse en Phase 1
        st.cars[blue_id].ball_touches = 0
        _marquer_but_bleu(st, vy=4000.0)
        rew = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})
        assert 28.0 < rew[blue_id] < 32.0
        assert rew[orange_id] < -28.0
    finally:
        env.close()


def test_recompense_boost_proportionnelle_toutes_phases_et_anti_demo():
    env = creer_environnement(render=False, phase_forcee=1)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        poids = config.POIDS_SHAPING["boost_ramasse"]
        recompenses_par_phase = []

        for phase in (1, 2, 3, 4, 5):
            rf = MaRecompense(dt_step=0.1, phase_forcee=phase)
            st.goal_scored = False
            st.ball.position = np.array([0.0, -1000.0, 93.15], dtype=np.float32)
            st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
            cb = st.cars[blue_id]
            cb.physics.position = np.array([0.0, -3000.0, 17.0], dtype=np.float32)
            cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            cb.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            cb.wheels_with_contact = (True, True, True, True)
            cb.ball_touches = 0
            cb.demo_respawn_timer = 0.0
            cb.boost_amount = 20.0
            _invalider_caches(st)
            rf.reset(agents, st, {})

            # Petit pad (+12 boost)
            cb.boost_amount = 32.0
            r_small = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
            assert abs(r_small - poids * 0.12) < 1e-5

            # Consommation de boost (32 -> 0) : aucune récompense
            cb.boost_amount = 0.0
            r_drop = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
            assert abs(r_drop) < 1e-5

            # Gros pad (0 -> 100 boost) : strictement proportionnel
            cb.boost_amount = 100.0
            r_big = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
            assert abs(r_big - poids * 1.00) < 1e-5
            assert abs((r_big / r_small) - (100.0 / 12.0)) < 1e-4

            # Gain partiel (99.5 -> 100) : strictement proportionnel sans seuil arbitraire
            cb.boost_amount = 99.5
            rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
            cb.boost_amount = 100.0
            r_tiny = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
            assert abs(r_tiny - poids * 0.005) < 1e-5

            # Anti-exploit : respawn après démolition (0 -> 33.3) ne doit PAS rapporter de boost
            cb.demo_respawn_timer = 3.0
            cb.boost_amount = 0.0
            rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
            cb.demo_respawn_timer = 0.0
            cb.boost_amount = 33.3
            r_respawn = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
            assert abs(r_respawn) < 1e-5

            recompenses_par_phase.append((r_small, r_big))

        # Identique dans toutes les phases 1 à 5
        for r_s, r_b in recompenses_par_phase:
            assert abs(r_s - recompenses_par_phase[0][0]) < 1e-6
            assert abs(r_b - recompenses_par_phase[0][1]) < 1e-6
    finally:
        env.close()


def test_phase2_vitesse_but_et_air_time_offensif():
    env = creer_environnement(render=False, phase_forcee=2)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]

        def score_with_speed(vy: float, air_steps: int) -> float:
            rf = MaRecompense(dt_step=0.1, phase_forcee=2)
            st.goal_scored = False
            st.ball.position = np.array([0.0, 2000.0, 600.0], dtype=np.float32)
            st.ball.linear_velocity = np.array([0.0, vy, 0.0], dtype=np.float32)
            cb = st.cars[blue_id]
            cb.physics.position = np.array([0.0, 1700.0, 500.0], dtype=np.float32)
            cb.wheels_with_contact = (False, False, False, False)
            cb.ball_touches = 1
            _invalider_caches(st)
            rf.reset(agents, st, {})
            for _ in range(air_steps):
                rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
                cb.ball_touches = 0
            _marquer_but_bleu(st, vy=vy)
            return rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})[blue_id]

        r_lent = score_with_speed(500.0, air_steps=0)
        r_rapide = score_with_speed(3500.0, air_steps=0)
        r_rapide_air = score_with_speed(3500.0, air_steps=15)
        assert r_rapide > r_lent + 12.0
        assert r_rapide_air > r_rapide + 18.0
    finally:
        env.close()


def test_phase3_rotations_et_touches_aeriennes_bonifiees_sur_but():
    env = creer_environnement(render=False, phase_forcee=3)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        rf = MaRecompense(dt_step=0.1, phase_forcee=3)
        st.goal_scored = False
        st.ball.position = np.array([0.0, 2200.0, 700.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, 1200.0, 0.0], dtype=np.float32)
        cb = st.cars[blue_id]
        cb.physics.position = np.array([0.0, 2000.0, 620.0], dtype=np.float32)
        cb.physics.linear_velocity = np.array([0.0, 1200.0, 0.0], dtype=np.float32)
        cb.physics.angular_velocity = np.array([0.0, 5.0, 0.0], dtype=np.float32)
        cb.wheels_with_contact = (False, False, False, False)
        _invalider_caches(st)
        rf.reset(agents, st, {})

        shaping_sum = 0.0
        for i in range(10):
            cb.ball_touches = 1 if i in (0, 4, 8) else 0
            shaping_sum += rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]

        assert rf._trackers[blue_id].touches_air == 3
        assert rf._trackers[blue_id].rotations_air_tours > 0.5

        cb.ball_touches = 0
        _marquer_but_bleu(st, vy=1800.0)
        r_but = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert r_but > shaping_sum * 3.0
    finally:
        env.close()


def test_phase4_flip_reset_physique_et_anti_faux_positif_sol():
    env = creer_environnement(render=False, phase_forcee=4)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        rf = MaRecompense(dt_step=0.1, phase_forcee=4)
        st.goal_scored = False
        cb = st.cars[blue_id]

        # 1. Faux positif au sol -> 0 reset
        cb.physics.position = np.array([0.0, 0.0, 17.0], dtype=np.float32)
        st.ball.position = np.array([0.0, 50.0, 93.0], dtype=np.float32)
        cb.has_flipped = True
        _invalider_caches(st)
        rf.reset(agents, st, {})
        cb.has_flipped = False
        cb.wheels_with_contact = (True, True, True, True)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf._trackers[blue_id].flip_resets == 0

        # 2. Vrai flip reset en plein air sur la balle -> 1 reset
        cb.physics.position = np.array([0.0, 2000.0, 800.0], dtype=np.float32)
        st.ball.position = np.array([0.0, 2050.0, 900.0], dtype=np.float32)
        cb.has_flipped = True
        cb.wheels_with_contact = (False, False, False, False)
        _invalider_caches(st)
        rf.reset(agents, st, {})

        cb.has_flipped = False
        cb.has_double_jumped = False
        cb.air_time_since_jump = 0.0
        cb.wheels_with_contact = (True, True, True, True)
        cb.ball_touches = 1
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf._trackers[blue_id].flip_resets == 1

        cb.ball_touches = 0
        _marquer_but_bleu(st, vy=2000.0)
        r_but = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert r_but >= config.POIDS_SHAPING["but_marque"] + config.BONUS_CONVERSION_BUT["flip_reset"]
    finally:
        env.close()


def test_phase5_multi_axes_distincts_pitch_yaw_roll():
    env = creer_environnement(render=False, phase_forcee=5)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]

        def run_with_axes(axes_vecs):
            rf = MaRecompense(dt_step=0.1, phase_forcee=5)
            st.goal_scored = False
            st.ball.position = np.array([0.0, 2000.0, 750.0], dtype=np.float32)
            st.ball.linear_velocity = np.array([0.0, 1000.0, 0.0], dtype=np.float32)
            cb = st.cars[blue_id]
            cb.physics.position = np.array([0.0, 1800.0, 700.0], dtype=np.float32)
            cb.physics.euler_angles = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            cb.wheels_with_contact = (False, False, False, False)
            cb.ball_touches = 1
            _invalider_caches(st)
            rf.reset(agents, st, {})
            for w in axes_vecs:
                cb.physics.angular_velocity = np.array(w, dtype=np.float32)
                rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
                cb.ball_touches = 0
            n_axes = rf._trackers[blue_id].nb_axes_distincts()
            _marquer_but_bleu(st, vy=1800.0)
            r_but = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})[blue_id]
            return n_axes, r_but

        n1, r1 = run_with_axes([[4.0, 0.0, 0.0]] * 6)  # 1 axe
        n2, r2 = run_with_axes([[4.0, 4.0, 0.0]] * 6)  # 2 axes
        n3, r3 = run_with_axes([[4.0, 4.0, 4.0]] * 6)  # 3 axes
        assert (n1, n2, n3) == (1, 2, 3)
        assert r3 > r2 > r1
    finally:
        env.close()


def test_resnet_actor_critic_et_export_portable(tmp_path):
    actor, critic = creer_resnet_actor_critic(TAILLE_OBSERVATION, NB_ACTIONS, torch.float32, torch.device("cpu"))
    obs_batch = [np.zeros(TAILLE_OBSERVATION, dtype=np.float32), np.ones(TAILLE_OBSERVATION, dtype=np.float32)]
    acts, lps = actor.get_actions(["blue-0", "orange-0"], obs_batch)
    assert len(list(acts)) == 2 and lps.shape == (2,)
    logits, ent = actor.get_backprop_data(["blue-0", "orange-0"], obs_batch, np.array([[0], [1]], dtype=np.int64))
    assert logits.shape == (2, 1) and ent.item() > 0.0
    vals = critic.forward(["blue-0", "orange-0"], obs_batch)
    assert vals.shape == (2, 1)

    out = sauvegarder_modele(actor, chemin=tmp_path / "model.pt", infos={"timesteps": 999, "taux_buts_pct": 60.0})
    m2, infos = charger_modele(out, device="cpu")
    assert infos["timesteps"] == 999
    act = choisir_action(m2, np.zeros(TAILLE_OBSERVATION, dtype=np.float32), deterministe=True)
    assert act.shape == (1,) and 0 <= int(act[0]) < NB_ACTIONS
