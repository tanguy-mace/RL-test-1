"""Tests unitaires pour RL-test-1 : symétrie 1v1, 5 phases progressives, flip reset, multi-axes et bonus but."""

from __future__ import annotations

import math

import numpy as np
from rlgym.rocket_league import common_values

import config
from env_jeu import TAILLE_OBSERVATION, creer_environnement
from modele import MonModele, charger_modele, choisir_action, sauvegarder_modele
from recompenses import MaRecompense, calculer_phase_curriculum


def _invalider_caches(st) -> None:
    """Invalide les caches d'inversion après mutation directe de GameState dans un test."""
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


def test_curriculum_5_tranches_de_20_pourcent():
    assert config.NB_PHASES == 5
    assert config.DUREE_PAR_PHASE_MINUTES == 60.0
    assert config.DUREE_MINUTES_DEFAUT == 300.0
    assert calculer_phase_curriculum(0.00)[0] == 1
    assert calculer_phase_curriculum(0.199)[0] == 1
    assert calculer_phase_curriculum(0.20)[0] == 2
    assert calculer_phase_curriculum(0.399)[0] == 2
    assert calculer_phase_curriculum(0.40)[0] == 3
    assert calculer_phase_curriculum(0.599)[0] == 3
    assert calculer_phase_curriculum(0.60)[0] == 4
    assert calculer_phase_curriculum(0.799)[0] == 4
    assert calculer_phase_curriculum(0.80)[0] == 5
    assert calculer_phase_curriculum(1.00)[0] == 5


def test_symetrie_observation_1v1_bleu_orange():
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

        cb = st.cars[blue_id]
        co = st.cars[orange_id]
        cb.physics.position = np.array([500.0, -2000.0, 17.0], dtype=np.float32)
        cb.physics.euler_angles = np.array([0.0, math.pi / 2, 0.0], dtype=np.float32)
        cb.physics.linear_velocity = np.array([0.0, 500.0, 0.0], dtype=np.float32)
        cb.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        cb.boost_amount = 50.0
        cb.wheels_with_contact = (True, True, True, True)

        co.physics.position = np.array([-500.0, 2000.0, 17.0], dtype=np.float32)
        co.physics.euler_angles = np.array([0.0, -math.pi / 2, 0.0], dtype=np.float32)
        co.physics.linear_velocity = np.array([0.0, -500.0, 0.0], dtype=np.float32)
        co.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        co.boost_amount = 50.0
        co.wheels_with_contact = (True, True, True, True)
        _invalider_caches(st)

        obs = env.obs_builder.build_obs(agents, st, {})
        assert obs[blue_id].shape == (TAILLE_OBSERVATION,)
        assert obs[blue_id].dtype == np.float32
        assert np.all(np.isfinite(obs[blue_id]))
        assert np.allclose(obs[blue_id], obs[orange_id], atol=1e-4)
    finally:
        env.close()


def test_phase1_but_vs_encaisse_sans_bonus_aerien():
    env = creer_environnement(render=False, phase_forcee=1)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        orange_id = [a for a in agents if st.cars[a].team_num == common_values.ORANGE_TEAM][0]
        rf = MaRecompense(phase_forcee=1)
        rf.reset(agents, st, {})

        _marquer_but_bleu(st, vy=4000.0)
        rew = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})
        assert 28.0 < rew[blue_id] < 32.0  # Pas de bonus vitesse en Phase 1 !
        assert rew[orange_id] < -28.0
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
        assert r_rapide > r_lent + 10.0, f"Tir rapide ({r_rapide}) doit battre tir lent ({r_lent})"
        assert r_rapide_air > r_rapide + 15.0, f"But avec air time ({r_rapide_air}) doit être fortement bonifié"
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


def test_phase4_detection_physique_flip_reset_et_anti_faux_positif_sol():
    env = creer_environnement(render=False, phase_forcee=4)
    try:
        st, agents = _reset_etat_base(env)
        blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
        rf = MaRecompense(dt_step=0.1, phase_forcee=4)
        st.goal_scored = False
        cb = st.cars[blue_id]

        # 1. Faux positif au sol -> NE DOIT PAS compter comme flip reset
        cb.physics.position = np.array([0.0, 0.0, 17.0], dtype=np.float32)
        st.ball.position = np.array([0.0, 50.0, 93.0], dtype=np.float32)
        cb.has_flipped = True
        _invalider_caches(st)
        rf.reset(agents, st, {})
        cb.has_flipped = False
        cb.wheels_with_contact = (True, True, True, True)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf._trackers[blue_id].flip_resets == 0

        # 2. Vrai flip reset en plein air sur la balle -> DOIT compter (= 1)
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
        r_but_reset = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert r_but_reset >= config.POIDS_SHAPING["but_marque"] + config.BONUS_CONVERSION_BUT["flip_reset"]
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

        n1, r1 = run_with_axes([[4.0, 0.0, 0.0]] * 6)  # 1 axe (roll)
        n2, r2 = run_with_axes([[4.0, 4.0, 0.0]] * 6)  # 2 axes (roll + pitch)
        n3, r3 = run_with_axes([[4.0, 4.0, 4.0]] * 6)  # 3 axes (roll + pitch + yaw)
        assert (n1, n2, n3) == (1, 2, 3)
        assert r3 > r2 > r1
    finally:
        env.close()


def test_sauvegarde_chargement_inference_modele(tmp_path):
    m = MonModele()
    out = sauvegarder_modele(m, chemin=tmp_path / "model.pt", infos={"timesteps": 12345, "taux_buts_pct": 50.0})
    m2, infos = charger_modele(out, device="cpu")
    assert infos["timesteps"] == 12345
    act = choisir_action(m2, np.zeros(TAILLE_OBSERVATION, dtype=np.float32), deterministe=True)
    assert act.shape == (1,) and 0 <= int(act[0]) < 90
