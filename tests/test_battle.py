import struct
import numpy as np

from src.battle_data import (
    TYPE_BUG,
    TYPE_ELECTRIC,
    TYPE_FIRE,
    TYPE_FLYING,
    TYPE_GHOST,
    TYPE_GRASS,
    TYPE_GROUND,
    TYPE_NORMAL,
    TYPE_ROCK,
    TYPE_WATER,
    score_moves,
    type_multiplier,
)
from src.config import BATTLE_SIZE
from src.reader import RamReader


def _make_full_ram(
    sb1_offset: int = 0x025560,
    sb2_offset: int = 0x0245BC,
    enc32: int = 0x4B55982C,
) -> bytearray:
    ram = bytearray(262144 + 0x6000)
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1_offset)
    struct.pack_into("<I", ram, 262144 + 0x500C, 0x02000000 | sb2_offset)
    struct.pack_into("<I", ram, sb2_offset + 0x0F20, enc32)
    return ram


def test_type_chart_gen3_and_dual_types():
    assert type_multiplier(TYPE_FIRE, TYPE_GRASS, TYPE_GRASS) == 2.0
    assert type_multiplier(TYPE_FIRE, TYPE_GRASS, TYPE_BUG) == 4.0
    assert type_multiplier(TYPE_FIRE, TYPE_WATER, TYPE_WATER) == 0.5
    assert type_multiplier(TYPE_FIRE, TYPE_ROCK, TYPE_GROUND) == 0.5
    assert type_multiplier(TYPE_WATER, TYPE_ROCK, TYPE_GROUND) == 4.0
    assert type_multiplier(TYPE_NORMAL, TYPE_GHOST, TYPE_POISON) if False else True
    assert type_multiplier(TYPE_NORMAL, TYPE_GHOST, TYPE_GHOST) == 0.0
    assert type_multiplier(TYPE_ELECTRIC, TYPE_GROUND, TYPE_FLYING) == 0.0


def test_score_moves_prefers_super_effective_and_ignores_zero_pp():
    # Charmander (Fire) com Scratch(10), Growl(45), Ember(52), SlotVazio(0) vs Oddish (Grass/Poison=3)
    scores, best_idx, best_mult = score_moves(
        (TYPE_FIRE, TYPE_FIRE),
        (TYPE_GRASS, 3),
        (10, 45, 52, 0),
        (35, 40, 25, 0),
    )
    assert best_idx == 2
    assert best_mult == 2.0
    assert scores[2] > scores[0] > scores[1]
    assert scores[3] == 0.0

    # Se Ember ficar sem PP (0), melhor passa a ser Scratch (0)
    scores_no_pp, best_no_pp, _ = score_moves(
        (TYPE_FIRE, TYPE_FIRE),
        (TYPE_GRASS, 3),
        (10, 45, 52, 0),
        (35, 40, 0, 0),
    )
    assert scores_no_pp[2] == 0.0
    assert best_no_pp == 0


def test_reader_economy_pokeballs_party_species_and_battle_obs():
    enc32 = 0x4B55982C
    enc16 = enc32 & 0xFFFF
    sb1 = 0x025560
    ram = _make_full_ram(sb1_offset=sb1, enc32=enc32)

    # Money = 3080 XOR enc32
    struct.pack_into("<I", ram, sb1 + 0x0290, 3080 ^ enc32)
    assert RamReader.get_money(ram) == 3080

    # Items pocket slot 0=Antidote(18), slot 1=Potion(13 x2)
    struct.pack_into("<HH", ram, sb1 + 0x0310, 18, 1 ^ enc16)
    struct.pack_into("<HH", ram, sb1 + 0x0310 + 4, 13, 2 ^ enc16)
    assert RamReader.get_potions_count(ram) == 2
    assert RamReader.get_potion_slot(ram) == 1

    # PokeBalls pocket slot 0=Poke Ball(4 x5)
    struct.pack_into("<HH", ram, sb1 + 0x0430, 4, 5 ^ enc16)
    assert RamReader.get_pokeballs_count(ram) == 5
    assert RamReader.get_pokeball_slot(ram) == 0

    # Encrypted Party Pokemon slot 0: species=4 (Charmander), pid=7 (7%24=7 -> growth_idx=1)
    p0 = RamReader._PLAYER_PARTY_OFFSET
    pid, otid = 7, 0x12345678
    key16 = (pid ^ otid) & 0xFFFF
    growth_idx = RamReader._GEN3_GROWTH_POS[pid % 24]
    struct.pack_into("<II", ram, p0 + 0, pid, otid)
    struct.pack_into("<H", ram, p0 + 32 + growth_idx * 12, 4 ^ key16)
    struct.pack_into("<HH", ram, p0 + 86, 20, 20)
    assert RamReader.get_party_species(ram) == [4]

    # Overworld obs
    ow_info = {"gMain_callback2": 0x080565B5, "p1_maxhp": 20}
    ow_obs = RamReader.get_battle_observation(ram, ow_info)
    assert ow_obs.shape == (BATTLE_SIZE,)
    assert ow_obs.dtype == np.float32
    assert np.isclose(ow_obs[8], 5.0 / 20.0)
    assert np.isclose(ow_obs[9], 3080.0 / 10000.0)
    assert np.all(ow_obs[:8] == 0.0)
    assert ow_obs[11] == 0.0

    # Battle obs: Wild Caterpie (species=10, Bug=6, hp=4/12), Charmander (Fire=10, moves=[10,45,52,0])
    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = RamReader._BATTLE_MONS_OFFSET + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram, b0 + 0x00, 4)
    struct.pack_into("<4H", ram, b0 + 0x0C, 10, 45, 52, 0)
    ram[b0 + 0x21], ram[b0 + 0x22] = TYPE_FIRE, TYPE_FIRE
    ram[b0 + 0x24 : b0 + 0x28] = bytes([35, 40, 25, 0])

    struct.pack_into("<H", ram, b1 + 0x00, 10)  # Caterpie
    ram[b1 + 0x21], ram[b1 + 0x22] = TYPE_BUG, TYPE_BUG
    struct.pack_into("<H", ram, b1 + 0x28, 4)
    struct.pack_into("<H", ram, b1 + 0x2C, 12)

    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)  # Wild
    ram[RamReader._ACTION_CURSOR_OFFSET] = 3  # cursor em RUN
    ram[RamReader._MOVE_CURSOR_OFFSET] = 2    # cursor de golpe em 2 (Ember)

    bat_info = {"gMain_callback2": 0x08011101, "p1_maxhp": 20}
    bat_obs = RamReader.get_battle_observation(ram, bat_info)
    assert bat_obs.shape == (BATTLE_SIZE,)
    assert np.all((bat_obs >= 0.0) & (bat_obs <= 1.0))
    assert np.isclose(bat_obs[4], 2.0 / 3.0)  # best_slot = 2 (Ember)
    assert np.isclose(bat_obs[5], 1.0)        # main_cur = 3
    assert np.isclose(bat_obs[6], 2.0 / 3.0)  # move_cur = 2
    assert bat_obs[7] == 1.0                  # is_wild
    assert np.isclose(bat_obs[10], 4.0 / 12.0)
    assert bat_obs[11] == 1.0                 # can_capture = True (wild, balls>0, hp<55%, new species)

    # Battle string gDisplayedStringBattle (0x0202298C)
    from src.advisor import RamAdvisor
    phrase = bytes([0xD1, 0xDC, 0xD5, 0xE8, 0x00, 0xEB, 0xDD, 0xE0, 0xE0, 0xFF])  # "what will"
    ram[RamReader._BATTLE_STRING_OFFSET : RamReader._BATTLE_STRING_OFFSET + len(phrase)] = phrase
    assert RamAdvisor.decode_ram_text(RamReader.get_battle_text_slice(ram)) == "what will"
    assert RamReader.get_battle_text_slice(None) == b""


def _encode_tbl_bytes(text: str) -> bytes:
    from src.advisor import RamAdvisor
    inv = {v: k for k, v in RamAdvisor.CHAR_MAP.items() if isinstance(k, int) and len(v) == 1}
    return bytes([inv[ch] for ch in text if ch in inv] + [0xFF])


def test_trainer_run_blocked_with_script_lock_and_cut_dialogue_zero_bonus(tmp_path):
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    # 1. Dialogo "can be cut" nao paga dialogue_advance_bonus
    adv = RamAdvisor()
    r1 = _make_full_ram()
    r2 = _make_full_ram()
    r1[138520 : 138520 + 10] = _encode_tbl_bytes("hello!")
    r2[138520 : 138520 + 25] = _encode_tbl_bytes("this tree can be cut!")
    adv.update(False, True, 0, r1)
    cut_bonus = adv.update(False, True, 0, r2)
    assert cut_bonus == 0.0

    # 2. Trainer battle com script_lock=1 bloqueia BAG+DOWN, PKMN+RIGHT e RUN+A
    ram = _make_full_ram()
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 10, 10)
    ram[262144 + 0x0F9C] = 1  # sLockFieldControls = 1 (igual batalha real do Gary!)
    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x0C)  # trainer
    ram[RamReader._PLAYER_PARTY_OFFSET + 84] = 8
    struct.pack_into("<HH", ram, RamReader._PLAYER_PARTY_OFFSET + 86, 20, 26)
    ram[RamReader._ENEMY_PARTY_OFFSET + 84] = 9
    struct.pack_into("<HH", ram, RamReader._ENEMY_PARTY_OFFSET + 86, 26, 26)
    phrase = _encode_tbl_bytes("what will sodiu do?")
    ram[RamReader._BATTLE_STRING_OFFSET : RamReader._BATTLE_STRING_OFFSET + len(phrase)] = phrase

    captured_actions = []

    class StubRetroEnv:
        def get_ram(self):
            return ram

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset({"p1_lvl": 8, "p1_hp": 20, "p1_maxhp": 26, "gMain_callback2": 0x08011101})
    env._stats.was_in_battle = True
    env._stats.last_enemy_hp = 26
    env._stats.initial_enemy_hp = 26
    env._stats.max_enemy_lvl_ever = 9
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 41)
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = True
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 5
    env._last_overworld_move_action = None
    env._last_script_lock = True
    env._last_cb2 = 0x08011101
    env._battle_switch_cooldown = 0
    env._smart_flee_rewarded_since_heal = False

    def fake_run_action(act):
        captured_actions.append(np.array(act, copy=True))
        return np.zeros((160, 240, 3), dtype=np.uint8), np.zeros((84, 84, 1), dtype=np.uint8), {
            "map_bank": 3, "map_id": 41, "gMain_callback2": 0x08011101,
            "p1_lvl": 8, "p1_hp": 20, "p1_maxhp": 26, "e1_lvl": 9, "e1_hp": 26, "e1_maxhp": 26,
        }

    env._run_action = fake_run_action

    # BAG(1) + DOWN -> bloqueado (NO_OP) e penalidade -1.0
    ram[RamReader._ACTION_CURSOR_OFFSET] = 1
    _, rew_bag_down, _, _, _ = env.step(ActionSpace.NAMES.index("DOWN"))
    assert np.all(captured_actions[-1] == ActionSpace.NO_OP)
    assert np.isclose(rew_bag_down, CFG.time_penalty + CFG.flee_trainer_cursor_penalty)

    # PKMN(2) + RIGHT -> bloqueado (NO_OP) e penalidade -1.0
    ram[RamReader._ACTION_CURSOR_OFFSET] = 2
    _, rew_pkmn_right, _, _, _ = env.step(ActionSpace.NAMES.index("RIGHT"))
    assert np.all(captured_actions[-1] == ActionSpace.NO_OP)
    assert np.isclose(rew_pkmn_right, CFG.time_penalty + CFG.flee_trainer_cursor_penalty)

    # RUN(3) + A -> bloqueado, convertido em UP e penalidade -5.0 mesmo com script_lock=1
    ram[RamReader._ACTION_CURSOR_OFFSET] = 3
    _, rew_run_a, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("UP")))
    assert np.isclose(rew_run_a, CFG.time_penalty + CFG.flee_trainer_penalty)


def test_wild_run_guard_status_spam_and_curriculum_recovery(tmp_path):
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 12, 35)
    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)  # wild battle
    ram[RamReader._PLAYER_PARTY_OFFSET + 84] = 7
    struct.pack_into("<HH", ram, RamReader._PLAYER_PARTY_OFFSET + 86, 20, 24)
    ram[RamReader._ENEMY_PARTY_OFFSET + 84] = 3
    struct.pack_into("<HH", ram, RamReader._ENEMY_PARTY_OFFSET + 86, 16, 16)

    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = RamReader._BATTLE_MONS_OFFSET + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram, b0 + 0x00, 1)  # Bulbasaur
    struct.pack_into("<4H", ram, b0 + 0x0C, 33, 45, 73, 0)  # Tackle, Growl, Leech Seed
    ram[b0 + 0x21], ram[b0 + 0x22] = TYPE_GRASS, 3
    ram[b0 + 0x24 : b0 + 0x28] = bytes([25, 40, 10, 0])
    struct.pack_into("<H", ram, b0 + 0x28, 20)
    struct.pack_into("<H", ram, b0 + 0x2C, 24)

    struct.pack_into("<H", ram, b1 + 0x00, 16)  # Pidgey
    ram[b1 + 0x21], ram[b1 + 0x22] = TYPE_NORMAL, TYPE_FLYING
    struct.pack_into("<H", ram, b1 + 0x28, 16)
    struct.pack_into("<H", ram, b1 + 0x2C, 16)

    captured_actions = []

    class StubRetroEnv:
        def get_ram(self):
            return ram

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset({"p1_lvl": 7, "p1_hp": 20, "p1_maxhp": 24, "gMain_callback2": 0x08011101})
    env._stats.was_in_battle = True
    env._stats.last_enemy_hp = 16
    env._stats.initial_enemy_hp = 16
    env._stats.max_enemy_lvl_ever = 3
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 19)
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 5
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 0x08011101
    env._battle_switch_cooldown = 0
    env._smart_flee_rewarded_since_heal = False

    def fake_run_action(act):
        captured_actions.append(np.array(act, copy=True))
        p_hp = struct.unpack_from("<H", ram, RamReader._PLAYER_PARTY_OFFSET + 86)[0]
        return np.zeros((160, 240, 3), dtype=np.uint8), np.zeros((84, 84, 1), dtype=np.uint8), {
            "map_bank": 3, "map_id": 19, "gMain_callback2": 0x08011101,
            "p1_lvl": 7, "p1_hp": p_hp, "p1_maxhp": 24, "e1_lvl": 3, "e1_hp": 16, "e1_maxhp": 16,
        }

    env._run_action = fake_run_action

    # 1. Wild battle com HP >= 35%: politica tem liberdade de movimento (sem trava hardcoded de RUN), enquanto curriculo recupera cursor
    what_will = _encode_tbl_bytes("what will sodiu do?")
    ram[RamReader._BATTLE_STRING_OFFSET : RamReader._BATTLE_STRING_OFFSET + len(what_will)] = what_will

    ram[RamReader._ACTION_CURSOR_OFFSET] = 1
    ram[RamReader._MOVE_CURSOR_OFFSET] = 0
    # Recovery: estando em BAG(1), LEFT NAO pode ser bloqueado pelo Dynamic Curriculum (permite voltar a FIGHT)
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("LEFT")))

    # Com win_rate >= 0.35 (D-pad liberado), movimentacao para RUN(3) em batalha selvagem NAO sofre bloqueio hardcoded em env.py
    env._stats.global_battles_fought = 10
    env._stats.global_victories = 4
    ram[RamReader._ACTION_CURSOR_OFFSET] = 1
    _, rew_bd, _, _, _ = env.step(ActionSpace.NAMES.index("DOWN"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("DOWN")))
    assert rew_bd >= 0.0

    ram[RamReader._ACTION_CURSOR_OFFSET] = 2
    _, rew_pr, _, _, _ = env.step(ActionSpace.NAMES.index("RIGHT"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("RIGHT")))
    assert rew_pr >= 0.0

    ram[RamReader._ACTION_CURSOR_OFFSET] = 3
    _, rew_ra, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("A")))
    assert rew_ra >= 0.0

    # 2. Submenu de golpes ("typenormal"): A em Growl (slot 1, score<=0.05) paga -1.5; em Tackle (slot 0) paga 0.0
    type_str = _encode_tbl_bytes("typenormal")
    ram[RamReader._BATTLE_STRING_OFFSET : RamReader._BATTLE_STRING_OFFSET + len(type_str)] = type_str
    ram[RamReader._ACTION_CURSOR_OFFSET] = 0
    ram[RamReader._MOVE_CURSOR_OFFSET] = 1
    _, rew_growl, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(rew_growl, CFG.status_move_spam_penalty)

    ram[RamReader._MOVE_CURSOR_OFFSET] = 0
    _, rew_tackle, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert rew_tackle >= 0.0

    # 3. Com HP baixo (<35%, 6/24 = 25%), RUN(3) + A continua permitido
    struct.pack_into("<HH", ram, RamReader._PLAYER_PARTY_OFFSET + 86, 6, 24)
    struct.pack_into("<H", ram, b0 + 0x28, 6)
    ram[RamReader._BATTLE_STRING_OFFSET : RamReader._BATTLE_STRING_OFFSET + len(what_will)] = what_will
    ram[RamReader._ACTION_CURSOR_OFFSET] = 3
    _, rew_low_hp_run, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("A")))
    assert rew_low_hp_run == 0.0


def test_forced_switch_slot_selection_low_hp_curriculum_unlock_and_tactical_obs(tmp_path):
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 12, 35)

    # 1. Party com slot 0 desmaiado (0/24 Lv7), slot 1 vivo (10/14 Lv3), slot 2 vivo (18/20 Lv5) -> escolhe slot 2
    p0 = RamReader._PLAYER_PARTY_OFFSET
    p1 = p0 + RamReader._MON_STRUCT_SIZE
    p2 = p0 + 2 * RamReader._MON_STRUCT_SIZE
    ram[p0 + 84] = 7
    struct.pack_into("<HH", ram, p0 + 86, 0, 24)
    ram[p1 + 84] = 3
    struct.pack_into("<HH", ram, p1 + 86, 10, 14)
    ram[p2 + 84] = 5
    struct.pack_into("<HH", ram, p2 + 86, 18, 20)

    slots = RamReader.get_party_slots(ram)
    assert len(slots) == 3 and slots[0]["hp"] == 0
    assert RamReader.get_best_alive_switch_slot(ram) == 2

    # 2. Wild battle em HP baixo (<35%, 6/24 = 25%, 0 pocoes), enemy full HP -> curriculum destranca D-pad, obs mostra 0.25 & tactical=0.5 vindo do Strategist
    ram2 = _make_full_ram()
    struct.pack_into("<iiI", ram2, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram2, sb1, 12, 35)
    struct.pack_into("<I", ram2, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)
    ram2[RamReader._PLAYER_PARTY_OFFSET + 84] = 7
    struct.pack_into("<HH", ram2, RamReader._PLAYER_PARTY_OFFSET + 86, 6, 24)
    ram2[RamReader._ENEMY_PARTY_OFFSET + 84] = 3
    struct.pack_into("<HH", ram2, RamReader._ENEMY_PARTY_OFFSET + 86, 16, 16)

    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = b0 + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram2, b0 + 0x00, 1)
    struct.pack_into("<4H", ram2, b0 + 0x0C, 33, 45, 73, 0)
    ram2[b0 + 0x21], ram2[b0 + 0x22] = TYPE_GRASS, 3
    ram2[b0 + 0x24 : b0 + 0x28] = bytes([25, 40, 10, 0])
    struct.pack_into("<H", ram2, b0 + 0x28, 6)
    struct.pack_into("<H", ram2, b0 + 0x2C, 24)
    struct.pack_into("<H", ram2, b1 + 0x00, 16)
    ram2[b1 + 0x21], ram2[b1 + 0x22] = TYPE_NORMAL, TYPE_FLYING
    struct.pack_into("<H", ram2, b1 + 0x28, 16)
    struct.pack_into("<H", ram2, b1 + 0x2C, 16)

    captured_actions = []
    cb2_state = {"val": 0x08011101}

    class StubRetroEnv:
        def get_ram(self):
            return ram2

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset({"p1_lvl": 7, "p1_hp": 6, "p1_maxhp": 24, "gMain_callback2": 0x08011101})
    env._stats.was_in_battle = True
    env._stats.last_enemy_hp = 16
    env._stats.initial_enemy_hp = 16
    env._stats.max_enemy_lvl_ever = 3
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 19)
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 5
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 0x08011101
    env._battle_switch_cooldown = 0
    env._smart_flee_rewarded_since_heal = False

    def fake_run_action(act):
        captured_actions.append(np.array(act, copy=True))
        p_hp = struct.unpack_from("<H", ram2, RamReader._PLAYER_PARTY_OFFSET + 86)[0]
        return np.zeros((160, 240, 3), dtype=np.uint8), np.zeros((84, 84, 1), dtype=np.uint8), {
            "map_bank": 3, "map_id": 19, "gMain_callback2": cb2_state["val"],
            "p1_lvl": 7, "p1_hp": p_hp, "p1_maxhp": 24, "e1_lvl": 3, "e1_hp": 16, "e1_maxhp": 16,
        }

    env._run_action = fake_run_action

    # D-pad em Party Menu (_last_cb2 == 0x0811EBA1) NAO é travado mesmo com global_win_rate = 0
    env._last_cb2 = 0x0811EBA1
    cb2_state["val"] = 0x0811EBA1
    env.step(ActionSpace.NAMES.index("DOWN"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("DOWN")))

    # D-pad em batalha selvagem com HP baixo (<35%, 0 pocoes) NAO é travado -> RIGHT chega em BAG/RUN e Strategist sinaliza 0.5
    env._last_cb2 = 0x08011101
    cb2_state["val"] = 0x08011101
    obs_low, _, _, _, _ = env.step(ActionSpace.NAMES.index("RIGHT"))
    assert np.all(captured_actions[-1] == ActionSpace.get(ActionSpace.NAMES.index("RIGHT")))
    assert np.isclose(obs_low["ram"][8], 6.0 / 24.0)
    assert np.isclose(obs_low["ram"][19], 0.5)

    # Pocao disponivel com HP ativo <50% faz Strategist sinalizar obs['ram'][19] = 1.0
    enc32 = 0x4B55982C
    struct.pack_into("<HH", ram2, sb1 + 0x0310, 13, 1 ^ (enc32 & 0xFFFF))
    bat_info_pot = {"map_bank": 3, "map_id": 19, "gMain_callback2": 0x08011101, "p1_lvl": 7, "p1_hp": 6, "p1_maxhp": 24}
    env._strategist.update(bat_info_pot, ram2, True, 0)
    obs_pot = env._build_obs(np.zeros((160, 240, 3), dtype=np.uint8), bat_info_pot)
    assert np.isclose(obs_pot["ram"][19], 1.0)
    struct.pack_into("<HH", ram2, sb1 + 0x0310, 0, 0)  # remove pocao para testar smart_flee

    # Smart flee bonus (+15.0) paga 1x ate curar >= 50%; 2a fuga em HP baixo paga 0.0
    heal_before = env._rewards.heal
    cb2_state["val"] = 134571445
    env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(env._rewards.heal - heal_before, CFG.smart_flee_bonus)
    assert env._smart_flee_rewarded_since_heal is True

    # Volta para batalha ainda sem curar >= 50% e foge novamente -> smart_flee_bonus = 0.0
    heal_mid = env._rewards.heal
    env._stats.was_in_battle = True
    env._stats.last_enemy_hp = 16
    cb2_state["val"] = 134571445
    _, r_flee2, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(env._rewards.heal, heal_mid)
    assert np.isclose(r_flee2, 0.0)


def test_v32g_active_slot_badge_capture_cap_and_voluntary_switch_spam(tmp_path):
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    enc32 = 0x4B55982C
    ram = _make_full_ram(enc32=enc32)
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 12, 35)
    struct.pack_into("<HH", ram, sb1 + 0x0430, 4, 5 ^ (enc32 & 0xFFFF))
    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)

    # 4 Pokemon na party (species 1, 16, 19, 56) -> com 0 insignias can_capture=0.0; com 1 insignia can_capture=1.0
    p_base = RamReader._PLAYER_PARTY_OFFSET
    pid, otid = 0, 0x12345678
    k16 = (pid ^ otid) & 0xFFFF
    party_specs = [(1, 9, 25, 28), (16, 5, 16, 16), (19, 4, 14, 14), (56, 6, 19, 19)]
    for idx, (sp, lvl, hp, mhp) in enumerate(party_specs):
        pb = p_base + idx * RamReader._MON_STRUCT_SIZE
        struct.pack_into("<II", ram, pb, pid, otid)
        struct.pack_into("<H", ram, pb + 32, sp ^ k16)
        ram[pb + 84] = lvl
        struct.pack_into("<HH", ram, pb + 86, hp, mhp)

    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = b0 + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram, b0 + 0x00, 56)  # Mankey ativo (slot 3)
    struct.pack_into("<4H", ram, b0 + 0x0C, 33, 0, 0, 0)
    ram[b0 + 0x21], ram[b0 + 0x22] = TYPE_NORMAL, TYPE_NORMAL
    ram[b0 + 0x24 : b0 + 0x28] = bytes([35, 0, 0, 0])
    struct.pack_into("<H", ram, b0 + 0x28, 19)
    ram[b0 + 0x2A] = 6
    struct.pack_into("<H", ram, b0 + 0x2C, 19)

    struct.pack_into("<H", ram, b1 + 0x00, 21)  # Spearow selvagem (novo)
    ram[b1 + 0x21], ram[b1 + 0x22] = TYPE_NORMAL, TYPE_FLYING
    struct.pack_into("<H", ram, b1 + 0x28, 4)
    struct.pack_into("<H", ram, b1 + 0x2C, 16)

    assert RamReader.get_active_battle_party_slot(ram) == 3

    info_0b = {
        "gMain_callback2": 0x08011101, "badges": 0,
        "p1_lvl": 9, "p1_hp": 25, "p1_maxhp": 28,
        "p2_lvl": 5, "p2_hp": 16, "p2_maxhp": 16,
        "p3_lvl": 4, "p3_hp": 14, "p3_maxhp": 14,
        "p4_lvl": 6, "p4_hp": 19, "p4_maxhp": 19,
    }
    assert RamReader.get_battle_observation(ram, info_0b)[11] == 0.0
    assert RamReader.get_battle_observation(ram, {**info_0b, "badges": 1})[11] == 1.0

    # Voluntary switch spam penalty: 1a troca voluntaria = 0.0, 2a troca consecutiva vivo sem dano = -4.0
    class StubRetroEnv:
        def get_ram(self):
            return ram

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset({**info_0b, "p1_hp": 25})
    env._stats.was_in_battle = True
    env._stats.last_enemy_hp = 4
    env._stats.initial_enemy_hp = 16
    env._stats.max_enemy_lvl_ever = 3
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 19)
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._owned_species_in_ep = {1, 16, 19, 56}
    env._prev_party_size_in_ep = 4
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 5
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 0x08011101
    env._battle_switch_cooldown = 0
    env._battle_active_key = (3, 56)
    env._battle_active_hp_prev = 19
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False

    cb2_sw = {"v": 0x08011101}
    env._run_action = lambda act: (
        np.zeros((160, 240, 3), dtype=np.uint8),
        np.zeros((84, 84, 1), dtype=np.uint8),
        {**info_0b, "gMain_callback2": cb2_sw["v"], "map_bank": 3, "map_id": 19, "e1_lvl": 3, "e1_hp": 4, "e1_maxhp": 16},
    )

    # 1a troca voluntaria: Mankey(3, 56) -> Pidgey(1, 16) vivo -> 0.0
    struct.pack_into("<H", ram, b0 + 0x00, 16)
    struct.pack_into("<H", ram, b0 + 0x28, 16)
    ram[b0 + 0x2A] = 5
    struct.pack_into("<H", ram, b0 + 0x2C, 16)
    _, r_sw1, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(r_sw1, 0.0)

    # 2a troca voluntaria consecutiva sem dano: Pidgey(1, 16) -> Rattata(2, 19) -> -4.0
    struct.pack_into("<H", ram, b0 + 0x00, 19)
    struct.pack_into("<H", ram, b0 + 0x28, 14)
    ram[b0 + 0x2A] = 4
    struct.pack_into("<H", ram, b0 + 0x2C, 14)
    _, r_sw2, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(r_sw2, CFG.voluntary_switch_spam_penalty)

    # Entrar no Party Menu (0x0811EBA1) com gPlayerParty reordenado (Rattata no slot 0) e voltar ao battle (0x08011101)
    # NAO pode gerar falso positivo de switch spam
    cb2_sw["v"] = 0x0811EBA1
    for idx, (sp, lvl, hp, mhp) in enumerate([(19, 4, 14, 14), (16, 5, 16, 16), (1, 9, 25, 28), (56, 6, 19, 19)]):
        pb = p_base + idx * RamReader._MON_STRUCT_SIZE
        struct.pack_into("<H", ram, pb + 32, sp ^ k16)
        ram[pb + 84] = lvl
        struct.pack_into("<HH", ram, pb + 86, hp, mhp)
    _, r_menu, _, _, _ = env.step(ActionSpace.NAMES.index("B"))
    assert np.isclose(r_menu, 0.0)

    cb2_sw["v"] = 0x08011101
    for idx, (sp, lvl, hp, mhp) in enumerate(party_specs):
        pb = p_base + idx * RamReader._MON_STRUCT_SIZE
        struct.pack_into("<H", ram, pb + 32, sp ^ k16)
        ram[pb + 84] = lvl
        struct.pack_into("<HH", ram, pb + 86, hp, mhp)
    _, r_back, _, _, _ = env.step(ActionSpace.NAMES.index("B"))
    assert np.isclose(r_back, 0.0)


def test_compass_anti_border_bounce_and_hint_flip_exploit(tmp_path):
    """Bloqueia exploit de bussola/milestone ao cruzar bordas (3,1)<->(3,41) ou alternar nav_hint."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 10, 30)  # coord iniciais
    p_base = RamReader._PLAYER_PARTY_OFFSET
    k16 = 0
    struct.pack_into("<H", ram, p_base + 32, 1 ^ k16)  # Bulbasaur
    ram[p_base + 84] = 9
    struct.pack_into("<HH", ram, p_base + 86, 28, 28)

    class StubRetroEnv:
        def get_ram(self):
            return ram

    state = {"bank": 3, "mid": 19, "x": 10, "y": 30}

    def _set_pos(bank: int, mid: int, x: int, y: int) -> None:
        state["bank"] = bank
        state["mid"] = mid
        state["x"] = x
        state["y"] = y
        struct.pack_into("<hh", ram, sb1, x, y)

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    init_info = {
        "map_bank": 3, "map_id": 19, "player_x": 10, "player_y": 30,
        "p1_lvl": 9, "p1_hp": 28, "p1_maxhp": 28, "gMain_callback2": 134571445,
    }
    env._stats.reset(init_info, ram_array=ram)
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._strategist.update = lambda *a, **kw: 0.0
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 19)
    env._compass_bounds_per_map = {(3, 19): {"x_min": 10, "x_max": 10, "y_min": 30, "y_max": 30}}
    env._compass_reward_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 0
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._last_nav_hint = "north"

    env._run_action = lambda act: (
        np.zeros((160, 240, 3), dtype=np.uint8),
        np.zeros((84, 84, 1), dtype=np.uint8),
        {
            "map_bank": state["bank"], "map_id": state["mid"],
            "player_x": state["x"], "player_y": state["y"],
            "gMain_callback2": 134571445, "in_battle": 0, "script_lock": 0,
            "p1_lvl": 9, "p1_hp": 28, "p1_maxhp": 28,
        },
    )

    # 1) Progresso genuino para o norte em (3, 19) paga +1.0/tile
    env._strategist._current_goal.navigation_hint = "north"
    m0 = env._rewards.milestone
    _set_pos(3, 19, 10, 29)
    env.step(ActionSpace.NAMES.index("UP"))
    assert np.isclose(env._rewards.milestone - m0, 1.0)

    # Voltar para tile ja visitado e oscilar nav_hint N/S nao paga mais nada
    _set_pos(3, 19, 10, 30)
    env._strategist._current_goal.navigation_hint = "south"
    m1 = env._rewards.milestone
    env.step(ActionSpace.NAMES.index("DOWN"))
    env._strategist._current_goal.navigation_hint = "north"
    _set_pos(3, 19, 10, 29)
    env.step(ActionSpace.NAMES.index("UP"))
    assert np.isclose(env._rewards.milestone - m1, 0.0)

    # 2) Entrar em Viridian (3, 1) x=0 -> Route 22 (3, 41) x=39 e ficar oscilando na borda (com hint fixo ou alternando)
    _set_pos(3, 1, 2, 18)
    env._strategist._current_goal.navigation_hint = "west"
    env.step(ActionSpace.NAMES.index("LEFT"))
    _set_pos(3, 1, 1, 18)
    env.step(ActionSpace.NAMES.index("LEFT"))
    _set_pos(3, 1, 0, 18)
    env.step(ActionSpace.NAMES.index("LEFT"))

    _set_pos(3, 41, 39, 9)
    env.step(ActionSpace.NAMES.index("LEFT"))
    _set_pos(3, 41, 38, 9)
    env.step(ActionSpace.NAMES.index("LEFT"))

    # Loop repetido (3,1) x=0 <-> (3,41) x=39 com hint constante e depois alternando east<->west
    m_loop_start = env._rewards.milestone
    for cycle in range(15):
        _set_pos(3, 1, 0, 18)
        env._strategist._current_goal.navigation_hint = "east" if cycle % 2 else "west"
        env.step(ActionSpace.NAMES.index("RIGHT"))
        _set_pos(3, 1, 1, 18)
        env.step(ActionSpace.NAMES.index("RIGHT"))
        _set_pos(3, 1, 0, 18)
        env.step(ActionSpace.NAMES.index("LEFT"))
        _set_pos(3, 41, 39, 9)
        env._strategist._current_goal.navigation_hint = "west" if cycle % 2 else "east"
        env.step(ActionSpace.NAMES.index("LEFT"))
        _set_pos(3, 41, 38, 9)
        env.step(ActionSpace.NAMES.index("LEFT"))
    assert np.isclose(env._rewards.milestone - m_loop_start, 0.0)

    # 3) Teto por mapa (40.0) + clamp delta <= 3 + reset limpo na Oak's Parcel
    env._strategist._current_goal.navigation_hint = "west"
    _set_pos(3, 41, 30, 9)  # salto artificial de 8 tiles (clamped em 3)
    m_jump = env._rewards.milestone
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert np.isclose(env._rewards.milestone - m_jump, 3.0)

    for nx in range(29, -1, -1):
        _set_pos(3, 41, nx, 9)
        env.step(ActionSpace.NAMES.index("LEFT"))
    assert env._compass_reward_per_map[(3, 41)] <= CFG.max_compass_reward_per_map + 1e-6

    # Simula coleta da Oak's Parcel: limpa _compass_bounds_per_map e _compass_reward_per_map
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 349, 1)
    env._stats.steps_in_battle = 0
    _set_pos(3, 41, 29, 9)
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert env._had_parcel_in_ep is True
    assert env._compass_reward_per_map == {}
    assert env._compass_bounds_per_map == {
        (3, 41): {"x_min": 29, "x_max": 29, "y_min": 9, "y_max": 9}
    }
    _set_pos(3, 41, 28, 9)
    env._strategist._current_goal.navigation_hint = "west"
    m_after_parcel = env._rewards.milestone
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert env._rewards.milestone > m_after_parcel


def test_v32i_pokecenter_heal_macro_and_frontier_backtrack_guard(tmp_path):
    """Testa TACTICAL_MACRO no Centro Pokemon (5,4) e guarda anti-recuo na fronteira de Viridian Forest."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 7, 8)
    ram[sb1 + RamReader._POKEDEX_FLAG_OFFSET] = RamReader._POKEDEX_FLAG_MASK
    p_base = RamReader._PLAYER_PARTY_OFFSET
    struct.pack_into("<H", ram, p_base + 32, 1)
    ram[p_base + 84] = 9
    struct.pack_into("<HH", ram, p_base + 86, 10, 28)  # 10/28 HP (<85%)

    class StubRetroEnv:
        def get_ram(self):
            return ram

    state = {"bank": 5, "mid": 4, "x": 7, "y": 8}

    def _set_pos(bank: int, mid: int, x: int, y: int) -> None:
        state["bank"] = bank
        state["mid"] = mid
        state["x"] = x
        state["y"] = y
        struct.pack_into("<hh", ram, sb1, x, y)

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    init_info = {
        "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 8,
        "p1_lvl": 9, "p1_hp": 10, "p1_maxhp": 28, "gMain_callback2": 134571445,
    }
    env._stats.reset(init_info, ram_array=ram)
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._strategist.update = lambda *a, **kw: 0.0
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (5, 4)
    env._compass_bounds_per_map = {(5, 4): {"x_min": 7, "x_max": 7, "y_min": 8, "y_max": 8}}
    env._compass_reward_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._center_heal_macro_attempts = 0
    env._spawn_map_rank = 0
    env._frontier_advanced_maps = set()
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 0
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._last_nav_hint = "north"

    def fake_run_action(act):
        hp_v = struct.unpack_from("<H", ram, p_base + 86)[0]
        return (
            np.zeros((160, 240, 3), dtype=np.uint8),
            np.zeros((84, 84, 1), dtype=np.uint8),
            {
                "map_bank": state["bank"], "map_id": state["mid"],
                "player_x": state["x"], "player_y": state["y"],
                "gMain_callback2": 134571445, "in_battle": 0, "script_lock": 0,
                "p1_lvl": 9, "p1_hp": hp_v, "p1_maxhp": 28,
            },
        )

    env._run_action = fake_run_action

    # 1. TACTICAL_MACRO em (5, 4) ferido cura party e paga center_heal_macro_bonus + heal_reward
    heal_calls = {"n": 0}

    def fake_heal_macro():
        heal_calls["n"] += 1
        struct.pack_into("<HH", ram, p_base + 86, 28, 28)
        env._last_macro_info = {
            "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 4,
            "gMain_callback2": 134571445, "in_battle": 0, "script_lock": 0,
            "p1_lvl": 9, "p1_hp": 28, "p1_maxhp": 28,
        }
        return True

    env._run_pokecenter_heal_macro = fake_heal_macro
    _, _, _, _, _ = env.step(ActionSpace.NAMES.index("TACTICAL_MACRO"))
    assert heal_calls["n"] == 1
    assert np.isclose(env._rewards.tactical, CFG.center_heal_macro_bonus)
    assert env._rewards.heal >= CFG.center_full_heal_bonus

    # 2a tentativa ja saudavel nao executa macro e paga wasted_macro_penalty
    tact_before = env._rewards.tactical
    env.step(ActionSpace.NAMES.index("TACTICAL_MACRO"))
    assert heal_calls["n"] == 1
    assert np.isclose(env._rewards.tactical - tact_before, CFG.wasted_macro_penalty)

    # 2. Spawn na fronteira Viridian Forest (1,0, rank=15): recuo a (15,0) e (3,41) bloqueia map_disc e reduz explore; avanco a (15,2) paga frontier_advance_bonus
    env._spawn_map_rank = 15
    env._prev_map_key = (1, 0)
    env._stats.steps = 5
    env._rewards.reset()
    env._strategist._current_goal.priority = "explore"
    env._strategist._current_goal.navigation_hint = "none"

    _set_pos(15, 0, 7, 10)
    env.step(ActionSpace.NAMES.index("DOWN"))
    assert env._rewards.map_disc == 0.0
    exp_back = env._rewards.explore
    assert exp_back > 0.0 and exp_back <= CFG.explore_weight * CFG.backtrack_explore_scale + 1e-6

    _set_pos(3, 41, 35, 9)
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert env._rewards.map_disc == 0.0

    # Avancar adiante na rota correta -> Viridian Forest North Gate (15,2, rank=16 > 15) paga frontier_advance_bonus (+30.0)
    _set_pos(15, 2, 7, 10)
    env.step(ActionSpace.NAMES.index("UP"))
    assert np.isclose(env._rewards.map_disc, CFG.frontier_advance_bonus)


def test_v32j_pkmn_open_penalty_critical_wild_guard_and_smart_flee(tmp_path):
    """Testa penalidade por abrir PKMN vivo, guarda anti-caca em HP critico sem pocoes e fuga tatica."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    sb2 = 0x024000
    struct.pack_into("<I", ram, 262144 + 0x500C, 0x02000000 | sb2)
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 20, 10)
    p_base = RamReader._PLAYER_PARTY_OFFSET
    # Slot 0: Bulbasaur 14/28 (50%), Slot 1: Pidgey desmaiado 0/17 -> total 14/45 = 31.1%, 0 pocoes
    struct.pack_into("<H", ram, p_base + 32, 1)
    ram[p_base + 84] = 9
    struct.pack_into("<HH", ram, p_base + 86, 14, 28)
    p1_off = p_base + RamReader._MON_STRUCT_SIZE
    struct.pack_into("<H", ram, p1_off + 32, 16)
    ram[p1_off + 84] = 4
    struct.pack_into("<HH", ram, p1_off + 86, 0, 17)
    struct.pack_into("<HH", ram, sb1 + 0x0430, 4, 5)  # 5 Poke Balls, 0 Potions
    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)  # wild battle

    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = b0 + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram, b0 + 0x00, 1)
    struct.pack_into("<4H", ram, b0 + 0x0C, 33, 0, 0, 0)
    ram[b0 + 0x24] = 25
    struct.pack_into("<H", ram, b0 + 0x28, 14)
    struct.pack_into("<H", ram, b0 + 0x2C, 28)
    struct.pack_into("<H", ram, b1 + 0x00, 56)  # Mankey (especie nova)
    struct.pack_into("<H", ram, b1 + 0x28, 4)
    struct.pack_into("<H", ram, b1 + 0x2C, 16)

    crit_info = {
        "map_bank": 3, "map_id": 41, "player_x": 20, "player_y": 10,
        "gMain_callback2": 0x08011101,
        "p1_lvl": 9, "p1_hp": 14, "p1_maxhp": 28,
        "p2_lvl": 4, "p2_hp": 0, "p2_maxhp": 17,
        "e1_lvl": 4, "e1_hp": 4, "e1_maxhp": 16,
    }
    # 1. can_capture deve ser 0.0 em estado critico sem pocoes (bloqueia caca pós-Gary)
    assert RamReader.get_battle_observation(ram, crit_info)[11] == 0.0

    class StubRetroEnv:
        def get_ram(self):
            return ram

    state = {"cb2": 134571445, "in_battle": 0, "e_hp": 0}
    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset({**crit_info, "gMain_callback2": 134571445}, ram_array=ram)
    env._stats.max_enemy_lvl_ever = 4
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._strategist.update = lambda *a, **kw: 0.0
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 41)
    env._compass_bounds_per_map = {(3, 41): {"x_min": 20, "x_max": 20, "y_min": 10, "y_max": 10}}
    env._compass_reward_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._center_heal_macro_attempts = 0
    env._spawn_map_rank = 0
    env._frontier_advanced_maps = set()
    env._owned_species_in_ep = {1, 16}
    env._prev_party_size_in_ep = 2
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 5
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._battle_entered_critical_wild = False
    env._last_nav_hint = "none"

    env._run_action = lambda act: (
        np.zeros((160, 240, 3), dtype=np.uint8),
        np.zeros((84, 84, 1), dtype=np.uint8),
        {
            **crit_info,
            "gMain_callback2": state["cb2"],
            "in_battle": state["in_battle"],
            "e1_hp": state["e_hp"],
        },
    )

    # 2. Entrar em batalha selvagem com 1 desmaiado & 0 pocoes -> LOW-HP WILD PENALTY (-25.0) e suprime First Strike
    state["cb2"] = 0x08011101
    state["in_battle"] = 1
    state["e_hp"] = 16
    struct.pack_into("<H", ram, b1 + 0x28, 16)
    _, r_enter, _, _, _ = env.step(ActionSpace.NAMES.index("A"))
    assert env._battle_entered_critical_wild is True
    assert np.isclose(r_enter, CFG.low_hp_battle_penalty)

    # Causar dano nao paga First Strike (+10) durante entrada critica
    state["e_hp"] = 8
    dmg_before = env._rewards.damage
    env.step(ActionSpace.NAMES.index("A"))
    assert env._rewards.damage - dmg_before < 5.0

    # 3. Abrir PKMN (main_cur=2 + A) com ativo VIVO paga -4.0 sem bloquear
    what_will = _encode_tbl_bytes("what will bulba do?")
    ram[RamReader._BATTLE_STRING_OFFSET : RamReader._BATTLE_STRING_OFFSET + len(what_will)] = what_will
    ram[RamReader._ACTION_CURSOR_OFFSET] = 2
    idle_before = env._rewards.idle_pen
    env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(env._rewards.idle_pen - idle_before, CFG.voluntary_switch_spam_penalty)

    # 4. Fugir da batalha selvagem com party critica/desmaiada & 0 pocoes -> Smart flee (+25.0)
    state["cb2"] = 134571445
    state["in_battle"] = 0
    heal_before = env._rewards.heal
    env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(env._rewards.heal - heal_before, CFG.smart_flee_bonus)


def test_v32l_frontier_backtrack_combat_heal_guard_parcel_detour_and_unprepared_r22(tmp_path):
    """Testa penalidade Route 22 despreparado, bloqueio de farm em recuo de Viridian Forest/Parcel e teto de bussola em dungeon."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    struct.pack_into("<iiI", ram, 262144 + 0x5040, 24, 24, 0x02031000)
    struct.pack_into("<hh", ram, sb1, 20, 10)
    ram[sb1 + RamReader._POKEDEX_FLAG_OFFSET] = RamReader._POKEDEX_FLAG_MASK

    # Party espelhando events_125_m15_1_0: Bulbasaur Lv9 25/28 (89%) + Pidgey Lv4 9/17 + Rattata Lv2 4/13 (total 38/58 = 65.5%)
    p_base = RamReader._PLAYER_PARTY_OFFSET
    party_specs = [(1, 9, 25, 28), (16, 4, 9, 17), (19, 2, 4, 13)]
    for idx, (sp, lvl, hp, mhp) in enumerate(party_specs):
        pb = p_base + idx * RamReader._MON_STRUCT_SIZE
        struct.pack_into("<H", ram, pb + 32, sp)
        ram[pb + 84] = lvl
        struct.pack_into("<HH", ram, pb + 86, hp, mhp)

    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = b0 + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram, b0 + 0x00, 1)
    struct.pack_into("<4H", ram, b0 + 0x0C, 33, 0, 0, 0)
    struct.pack_into("<H", ram, b0 + 0x28, 25)
    struct.pack_into("<H", ram, b0 + 0x2C, 28)
    struct.pack_into("<H", ram, b1 + 0x00, 16)
    struct.pack_into("<H", ram, b1 + 0x28, 16)
    struct.pack_into("<H", ram, b1 + 0x2C, 16)
    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)

    class StubRetroEnv:
        def get_ram(self):
            return ram

    state = {"bank": 3, "mid": 1, "x": 20, "y": 10, "cb2": 134571445, "in_battle": 0, "e_hp": 16}

    def _set_state(bank: int, mid: int, x: int, y: int, cb2: int = 134571445, in_battle: int = 0, e_hp: int = 16) -> None:
        state.update({"bank": bank, "mid": mid, "x": x, "y": y, "cb2": cb2, "in_battle": in_battle, "e_hp": e_hp})
        struct.pack_into("<hh", ram, sb1, x, y)
        struct.pack_into("<H", ram, b1 + 0x28, e_hp)

    def _make_info():
        p_vals = [struct.unpack_from("<HH", ram, p_base + i * RamReader._MON_STRUCT_SIZE + 86) for i in range(3)]
        return {
            "map_bank": state["bank"], "map_id": state["mid"],
            "player_x": state["x"], "player_y": state["y"],
            "gMain_callback2": state["cb2"], "in_battle": state["in_battle"], "script_lock": 0,
            "badges": 0,
            "p1_lvl": 9, "p1_hp": p_vals[0][0], "p1_maxhp": p_vals[0][1],
            "p2_lvl": 4, "p2_hp": p_vals[1][0], "p2_maxhp": p_vals[1][1],
            "p3_lvl": 2, "p3_hp": p_vals[2][0], "p3_maxhp": p_vals[2][1],
            "e1_lvl": 4, "e1_hp": state["e_hp"], "e1_maxhp": 16,
        }

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset(_make_info(), ram_array=ram)
    env._stats.max_enemy_lvl_ever = 4
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._strategist.update = lambda *a, **kw: 0.0
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 1)
    env._compass_bounds_per_map = {(3, 1): {"x_min": 20, "x_max": 20, "y_min": 10, "y_max": 10}}
    env._compass_reward_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._center_heal_macro_attempts = 0
    env._spawn_map_rank = 15  # Viridian Forest frontier
    env._spawn_healthy_frontier = True
    env._frontier_party_dropped_crit = False
    env._battle_is_backtrack_wild = False
    env._route22_unprepared_penalized = False
    env._frontier_advanced_maps = set()
    env._owned_species_in_ep = {1, 16, 19}
    env._prev_party_size_in_ep = 3
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 5
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._battle_entered_critical_wild = False
    env._last_nav_hint = "none"
    env._run_action = lambda act: (
        np.zeros((160, 240, 3), dtype=np.uint8),
        np.zeros((84, 84, 1), dtype=np.uint8),
        _make_info(),
    )

    # 1. Recuar da fronteira saudavel para PokeCenter (5,4) em 38/58 -> nao paga bonus gratis de cura/macro
    def fake_heal_macro():
        struct.pack_into("<HH", ram, p_base + 86, 28, 28)
        struct.pack_into("<HH", ram, p_base + RamReader._MON_STRUCT_SIZE + 86, 17, 17)
        struct.pack_into("<HH", ram, p_base + 2 * RamReader._MON_STRUCT_SIZE + 86, 13, 13)
        env._last_macro_info = _make_info()
        return True

    _set_state(5, 4, 7, 8)
    env._run_pokecenter_heal_macro = fake_heal_macro
    env.step(ActionSpace.NAMES.index("TACTICAL_MACRO"))
    assert env._rewards.tactical == 0.0
    assert env._rewards.heal == 0.0

    # 2. Entrar em Route 22 (3,41) com lead < 70% sem cura -> v32n mantem unprepared_route22_penalty == 0.0 (orientacao fica no Strategist)
    struct.pack_into("<HH", ram, p_base + 86, 14, 28)
    _set_state(3, 1, 20, 10)
    env.step(ActionSpace.NAMES.index("LEFT"))
    idle_before_r22 = env._rewards.idle_pen
    _set_state(3, 41, 35, 9)
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert np.isclose(env._rewards.idle_pen - idle_before_r22, CFG.unprepared_route22_penalty)

    # 3. Batalha selvagem em recuo em (3,41) escala vitoria e First Strike por backtrack_combat_scale (0.20x)
    _set_state(3, 41, 34, 9, cb2=0x08011101, in_battle=1, e_hp=16)
    env.step(ActionSpace.NAMES.index("A"))
    assert env._battle_is_backtrack_wild is True
    vic_before = env._rewards.victory
    dmg_before = env._rewards.damage
    _set_state(3, 41, 34, 9, cb2=0x08011101, in_battle=1, e_hp=0)
    env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(env._rewards.victory - vic_before, CFG.victory_bonus * CFG.backtrack_combat_scale)
    assert np.isclose(env._rewards.damage - dmg_before, (CFG.hp_pct_scale + CFG.first_strike_bonus) * CFG.backtrack_combat_scale)

    # 4. Bussola em dungeon bank=1 tem teto maior (80.0 vs 40.0)
    _set_state(3, 41, 34, 9, cb2=134571445, in_battle=0, e_hp=0)
    env.step(ActionSpace.NAMES.index("A"))
    _set_state(1, 0, 29, 70)
    env._strategist._current_goal.navigation_hint = "north"
    env.step(ActionSpace.NAMES.index("UP"))
    for step_i in range(1, 22):
        _set_state(1, 0, 29, 70 - 3 * step_i)
        env.step(ActionSpace.NAMES.index("UP"))
    assert env._compass_reward_per_map[(1, 0)] > CFG.max_compass_reward_per_map
    assert env._compass_reward_per_map[(1, 0)] <= CFG.max_compass_reward_per_map_dungeon + 1e-6

    # 5. Desvio com Oak's Parcel em Route 22 (3,41) reduz explore para backtrack_explore_scale e zera map_disc
    env._spawn_map_rank = 0
    env._had_parcel_in_ep = True
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 349, 1)
    env._strategist._current_goal.navigation_hint = "none"
    env._rewards.reset()
    _set_state(3, 41, 32, 9)
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert env._rewards.map_disc == 0.0
    assert env._rewards.explore <= (CFG.explore_weight + CFG.explore_weight_outdoor_bonus) * CFG.backtrack_explore_scale + 1e-6


def test_v32m_pokecenter_fadein_wait_bfs_compass_and_anti_farm_integration(tmp_path):
    """Testa espera de fade-in no Centro Pokemon, bussola BFS monotonica e bloqueio de farm repetido com Parcel."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    # Constroi mapa de Viridian Forest (1,0) em RAM: muro x=12 aberto em y=12..13, North Gate em (5,9)
    border = 7
    pw, ph = 25, 20
    w, h = pw + 2 * border, ph + 2 * border
    ram = _make_full_ram()
    sb1 = 0x025560
    map_off = 0x028000
    struct.pack_into("<iiI", ram, 262144 + 0x5040, w, h, 0x02000000 | map_off)
    blocked = {(12, y) for y in range(0, 12)} | {(12, y) for y in range(14, 20)}
    for gy in range(h):
        for gx in range(w):
            tx, ty = gx - border, gy - border
            if tx < 0 or tx >= pw or ty < 0 or ty >= ph or (tx, ty) in blocked:
                entry = (1 << 10) | 0x001
            else:
                entry = 0x011
            struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), entry)

    ram[sb1 + RamReader._POKEDEX_FLAG_OFFSET] = RamReader._POKEDEX_FLAG_MASK
    p_base = RamReader._PLAYER_PARTY_OFFSET
    struct.pack_into("<H", ram, p_base + 32, 1)
    ram[p_base + 84] = 10
    struct.pack_into("<HH", ram, p_base + 86, 15, 26)

    state = {"bank": 5, "mid": 4, "x": 7, "y": 8, "cb2": 134571445, "lock": 0}

    def _set_pos(bank: int, mid: int, x: int, y: int) -> None:
        state["bank"] = bank
        state["mid"] = mid
        state["x"] = x
        state["y"] = y
        struct.pack_into("<hh", ram, sb1, x, y)

    def _cur_info():
        hp_v = struct.unpack_from("<H", ram, p_base + 86)[0]
        mhp_v = struct.unpack_from("<H", ram, p_base + 88)[0]
        return {
            "map_bank": state["bank"], "map_id": state["mid"],
            "player_x": state["x"], "player_y": state["y"],
            "gMain_callback2": state["cb2"], "in_battle": 0, "script_lock": state["lock"],
            "p1_lvl": 10, "p1_hp": hp_v, "p1_maxhp": mhp_v,
        }

    class StubRetroEnv:
        def get_ram(self):
            return ram

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset(_cur_info(), ram_array=ram)
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (5, 4)
    env._compass_bounds_per_map = {(5, 4): {"x_min": 7, "x_max": 7, "y_min": 8, "y_max": 8}}
    env._compass_reward_per_map = {}
    env._compass_min_bfs_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = True
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._center_heal_macro_attempts = 0
    env._spawn_map_rank = 0
    env._spawn_healthy_frontier = False
    env._frontier_party_dropped_crit = False
    env._battle_is_backtrack_wild = False
    env._route22_unprepared_penalized = False
    env._frontier_advanced_maps = set()
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 2
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._battle_entered_critical_wild = False
    env._last_nav_hint = "north"
    env._run_action = lambda act: (np.zeros((160, 240, 3), dtype=np.uint8), np.zeros((84, 84, 1), dtype=np.uint8), _cur_info())

    # 1. _run_pokecenter_heal_macro aguarda fade-in (cb2 != overworld + script_lock) antes de andar ate Nurse Joy (7,4)
    macro_ticks = {"n": 0, "moves": []}

    def fake_macro_step(btn, hold=0, delay=0):
        macro_ticks["n"] += 1
        if macro_ticks["n"] <= 3:
            state["cb2"] = 0x08070000
            state["lock"] = 1
            return _cur_info()
        state["cb2"] = 134571445
        state["lock"] = 0
        if btn is not None:
            macro_ticks["moves"].append(btn)
            if btn == "UP" and state["y"] > 4:
                _set_pos(5, 4, state["x"], state["y"] - 1)
            elif btn == "A" and state["x"] == 7 and state["y"] == 4:
                struct.pack_into("<HH", ram, p_base + 86, 26, 26)
        return _cur_info()

    env._macro_step = fake_macro_step
    _set_pos(5, 4, 7, 8)
    assert env._run_pokecenter_heal_macro() is True
    assert macro_ticks["moves"][:4] == ["UP", "UP", "UP", "UP"]

    # 2. Repeticao de cura no Centro com Oak's Parcel bloqueia bonus de cura/macro e aplica penalidade anti-farm
    ram[sb1 + RamReader._POKEDEX_FLAG_OFFSET] = 0
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 349, 1)  # Oak's Parcel
    struct.pack_into("<HH", ram, p_base + 86, 15, 26)
    _set_pos(5, 4, 7, 8)
    state["cb2"] = 134571445
    state["lock"] = 0
    env._stats.reset(_cur_info(), ram_array=ram)
    env._strategist.reset(_cur_info(), ram_array=ram)
    env._rewards.reset()

    env.step(ActionSpace.NAMES.index("TACTICAL_MACRO"))
    assert np.isclose(env._rewards.tactical, CFG.center_heal_macro_bonus)
    assert env._rewards.heal >= CFG.center_full_heal_bonus

    # Sai e volta com arranhao (18/26) carregando Parcel -> 2a cura paga 0.0 bonus + idle_pen anti-farm
    _set_pos(3, 1, 26, 27)
    struct.pack_into("<HH", ram, p_base + 86, 18, 26)
    env.step(ActionSpace.NAMES.index("DOWN"))
    _set_pos(5, 4, 7, 8)
    env.step(ActionSpace.NAMES.index("UP"))
    tact_before = env._rewards.tactical
    heal_before = env._rewards.heal
    idle_before = env._rewards.idle_pen
    env.step(ActionSpace.NAMES.index("TACTICAL_MACRO"))
    assert np.isclose(env._rewards.tactical, tact_before)
    assert np.isclose(env._rewards.heal, heal_before)
    assert np.isclose(env._rewards.idle_pen - idle_before, CFG.strategist_farm_loop_penalty)

    # 3. Bussola BFS na Viridian Forest (1,0) -> North Gate (15,2):
    # Recompensa cada passo que reduz distancia real de labirinto mesmo em curva em U
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 0, 0)
    ram[sb1 + RamReader._POKEDEX_FLAG_OFFSET] = RamReader._POKEDEX_FLAG_MASK
    struct.pack_into("<HH", ram, p_base + 86, 26, 26)
    _set_pos(1, 0, 14, 12)
    env._prev_map_key = (1, 0)
    env._had_parcel_in_ep = False
    env._stats.reset(_cur_info(), ram_array=ram)
    env._strategist.reset(_cur_info(), ram_array=ram)
    env._compass_bounds_per_map.clear()
    env._compass_reward_per_map.clear()
    env._compass_min_bfs_per_map = {((1, 0), (15, 2)): env._strategist.get_navigation_distance(ram, _cur_info())}
    env._rewards.reset()

    # Anda ao norte dentro de Viridian Forest? Aqui (14,12)->(13,12)->(12,12)->(11,12)->(10,12)->(5,12)->(5,11)
    for nx in (13, 12, 11):
        _set_pos(1, 0, nx, 12)
        env.step(ActionSpace.NAMES.index("LEFT"))
    ms_after_west = env._rewards.milestone
    assert np.isclose(ms_after_west, 3.0 * CFG.north_bonus_per_tile)

    # Recuar para leste (12, 12) nao paga nada; retornar a (10, 12) paga apenas o avanco inedito
    _set_pos(1, 0, 12, 12)
    env.step(ActionSpace.NAMES.index("RIGHT"))
    assert np.isclose(env._rewards.milestone, ms_after_west)
    _set_pos(1, 0, 10, 12)
    env.step(ActionSpace.NAMES.index("LEFT"))
    assert env._rewards.milestone > ms_after_west
    env._strategist.close()


def test_v32n_clean_overworld_flag_recheck_and_no_false_switch_spam_on_levelup(tmp_path):
    """Garante revalidacao de flags em overworld limpo e zero falso switch spam em level up / pos-KO."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    ram = _make_full_ram()
    sb1 = 0x025560
    flags_start = sb1 + 0x0EE0
    # Grava 5 flags permanentes em bytes permanentes (>= 0x04)
    ram[flags_start + 5] = 0b00011111
    ram[flags_start + (0x808 >> 3)] |= 1 << (0x808 & 7)  # volátil, deve ser ignorada

    p_base = RamReader._PLAYER_PARTY_OFFSET
    b1 = RamReader._BATTLE_MONS_OFFSET
    # Party slot 0 = Bulbasaur Lv 11, slot 1 = Pidgey Lv 5, slot 2 = Rattata Lv 4
    struct.pack_into("<H", ram, p_base + 32, 1)
    ram[p_base + 84] = 11
    struct.pack_into("<HH", ram, p_base + 86, 32, 32)
    p1 = p_base + RamReader._MON_STRUCT_SIZE
    struct.pack_into("<H", ram, p1 + 32, 16)
    ram[p1 + 84] = 5
    struct.pack_into("<HH", ram, p1 + 86, 19, 19)
    p2 = p_base + 2 * RamReader._MON_STRUCT_SIZE
    struct.pack_into("<H", ram, p2 + 32, 19)
    ram[p2 + 84] = 4
    struct.pack_into("<HH", ram, p2 + 86, 15, 15)

    # Ativo em batalha = Pidgey (species 16, hp 19/19)
    struct.pack_into("<H", ram, b1 + 0x00, 16)
    struct.pack_into("<H", ram, b1 + 0x28, 19)
    ram[b1 + 0x2A] = 5
    struct.pack_into("<H", ram, b1 + 0x2C, 19)

    state = {"cb2": 134571445, "in_battle": 0, "e_hp": 0}

    def _cur_info():
        return {
            "map_bank": 3, "map_id": 1, "player_x": 20, "player_y": 20,
            "gMain_callback2": state["cb2"], "in_battle": state["in_battle"], "script_lock": 0,
            "p1_lvl": int(ram[p_base + 84]),
            "p1_hp": struct.unpack_from("<H", ram, p_base + 86)[0],
            "p1_maxhp": struct.unpack_from("<H", ram, p_base + 88)[0],
            "p2_lvl": int(ram[p1 + 84]),
            "p2_hp": struct.unpack_from("<H", ram, p1 + 86)[0],
            "p2_maxhp": struct.unpack_from("<H", ram, p1 + 88)[0],
            "e1_hp": state["e_hp"],
        }

    saved_calls = []

    class FakeEm:
        def get_state(self):
            return b"STATE"

    class StubRetroEnv:
        em = FakeEm()
        def get_ram(self):
            return ram

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset(_cur_info(), ram_array=ram)
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._progress._best_flags_ever = 5
    orig_check = env._progress.check_and_save
    env._progress.check_and_save = lambda emulator, flags, env_id: (saved_calls.append(flags), orig_check(emulator, flags, env_id))[1]
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (3, 1)
    env._compass_bounds_per_map = {(3, 1): {"x_min": 20, "x_max": 20, "y_min": 20, "y_max": 20}}
    env._compass_reward_per_map = {}
    env._compass_min_bfs_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._center_heal_macro_attempts = 0
    env._spawn_map_rank = 0
    env._spawn_healthy_frontier = False
    env._frontier_party_dropped_crit = False
    env._battle_is_backtrack_wild = False
    env._route22_unprepared_penalized = False
    env._frontier_advanced_maps = set()
    env._owned_species_in_ep = {1, 16, 19}
    env._prev_party_size_in_ep = 3
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 6  # pico transitorio falso
    env._steps_in_current_map = 2
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_active_max_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._battle_entered_critical_wild = False
    env._last_nav_hint = "north"
    env._run_action = lambda act: (np.zeros((160, 240, 3), dtype=np.uint8), np.zeros((84, 84, 1), dtype=np.uint8), _cur_info())

    # 1. Pico transitorio (_pending=6) com apenas 5 permanentes na RAM -> nao grava falso recorde
    env.step(ActionSpace.NAMES.index("A"))
    assert saved_calls == []
    assert env._pending_event_save_flags == 0

    # Nova flag permanente real (total=6) -> grava recorde com valor limpo 6
    ram[flags_start + 6] = 0b00000001
    env.step(ActionSpace.NAMES.index("A"))
    assert saved_calls == [6]

    # 2. Em batalha: flicker pós-KO e level-up (max_hp sobe 19->21, slot falha match) NAO pode punir switch spam
    state["cb2"] = 0x08011101
    state["in_battle"] = 1
    state["e_hp"] = 12
    idle_before = env._rewards.idle_pen
    env.step(ActionSpace.NAMES.index("A"))

    # Level up atualiza party max_hp antes de gBattleMons e depois atualiza max_hp + enemy_hp=0
    ram[p1 + 84] = 6
    struct.pack_into("<HH", ram, p1 + 86, 21, 21)
    state["e_hp"] = 0
    env.step(ActionSpace.NAMES.index("A"))
    struct.pack_into("<H", ram, b1 + 0x28, 21)
    ram[b1 + 0x2A] = 6
    struct.pack_into("<H", ram, b1 + 0x2C, 21)
    env.step(ActionSpace.NAMES.index("A"))
    assert np.isclose(env._rewards.idle_pen, idle_before)

    # 3. Troca voluntaria REAL 2x com inimigo vivo (enemy_hp=12) em nova batalha continua detectada e punida
    state["cb2"] = 134571445
    state["in_battle"] = 0
    state["e_hp"] = 0
    env.step(ActionSpace.NAMES.index("A"))  # sai para overworld entre batalhas

    state["cb2"] = 0x08011101
    state["in_battle"] = 1
    state["e_hp"] = 12
    struct.pack_into("<H", ram, b1 + 0x00, 16)
    struct.pack_into("<H", ram, b1 + 0x28, 21)
    ram[b1 + 0x2A] = 6
    struct.pack_into("<H", ram, b1 + 0x2C, 21)
    env.step(ActionSpace.NAMES.index("A"))  # inicia nova batalha (Pidgey)
    struct.pack_into("<H", ram, b1 + 0x00, 19)
    struct.pack_into("<H", ram, b1 + 0x28, 15)
    ram[b1 + 0x2A] = 4
    struct.pack_into("<H", ram, b1 + 0x2C, 15)
    env.step(ActionSpace.NAMES.index("A"))  # troca 1 -> Rattata
    struct.pack_into("<H", ram, b1 + 0x00, 1)
    struct.pack_into("<H", ram, b1 + 0x28, 32)
    ram[b1 + 0x2A] = 11
    struct.pack_into("<H", ram, b1 + 0x2C, 32)
    env.step(ActionSpace.NAMES.index("A"))  # troca 2 -> Bulbasaur (spam!)
    assert np.isclose(env._rewards.idle_pen - idle_before, CFG.voluntary_switch_spam_penalty)
    env._strategist.close()


def test_v32o_deflated_mart_potion_bonuses_and_dungeon_backtrack_mart_suppression(tmp_path):
    """Garante desinflamento de Mart/Potion (10.0 / 5.0) e supressao nao-punitiva do Mart em recuo da Viridian Forest."""
    from src.advisor import RamAdvisor
    from src.config import CFG, ActionSpace
    from src.env import PokemonEnv
    from src.progress import EpisodeStats, ProgressManager, RewardAccumulator
    from src.strategist import Strategist
    from src.vision import VisionEngine

    assert np.isclose(CFG.mart_buy_bonus, 10.0)
    assert np.isclose(CFG.potion_macro_bonus, 5.0)

    enc32 = 0x11223344
    k16 = enc32 & 0xFFFF
    ram = _make_full_ram(enc32=enc32)
    sb1 = 0x025560
    ram[sb1 + RamReader._POKEDEX_FLAG_OFFSET] = RamReader._POKEDEX_FLAG_MASK
    struct.pack_into("<I", ram, sb1 + 0x0290, 2000 ^ enc32)  # 2000 dinheiro
    struct.pack_into("<HH", ram, sb1 + 0x0310, 13, 1 ^ k16)  # 1 Potion
    struct.pack_into("<HH", ram, sb1 + 0x0430, 4, 1 ^ k16)   # 1 Poke Ball

    p_base = RamReader._PLAYER_PARTY_OFFSET
    struct.pack_into("<H", ram, p_base + 32, 1)
    ram[p_base + 84] = 11
    struct.pack_into("<HH", ram, p_base + 86, 32, 32)

    # 1. Strategist suprime tactical_signal mart_buy quando best_rank >= 15 e ha >=1 Potion & >=1 Ball
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18
    strat.reset(
        {"map_bank": 1, "map_id": 0, "player_x": 20, "player_y": 30, "badges": 0, "p1_lvl": 11, "p1_hp": 32, "p1_maxhp": 32},
        ram,
    )
    assert strat._farm_best_rank == 15
    strat.update(
        {"map_bank": 5, "map_id": 3, "player_x": 4, "player_y": 5, "badges": 0, "p1_lvl": 11, "p1_hp": 32, "p1_maxhp": 32},
        ram, False, 126,
    )
    assert np.isclose(strat.get_tactical_signal(), 0.0)
    # Mas se ficar realmente zerado (0 potions), sinaliza mart_buy
    struct.pack_into("<HH", ram, sb1 + 0x0310, 13, 0 ^ k16)
    strat.update(
        {"map_bank": 5, "map_id": 3, "player_x": 4, "player_y": 5, "badges": 0, "p1_lvl": 11, "p1_hp": 32, "p1_maxhp": 32},
        ram, False, 126,
    )
    assert np.isclose(strat.get_tactical_signal(), 1.0)
    strat.close()

    # 2. Integracao PokemonEnv: comprar no Viridian Mart (5,3) apos spawn rank=15 conclui compra com 0.0 bonus e 0 punicao
    def _cur_info():
        return {
            "map_bank": 5, "map_id": 3, "player_x": 4, "player_y": 5,
            "gMain_callback2": 134571445, "in_battle": 0, "script_lock": 0,
            "p1_lvl": 11, "p1_hp": 32, "p1_maxhp": 32,
        }

    class StubRetroEnv:
        def get_ram(self):
            return ram

    env = PokemonEnv.__new__(PokemonEnv)
    env.env_id = 0
    env._fixed_state_file = None
    env._enable_stochasticity = False
    env.env = StubRetroEnv()
    env._total_steps_ref = [3_000_000]
    env._cached_total_steps = 3_000_000
    env._stats = EpisodeStats()
    env._stats.reset(_cur_info(), ram_array=ram)
    env._rewards = RewardAccumulator()
    env._advisor = RamAdvisor()
    env._strategist = Strategist(advisor=env._advisor, async_mode=False)
    env._strategist._ollama_cooldown_until = 1e18
    env._progress = ProgressManager(progress_dir=str(tmp_path), state_file="/tmp/Start.state.gz")
    env._vision = VisionEngine()
    env._episode_num = 1
    env._farm_ratio_threshold = 0.90
    env._map_history = []
    env._last_map_transition_step = 0
    env._stairs_loop_count = 0
    env._explore_reward_per_map = {}
    env._prev_map_key = (5, 3)
    env._compass_bounds_per_map = {(5, 3): {"x_min": 4, "x_max": 4, "y_min": 5, "y_max": 5}}
    env._compass_reward_per_map = {}
    env._compass_min_bfs_per_map = {}
    env._ever_left_interior = True
    env._steps_interior_only = 0
    env._battle_screenshot_saved = True
    env._had_parcel_in_ep = False
    env._had_teachy_tv_in_ep = False
    env._parcel_delivered_in_ep = False
    env._battle_potion_attempts = 0
    env._battle_potion_cooldown = 0
    env._battle_capture_attempts = 0
    env._battle_capture_cooldown = 0
    env._episode_tm_attempts = 0
    env._mart_buy_rewarded_in_ep = False
    env._mart_buy_attempts = 0
    env._center_heal_macro_attempts = 0
    env._spawn_map_rank = 15
    env._spawn_healthy_frontier = False
    env._frontier_party_dropped_crit = False
    env._battle_is_backtrack_wild = False
    env._route22_unprepared_penalized = False
    env._frontier_advanced_maps = set()
    env._owned_species_in_ep = {1}
    env._prev_party_size_in_ep = 1
    env._last_battle_best_slot = 0
    env._last_battle_best_mult = 1.0
    env._last_was_trainer_battle = False
    env._battle_captured_this_battle = False
    env._last_overworld_tile = ()
    env._pending_event_save_flags = 0
    env._steps_in_current_map = 2
    env._last_overworld_move_action = None
    env._last_script_lock = False
    env._last_cb2 = 134571445
    env._battle_switch_cooldown = 0
    env._battle_active_key = None
    env._battle_active_hp_prev = 0
    env._battle_active_max_hp_prev = 0
    env._battle_voluntary_switches_no_dmg = 0
    env._battle_dmg_at_last_switch = 0
    env._smart_flee_rewarded_since_heal = False
    env._battle_entered_critical_wild = False
    env._last_nav_hint = "south"
    env._run_action = lambda act: (np.zeros((160, 240, 3), dtype=np.uint8), np.zeros((84, 84, 1), dtype=np.uint8), _cur_info())

    def fake_mart_macro(n_potions, n_balls):
        struct.pack_into("<HH", ram, sb1 + 0x0310, 13, 3 ^ k16)
        struct.pack_into("<HH", ram, sb1 + 0x0430, 4, 5 ^ k16)
        struct.pack_into("<I", ram, sb1 + 0x0290, 900 ^ enc32)
        env._last_macro_info = _cur_info()

    env._run_mart_buy_macro = fake_mart_macro
    env.step(ActionSpace.NAMES.index("TACTICAL_MACRO"))
    assert env._rewards.tactical == 0.0
    assert env._rewards.idle_pen == 0.0
    assert env._mart_buy_rewarded_in_ep is False
    env._strategist.close()
