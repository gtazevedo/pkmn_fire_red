import io
import json
import time
import urllib.error
import numpy as np

from src.advisor import RamAdvisor
from src.config import CFG, GOAL_SIZE
from src.strategist import StrategicGoal, Strategist
from src.vision import GameState, VisionEngine


def _encode_gen3(text: str) -> bytes:
    rev = {v: k for k, v in RamAdvisor.CHAR_MAP.items() if len(v) == 1}
    out = []
    for ch in text:
        out.append(rev.get(ch, 0x00))
    out.append(0xFF)
    return bytes(out)


def _ram_with_dialogue(text: str) -> np.ndarray:
    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    encoded = _encode_gen3(text)
    ram[138520 : 138520 + len(encoded)] = list(encoded)
    return ram


def test_advisor_decode_and_repeat_micro_penalty():
    advisor = RamAdvisor()
    ram = _ram_with_dialogue("PALLET TOWN")

    # Primeira leitura do diálogo -> sem penalidade de repetição
    r1 = advisor.update(in_battle=False, script_lock=True, action_idx=0, ram_array=ram)
    assert advisor.last_decoded_text == "pallet town"
    assert advisor.repeat_penalties == 0
    assert r1 == 0.0

    # Mesmo frame enquanto ainda está no diálogo -> não penaliza de novo
    r_same = advisor.update(in_battle=False, script_lock=True, action_idx=0, ram_array=ram)
    assert advisor.repeat_penalties == 0
    assert r_same == 0.0

    # Sai do diálogo e interage novamente com a mesma placa -> -0.001
    advisor.update(in_battle=False, script_lock=False, action_idx=0, ram_array=ram)
    r_repeat = advisor.update(in_battle=False, script_lock=True, action_idx=0, ram_array=ram)
    assert advisor.repeat_penalties == 1
    assert np.isclose(r_repeat, CFG.dialog_repeat_penalty)
    assert advisor.stats_dict()["advisor/repeat_penalties"] == 1

    advisor.reset()
    assert advisor.repeat_penalties == 0
    assert advisor.seen_dialogues == set()


def test_strategic_goal_embedding_and_parse():
    raw = 'Here is the plan:\n```json\n{"sub_goal": "Challenge Brock", "target_map_bank": 4, "target_map_id": 14, "priority": "battle_gym", "navigation_hint": "north"}\n```'
    goal = Strategist.parse_llm_response(raw)
    assert goal is not None
    assert goal.sub_goal == "Challenge Brock"
    assert goal.target_map_bank == 4
    assert goal.target_map_id == 14
    assert goal.priority == "battle_gym"
    assert goal.navigation_hint == "north"

    emb = goal.to_embedding()
    assert emb.shape == (GOAL_SIZE,)
    assert emb.dtype == np.float32
    assert np.allclose(emb[:4], [0.0, 0.0, 1.0, 0.0])  # battle_gym
    assert np.isclose(emb[4], 14.0 / 255.0)
    assert np.isclose(emb[5], 1.0 / 5.0)  # north


def test_strategist_ollama_integration_with_advisor(monkeypatch):
    advisor = RamAdvisor()
    ram = _ram_with_dialogue("OAK! Choose a POKeMON!")
    advisor.update(in_battle=False, script_lock=True, action_idx=0, ram_array=ram)

    captured_requests = []

    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)

        def read(self):
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        captured_requests.append(body)
        resp_obj = {
            "response": json.dumps({
                "sub_goal": "Exit Oak Lab to Pallet Town",
                "target_map_bank": 3,
                "target_map_id": 0,
                "priority": "explore",
                "navigation_hint": "south",
            })
        }
        return FakeResp(json.dumps(resp_obj).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    strat = Strategist(advisor=advisor, model_name="qwen2.5:7b", async_mode=False)
    info_lab = {"map_bank": 4, "map_id": 2, "p1_lvl": 5, "p1_hp": 20, "p1_maxhp": 20}

    # Gatilho inicial (primeiro mapa)
    bonus = strat.update(info_lab, ram, in_battle=False, total_flags=10)
    assert bonus == 0.0
    assert strat.queries_count == 1
    assert strat.llm_success_count == 1
    assert len(captured_requests) == 1
    assert captured_requests[0]["model"] == "qwen2.5:7b"
    assert "oak! choose a pokemon!" in captured_requests[0]["prompt"]
    assert strat.current_goal.target_map_bank == 3
    assert strat.current_goal.target_map_id == 0

    # Segundo step no mesmo mapa sem evento -> não consulta LLM
    strat.update(info_lab, ram, in_battle=False, total_flags=10)
    assert strat.queries_count == 1

    # Alcançou o target_map (3, 0) -> recebe bônus de alinhamento (+3.0) e dispara novo gatilho
    info_pallet = {"map_bank": 3, "map_id": 0, "p1_lvl": 5, "p1_hp": 20, "p1_maxhp": 20}
    bonus_align = strat.update(info_pallet, ram, in_battle=False, total_flags=10)
    assert np.isclose(bonus_align, CFG.strategist_goal_bonus)
    assert strat.goal_alignments == 1
    assert strat.queries_count == 2

    # Gatilho por estagnação (500 steps no mesmo mapa)
    for _ in range(CFG.strategist_stagnation_steps):
        strat.update(info_pallet, ram, in_battle=False, total_flags=10)
    assert strat.queries_count == 3

    # Gatilho por nova Event Flag e mudança de batalha
    strat.update(info_pallet, ram, in_battle=False, total_flags=11)
    assert strat.queries_count == 4
    strat.update(info_pallet, ram, in_battle=True, total_flags=11)
    assert strat.queries_count == 5


def test_strategist_async_non_blocking_and_offline_fallback(monkeypatch):
    def slow_urlopen(req, timeout=None):
        time.sleep(0.15)
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", slow_urlopen)

    strat = Strategist(advisor=RamAdvisor(), async_mode=True)
    info = {"map_bank": 3, "map_id": 0, "p1_lvl": 5, "p1_hp": 4, "p1_maxhp": 20}

    t0 = time.monotonic()
    strat.update(info, ram_array=None, in_battle=False, total_flags=0)
    elapsed = time.monotonic() - t0

    # Loop principal nunca deve bloquear aguardando Ollama
    assert elapsed < 0.05
    # Heurística imediata detecta HP < 30% -> prioridade heal
    assert strat.current_goal.priority == "heal"

    # Aguarda future terminar e limpa executor
    if strat._pending_future is not None:
        strat._pending_future.result(timeout=2.0)
    assert strat._ollama_cooldown_until > 0.0
    strat.close()


def test_strategist_oaks_parcel_chain_and_viridian_mart():
    import struct

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)

    # Sem inicial em Pallet Town (3, 0) -> deve mirar Lab do Prof. Oak (4, 3)
    ctx_no_starter = strat.build_context(
        {"map_bank": 3, "map_id": 0, "p1_lvl": 0}, None, in_battle=False, total_flags=113
    )
    g_lab = strat._heuristic_goal(ctx_no_starter)
    assert (g_lab.target_map_bank, g_lab.target_map_id) == (4, 3)

    # Em Viridian City (3, 1) antes de pegar Oak's Parcel -> deve apontar Viridian Poke Mart (5, 3)
    ctx_viridian = strat.build_context(
        {"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24},
        None,
        in_battle=False,
        total_flags=122,
    )
    g_mart = strat._heuristic_goal(ctx_viridian)
    assert (g_mart.target_map_bank, g_mart.target_map_id) == (5, 3)

    # RAM simulada com Oak's Parcel (item_id=349, qty=1 em SaveBlock1 + 0x03B8)
    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 349, 1)

    expected_chain = [
        ((5, 3), (3, 1), "south"),
        ((3, 1), (3, 19), "south"),
        ((3, 19), (3, 0), "south"),
        ((3, 0), (4, 3), "south"),
        ((4, 3), (4, 3), "interact"),
    ]
    for (cur_b, cur_id), (tgt_b, tgt_id), hint in expected_chain:
        ctx = strat.build_context(
            {"map_bank": cur_b, "map_id": cur_id, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24},
            ram,
            in_battle=False,
            total_flags=122,
        )
        assert ctx["has_oaks_parcel"] is True
        g = strat._heuristic_goal(ctx)
        assert (g.target_map_bank, g.target_map_id) == (tgt_b, tgt_id)
        assert g.navigation_hint == hint

    strat.close()


def test_vision_two_line_dialogue_detection():
    vision = VisionEngine()
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    # Simula caixa de dialogo branca com ~20% de pixels de texto escuro (mean ~198)
    box = np.full((40, 224, 3), 245, dtype=np.uint8)
    box[8:16, 16:180] = 40
    box[22:30, 16:150] = 40
    frame[112:152, 8:232] = box
    assert vision.detect_state(frame) == GameState.DIALOGUE


def test_strategist_anti_echo_and_kanto_prompt_and_battle_skip(monkeypatch):
    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)

        def read(self):
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(json.loads(req.data.decode("utf-8"))["prompt"])
        return FakeResp(
            json.dumps(
                {
                    "response": json.dumps(
                        {
                            "sub_goal": "Explore Viridian",
                            "target_map_bank": 3,
                            "target_map_id": 1,
                            "priority": "explore",
                            "navigation_hint": "none",
                        }
                    )
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    info_vir = {"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 22, "p1_maxhp": 24}

    strat.update(info_vir, ram_array=None, in_battle=False, total_flags=122)
    assert len(calls) == 1
    assert "Pallet=(3,0)" in calls[0]
    assert "ViridianMart=(5,3)" in calls[0]
    assert "target_map_bank=5, target_map_id=3" in calls[0]
    # Eco preguiçoso (3,1) deve preservar alvo (5,3) e hint 'east' da heuristica
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 3)
    assert strat.current_goal.navigation_hint == "east"

    # Transicao pura de batalha no mesmo mapa usa heuristica sem chamar HTTP Ollama
    strat.update(info_vir, ram_array=None, in_battle=True, total_flags=122)
    assert strat.queries_count == 2
    assert len(calls) == 1
    assert strat.current_goal.navigation_hint == "interact"
    strat.close()


def test_advisor_anti_dialogue_freeze_and_vision_blue_text():
    advisor = RamAdvisor()
    ram1 = _ram_with_dialogue("OAK")
    ram2 = _ram_with_dialogue("You need your own POKeMON!")
    ram3 = _ram_with_dialogue("Here, choose a POKeMON!")

    # Abertura inicial da fala: sem bonus de avanco, dialogue_stuck_steps == 0
    r_open = advisor.update(in_battle=False, script_lock=True, action_idx=0, ram_array=ram1)
    assert r_open == 0.0
    assert advisor.dialogue_stuck_steps == 0

    # Avancar para segunda fala inedita com A recompensa +dialogue_advance_bonus
    r_adv = advisor.update(in_battle=False, script_lock=True, action_idx=0, ram_array=ram2)
    assert np.isclose(r_adv, CFG.dialogue_advance_bonus)
    assert advisor.dialogue_stuck_steps == 0

    # Ficar travado 24 steps apertando UP (2) nao penaliza ainda; no step 25 aplica penalidade leve
    for _ in range(CFG.dialogue_stuck_grace - 1):
        r_wait = advisor.update(in_battle=False, script_lock=True, action_idx=2, ram_array=ram2)
        assert r_wait == 0.0
    r_stuck = advisor.update(in_battle=False, script_lock=True, action_idx=2, ram_array=ram2)
    assert np.isclose(r_stuck, CFG.dialogue_stuck_penalty)
    assert advisor.dialogue_stuck_steps == CFG.dialogue_stuck_grace

    # Mudar para nova fala reseta dialogue_stuck_steps
    r_next = advisor.update(in_battle=False, script_lock=True, action_idx=1, ram_array=ram3)
    assert np.isclose(r_next, CFG.dialogue_advance_bonus)
    assert advisor.dialogue_stuck_steps == 0

    # VisionEngine detecta dialogo com texto azul masculino (luminancia ~114 < 140)
    vision = VisionEngine()
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    box = np.full((40, 224, 3), 245, dtype=np.uint8)
    box[8:20, 20:190] = (60, 110, 210)
    frame[112:152, 8:232] = box
    assert vision.detect_state(frame) == GameState.DIALOGUE


def test_strategist_schema_and_3b_guardrails(monkeypatch):
    captured = []

    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)

        def read(self):
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        return FakeResp(
            json.dumps(
                {
                    "response": json.dumps(
                        {
                            "sub_goal": "none",
                            "target_map_bank": 0,
                            "target_map_id": 5,
                            "priority": "heal",
                            "navigation_hint": "east",
                        }
                    )
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    info_vir = {"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 22, "p1_maxhp": 24}
    strat.update(info_vir, ram_array=None, in_battle=False, total_flags=122)

    assert len(captured) == 1
    assert captured[0]["format"] == Strategist.OLLAMA_RESPONSE_SCHEMA
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 3)
    assert strat.current_goal.priority == "explore"
    assert strat.current_goal.sub_goal != "none"
    assert "Viridian Poke Mart" in strat.current_goal.sub_goal
    strat.close()


def test_strategist_early_game_bedroom_house_and_starter_goals():
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)

    g_bed = strat._heuristic_goal(
        strat.build_context({"map_bank": 4, "map_id": 1, "p1_lvl": 0}, None, False, 0)
    )
    assert (g_bed.target_map_bank, g_bed.target_map_id) == (4, 0)
    assert g_bed.navigation_hint == "east"

    g_house = strat._heuristic_goal(
        strat.build_context({"map_bank": 4, "map_id": 0, "p1_lvl": 0}, None, False, 0)
    )
    assert (g_house.target_map_bank, g_house.target_map_id) == (3, 0)
    assert g_house.navigation_hint == "south"

    g_pallet_no_starter = strat._heuristic_goal(
        strat.build_context({"map_bank": 3, "map_id": 0, "p1_lvl": 0}, None, False, 113)
    )
    assert (g_pallet_no_starter.target_map_bank, g_pallet_no_starter.target_map_id) == (4, 3)
    assert g_pallet_no_starter.navigation_hint == "north"

    g_lab_no_starter = strat._heuristic_goal(
        strat.build_context({"map_bank": 4, "map_id": 3, "p1_lvl": 0}, None, False, 114)
    )
    assert (g_lab_no_starter.target_map_bank, g_lab_no_starter.target_map_id) == (4, 3)
    assert g_lab_no_starter.navigation_hint == "interact"

    g_lab_with_starter = strat._heuristic_goal(
        strat.build_context(
            {"map_bank": 4, "map_id": 3, "p1_lvl": 5, "p1_hp": 20, "p1_maxhp": 20},
            None,
            False,
            116,
        )
    )
    assert (g_lab_with_starter.target_map_bank, g_lab_with_starter.target_map_id) == (3, 0)
    assert g_lab_with_starter.navigation_hint == "south"
    strat.close()


def test_strategist_viridian_routes_north_after_pokedex():
    import struct

    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    # Marca FLAG_SYS_POKEDEX_GET (0x829 -> byte 0x0FE5 bit 0x02)
    ram[sb1 + 0x0FE5] = 0x02

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    ctx = strat.build_context(
        {"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 22, "p1_maxhp": 24},
        ram,
        in_battle=False,
        total_flags=124,
    )
    assert ctx["has_pokedex"] is True
    g = strat._heuristic_goal(ctx)
    assert (g.target_map_bank, g.target_map_id) == (3, 20)
    assert g.navigation_hint == "north"
    strat.close()


def test_vision_ignores_oaks_lab_floor_false_dialogue():
    vision = VisionEngine()
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    # Simula piso claro do Lab com sombras/mobiliario (bright_ratio=0.580 < 0.65, dark_ratio=0.100, mean=197.8)
    box = np.full((40, 224, 3), 155, dtype=np.uint8)
    box[:, :130] = 240
    box[25:, 130:190] = 90
    frame[112:152, 8:232] = box
    assert vision.detect_state(frame) == GameState.OVERWORLD


def test_strategist_3b_hallucination_guardrails_viridian_exits_and_anti_bounce(monkeypatch):
    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)

        def read(self):
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    canned_responses = iter([
        {"sub_goal": "Rest at Oak Lab", "target_map_bank": 4, "target_map_id": 4, "priority": "explore", "navigation_hint": "north"},
        {"sub_goal": "Rest at Oak Lab", "target_map_bank": 3, "target_map_id": 4, "priority": "explore", "navigation_hint": "none"},
        {"sub_goal": "Explore", "target_map_bank": 3, "target_map_id": 3, "priority": "explore", "navigation_hint": "north"},
    ])

    def fake_urlopen(req, timeout=None):
        return FakeResp(json.dumps({"response": json.dumps(next(canned_responses))}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)

    # 1. Alucinacao (4,1) -> (4,4) north deve manter fallback (4,0) east
    strat.update({"map_bank": 4, "map_id": 1, "p1_lvl": 0}, None, in_battle=False, total_flags=111)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (4, 0)
    assert strat.current_goal.navigation_hint == "east"

    # 2. Alucinacao (3,1) -> (3,4) none deve manter fallback (5,3) east
    strat.update({"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 22, "p1_maxhp": 24}, None, in_battle=False, total_flags=122)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 3)
    assert strat.current_goal.navigation_hint == "east"

    # 3. Alucinacao (5,3) -> (3,3) north sem Parcel deve manter fallback (3,1) south
    strat.update({"map_bank": 5, "map_id": 3, "p1_lvl": 7, "p1_hp": 22, "p1_maxhp": 24}, None, in_battle=False, total_flags=122)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (3, 1)
    assert strat.current_goal.navigation_hint == "south"

    # Heuristica de saida para Viridian Center (5,4) e interior de Pewter (6,1)
    g_vc = strat._heuristic_goal(strat.build_context({"map_bank": 5, "map_id": 4, "p1_lvl": 7, "p1_hp": 22, "p1_maxhp": 24}, None, False, 124))
    assert (g_vc.target_map_bank, g_vc.target_map_id) == (3, 1) and g_vc.navigation_hint == "south"
    g_pew = strat._heuristic_goal(strat.build_context({"map_bank": 6, "map_id": 1, "p1_lvl": 9, "p1_hp": 26, "p1_maxhp": 26}, None, False, 124))
    assert (g_pew.target_map_bank, g_pew.target_map_id) == (3, 2) and g_pew.navigation_hint == "south"

    # Anti-bounce de border: (3,19) -> (3,1) paga 1x; voltar a (3,19) e depois (3,1) paga 0
    strat.reset({"map_bank": 3, "map_id": 19, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24}, None)
    strat._ollama_cooldown_until = 1e18
    strat.update({"map_bank": 3, "map_id": 19, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24}, None, False, 122)
    b1 = strat.update({"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24}, None, False, 122)
    assert b1 == CFG.strategist_goal_bonus
    b_back = strat.update({"map_bank": 3, "map_id": 19, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24}, None, False, 122)
    b_revisit = strat.update({"map_bank": 3, "map_id": 1, "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24}, None, False, 122)
    assert b_back == 0.0 and b_revisit == 0.0
    strat.close()


def test_route22_to_25_graph_and_context_aware_yes_no():
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)

    # Route 22 (3, 41) sem 8 insignias deve retornar a leste para Viridian City (3, 1)
    g_r22_early = strat._heuristic_goal(
        strat.build_context({"map_bank": 3, "map_id": 41, "p1_lvl": 8, "p1_hp": 20, "p1_maxhp": 26, "badges": 0}, None, False, 124)
    )
    assert (g_r22_early.target_map_bank, g_r22_early.target_map_id) == (3, 1)
    assert g_r22_early.navigation_hint == "east"

    # Route 22 (3, 41) com 8 insignias avanca a oeste para Route 23 (3, 42)
    g_r22_e4 = strat._heuristic_goal(
        strat.build_context({"map_bank": 3, "map_id": 41, "p1_lvl": 55, "p1_hp": 180, "p1_maxhp": 180, "badges": 0xFF}, None, False, 300)
    )
    assert (g_r22_e4.target_map_bank, g_r22_e4.target_map_id) == (3, 42)
    assert g_r22_e4.navigation_hint == "west"

    # Cerulean (3,3) -> Route 24 (3,43) -> Route 25 (3,44) -> Cerulean (3,3)
    g_cer = strat._heuristic_goal(
        strat.build_context({"map_bank": 3, "map_id": 3, "p1_lvl": 20, "p1_hp": 50, "p1_maxhp": 50}, None, False, 200)
    )
    assert (g_cer.target_map_bank, g_cer.target_map_id) == (3, 43)
    g_r24 = strat._heuristic_goal(
        strat.build_context({"map_bank": 3, "map_id": 43, "p1_lvl": 20, "p1_hp": 50, "p1_maxhp": 50}, None, False, 200)
    )
    assert (g_r24.target_map_bank, g_r24.target_map_id) == (3, 44)
    g_r25 = strat._heuristic_goal(
        strat.build_context({"map_bank": 3, "map_id": 44, "p1_lvl": 20, "p1_hp": 50, "p1_maxhp": 50}, None, False, 200)
    )
    assert (g_r25.target_map_bank, g_r25.target_map_id) == (3, 3)
    strat.close()

    # RamAdvisor YES/NO contextual
    adv = RamAdvisor()
    ram_starter = _ram_with_dialogue("So! You want the fire POKeMON, CHARMANDER? YES NO")
    bonus_a_starter = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.A_IDX,
        ram_array=ram_starter, party_level=0, map_key=(4, 3), party_hp_pct=1.0,
    )
    assert np.isclose(bonus_a_starter, adv.YES_NO_BONUS)
    assert np.isclose(adv.get_embedding()[1], adv.A_IDX / 5.0)

    # Nickname prompt com party_level=5 volta a recomendar B
    adv.reset()
    ram_nick = _ram_with_dialogue("Do you want to give a nickname? YES NO")
    bonus_b_nick = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.B_IDX,
        ram_array=ram_nick, party_level=5, map_key=(4, 3), party_hp_pct=1.0,
    )
    assert np.isclose(bonus_b_nick, adv.YES_NO_BONUS)
    assert np.isclose(adv.get_embedding()[1], adv.B_IDX / 5.0)

    # Nurse Joy com HP baixo (<80%) recomenda A; com HP 100% volta a recomendar B
    adv.reset()
    ram_heal = _ram_with_dialogue("Would you like to rest your tired POKeMON? YES NO")
    bonus_a_heal = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.A_IDX,
        ram_array=ram_heal, party_level=8, map_key=(5, 4), party_hp_pct=0.30,
    )
    assert np.isclose(bonus_a_heal, adv.YES_NO_BONUS)
    assert np.isclose(adv.get_embedding()[1], adv.A_IDX / 5.0)

    bonus_a_full = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.A_IDX,
        ram_array=ram_heal, party_level=8, map_key=(5, 4), party_hp_pct=1.0,
    )
    assert bonus_a_full == 0.0
    assert np.isclose(adv.get_embedding()[1], adv.B_IDX / 5.0)


def test_strategist_empty_oaks_lab_vs_oak_present():
    import struct

    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    # 0x02B ON -> Oak nao esta no Lab ainda
    ram[sb1 + 0x0EE0 + (0x02B >> 3)] = 1 << (0x02B & 7)

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18

    # Em Pallet (3,0) alvo inicial e (4,3)
    strat.reset({"map_bank": 3, "map_id": 0, "p1_lvl": 0}, ram)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (4, 3)

    # Entrar no Lab vazio (0x02B ON) nao paga alinhamento e manda sair ao sul
    b_empty = strat.update({"map_bank": 4, "map_id": 3, "p1_lvl": 0}, ram, in_battle=False, total_flags=112)
    assert b_empty == 0.0
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (3, 0)
    assert strat.current_goal.navigation_hint == "south"

    # Sair para Pallet (3,0) e entrar no Lab apos Oak aparecer (0x02B OFF) paga alinhamento e manda interagir
    strat.update({"map_bank": 3, "map_id": 0, "p1_lvl": 0}, ram, in_battle=False, total_flags=113)
    ram[sb1 + 0x0EE0 + (0x02B >> 3)] = 0
    b_real = strat.update({"map_bank": 4, "map_id": 3, "p1_lvl": 0}, ram, in_battle=False, total_flags=114)
    assert np.isclose(b_real, CFG.strategist_goal_bonus)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (4, 3)
    assert strat.current_goal.navigation_hint == "interact"
    strat.close()


def test_route2_viridian_forest_gatehouses_and_mart_yes_no():
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    for src, expected_tgt in [
        ((3, 20), (15, 0)),
        ((15, 0), (1, 0)),
        ((1, 0), (15, 2)),
        ((15, 2), (3, 20)),
    ]:
        ctx = strat.build_context({"map_bank": src[0], "map_id": src[1], "player_y": 70, "p1_lvl": 8}, None, False, 124)
        g = strat._heuristic_goal(ctx)
        assert (g.target_map_bank, g.target_map_id) == expected_tgt
        assert g.navigation_hint == "north"

    ctx_r2_n = strat.build_context({"map_bank": 3, "map_id": 20, "player_y": 20, "p1_lvl": 9}, None, False, 125)
    g_pewter = strat._heuristic_goal(ctx_r2_n)
    assert (g_pewter.target_map_bank, g_pewter.target_map_id) == (3, 2)
    strat.close()

    adv = RamAdvisor()
    ram_mart = _ram_with_dialogue("POKe BALL, and you want 1. That will be $200. Okay? YES NO")
    bonus = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.A_IDX,
        ram_array=ram_mart, party_level=8, map_key=(5, 3), party_hp_pct=1.0,
    )
    assert np.isclose(bonus, adv.YES_NO_BONUS)
    assert np.isclose(adv.get_embedding()[1], adv.A_IDX / 5.0)


def test_viridian_mart_restock_route22_underleveled_and_battle_guardrail(monkeypatch):
    import struct

    enc32 = 0x11223344
    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    sb2 = 0x024000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    struct.pack_into("<I", ram, 262144 + 0x500C, 0x02000000 | sb2)
    struct.pack_into("<I", ram, sb2 + 0x0F20, enc32)
    struct.pack_into("<I", ram, sb1 + 0x0290, 2000 ^ enc32)
    ram[sb1 + 0x0FE5] = 0x02  # Pokedex ativa

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    # Em Viridian com Pokedex, dinheiro >= 600 e 0 potions -> manda entrar no Mart (5,3)
    ctx_no_pot = strat.build_context({"map_bank": 3, "map_id": 1, "p1_lvl": 8, "p1_hp": 26, "p1_maxhp": 26}, ram, False, 124)
    g_mart = strat._heuristic_goal(ctx_no_pot)
    assert (g_mart.target_map_bank, g_mart.target_map_id) == (5, 3) and g_mart.navigation_hint == "east"

    # Apos comprar 1 Potion -> segue norte para Route 2 (3,20)
    struct.pack_into("<HH", ram, sb1 + 0x0310, 13, 1 ^ (enc32 & 0xFFFF))
    ctx_with_pot = strat.build_context({"map_bank": 3, "map_id": 1, "p1_lvl": 8, "p1_hp": 26, "p1_maxhp": 26}, ram, False, 124)
    g_r2 = strat._heuristic_goal(ctx_with_pot)
    assert (g_r2.target_map_bank, g_r2.target_map_id) == (3, 20) and g_r2.navigation_hint == "north"

    # Route 22 abaixo do nivel 12 orienta treinar e voltar a Viridian
    ctx_r22 = strat.build_context({"map_bank": 3, "map_id": 41, "p1_lvl": 8, "p1_hp": 26, "p1_maxhp": 26, "badges": 0}, ram, False, 124)
    g_r22 = strat._heuristic_goal(ctx_r22)
    assert (g_r22.target_map_bank, g_r22.target_map_id) == (3, 1)
    assert "train" in g_r22.sub_goal.lower()

    # Em batalha, "choose pokemon" da 3B é substituido pelo fallback de batalha
    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)
        def read(self):
            return self._buf.read()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=None: FakeResp(
            json.dumps({
                "response": json.dumps({
                    "sub_goal": "choose pokemon",
                    "target_map_bank": 3,
                    "target_map_id": 41,
                    "priority": "explore",
                    "navigation_hint": "interact",
                })
            }).encode("utf-8")
        ),
    )
    strat.update({"map_bank": 3, "map_id": 41, "p1_lvl": 8, "p1_hp": 20, "p1_maxhp": 26}, ram, in_battle=True, total_flags=124)
    assert strat.current_goal.sub_goal == "Win active Pokemon battle"
    strat.close()


def test_strategist_battle_tactical_orientation_modes():
    import struct
    from src.battle_data import TYPE_GRASS, TYPE_NORMAL, TYPE_FLYING, TYPE_POISON
    from src.reader import RamReader

    enc32 = 0x11223344
    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    sb2 = 0x024000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    struct.pack_into("<I", ram, 262144 + 0x500C, 0x02000000 | sb2)
    struct.pack_into("<I", ram, sb2 + 0x0F20, enc32)
    struct.pack_into("<I", ram, sb1 + 0x0290, 2000 ^ enc32)
    ram[sb1 + 0x0FE5] = 0x02  # Pokedex ativa

    # Party: slot 0 Bulbasaur (species=1, Lv7), slot 1 Rattata reserva (Lv3)
    p0 = RamReader._PLAYER_PARTY_OFFSET
    p1 = p0 + RamReader._MON_STRUCT_SIZE
    pid, otid = 0, 0x12345678
    k16 = (pid ^ otid) & 0xFFFF
    struct.pack_into("<II", ram, p0, pid, otid)
    struct.pack_into("<H", ram, p0 + 32, 1 ^ k16)
    ram[p0 + 84] = 7
    struct.pack_into("<HH", ram, p0 + 86, 20, 24)
    struct.pack_into("<II", ram, p1, pid, otid)
    struct.pack_into("<H", ram, p1 + 32, 19 ^ k16)
    ram[p1 + 84] = 3
    struct.pack_into("<HH", ram, p1 + 86, 14, 14)

    # BattleMons: active Bulbasaur vs wild Pidgey (species=16)
    b0 = RamReader._BATTLE_MONS_OFFSET
    b1 = b0 + RamReader._BATTLE_MON_SIZE
    struct.pack_into("<H", ram, b0 + 0x00, 1)
    struct.pack_into("<4H", ram, b0 + 0x0C, 33, 45, 73, 0)
    ram[b0 + 0x21], ram[b0 + 0x22] = TYPE_GRASS, TYPE_POISON
    ram[b0 + 0x24 : b0 + 0x28] = [25, 40, 10, 0]
    struct.pack_into("<H", ram, b0 + 0x28, 20)
    struct.pack_into("<H", ram, b0 + 0x2C, 24)
    struct.pack_into("<H", ram, b1 + 0x00, 16)
    ram[b1 + 0x21], ram[b1 + 0x22] = TYPE_NORMAL, TYPE_FLYING
    struct.pack_into("<H", ram, b1 + 0x28, 16)
    struct.pack_into("<H", ram, b1 + 0x2C, 16)
    struct.pack_into("<I", ram, RamReader._BATTLE_TYPE_FLAGS_OFFSET, 0x04)

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18

    # 1. Mart buy mode in Viridian Mart (5, 3) with 0 potions & money >= 300
    strat.update({"map_bank": 5, "map_id": 3, "gMain_callback2": 0x080565B5, "p1_lvl": 7, "p1_hp": 20, "p1_maxhp": 24}, ram, False, 124)
    assert np.isclose(strat.get_tactical_signal(), 1.0)
    assert "Buy Potions" in strat.current_goal.sub_goal

    # Give 2 Potions + 5 Poke Balls -> leaves mart_buy cleanly
    struct.pack_into("<HH", ram, sb1 + 0x0310, 13, 2 ^ (enc32 & 0xFFFF))
    struct.pack_into("<HH", ram, sb1 + 0x0430, 4, 5 ^ (enc32 & 0xFFFF))
    strat.update({"map_bank": 3, "map_id": 19, "gMain_callback2": 0x080565B5, "p1_lvl": 7, "p1_hp": 20, "p1_maxhp": 24}, ram, False, 124)
    assert np.isclose(strat.get_tactical_signal(), 0.0)

    # 2. Healthy fight -> phase='fight', tactical_signal=0.0
    info_bat = {"map_bank": 3, "map_id": 19, "gMain_callback2": 0x08011101, "p1_lvl": 7, "p1_hp": 20, "p1_maxhp": 24, "p2_lvl": 3, "p2_hp": 14, "p2_maxhp": 14}
    strat.update(info_bat, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 0.0)
    assert strat.current_goal.sub_goal == "Win active Pokemon battle"

    # 3. Capture new species (enemy_hp < 55%, Pidgey not owned) -> tactical_signal=1.0
    struct.pack_into("<H", ram, b1 + 0x28, 6)
    strat.update(info_bat, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 1.0)
    assert "Capture" in strat.current_goal.sub_goal or "Poke Ball" in strat.current_goal.sub_goal
    struct.pack_into("<H", ram, b1 + 0x28, 16)

    # 4. Active HP 41.7% (10/24) permanece 'fight' (0.0); abaixo de 38% (8/24 = 33.3%) com Pocao -> 'potion' (1.0)
    struct.pack_into("<HH", ram, p0 + 86, 10, 24)
    struct.pack_into("<H", ram, b0 + 0x28, 10)
    info_bat_mid = {**info_bat, "p1_hp": 10}
    strat.update(info_bat_mid, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 0.0)
    assert strat.current_goal.sub_goal == "Win active Pokemon battle"

    struct.pack_into("<HH", ram, p0 + 86, 8, 24)
    struct.pack_into("<H", ram, b0 + 0x28, 8)
    info_bat_pot = {**info_bat, "p1_hp": 8}
    strat.update(info_bat_pot, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 1.0)
    assert "Potion" in strat.current_goal.sub_goal

    # 5. Active fainted (0/24) with alive backup -> phase='switch', tactical_signal=1.0
    struct.pack_into("<HH", ram, p0 + 86, 0, 24)
    struct.pack_into("<H", ram, b0 + 0x28, 0)
    info_bat_sw = {**info_bat, "p1_hp": 0}
    strat.update(info_bat_sw, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 1.0)
    assert "Switch" in strat.current_goal.sub_goal

    # 6. Solo critical HP (<35%, 0 potions) -> phase='flee', tactical_signal=0.5
    struct.pack_into("<HH", ram, p1 + 88, 0, 0)  # no backup
    ram[p1 + 86 : p1 + 90] = [0, 0, 0, 0]
    struct.pack_into("<HH", ram, sb1 + 0x0310, 0, 0)  # 0 potions
    struct.pack_into("<HH", ram, p0 + 86, 6, 24)
    struct.pack_into("<H", ram, b0 + 0x28, 6)
    info_bat_flee = {"map_bank": 3, "map_id": 19, "gMain_callback2": 0x08011101, "p1_lvl": 7, "p1_hp": 6, "p1_maxhp": 24}
    strat.update(info_bat_flee, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 0.5)
    assert strat.current_goal.priority == "heal" and "Flee" in strat.current_goal.sub_goal

    # 7. Fainted backup + party HP < 55% + 0 potions -> tambem aciona phase='flee' (0.5)
    struct.pack_into("<HH", ram, p1 + 86, 0, 14)  # 0/14 fainted slot 1 (hp=0, maxhp=14)
    struct.pack_into("<HH", ram, p0 + 86, 15, 24)
    struct.pack_into("<H", ram, b0 + 0x28, 15)
    info_bat_fainted_flee = {
        "map_bank": 3, "map_id": 41, "gMain_callback2": 0x08011101,
        "p1_lvl": 9, "p1_hp": 15, "p1_maxhp": 24, "p2_lvl": 4, "p2_hp": 0, "p2_maxhp": 14,
    }
    strat.update(info_bat_fainted_flee, ram, True, 124)
    assert np.isclose(strat.get_tactical_signal(), 0.5)
    strat.close()


def test_strategist_pokecenter_heal_routing_and_gary_individual_level_readiness(monkeypatch):
    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)
        def read(self):
            return self._buf.read()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    # LLM mock tentando ejetar de volta para (3, 1) mesmo dentro do Centro (5, 4) com party ferida
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=None: FakeResp(
            json.dumps({
                "response": json.dumps({
                    "sub_goal": "Exit Viridian building south to Viridian City",
                    "target_map_bank": 3,
                    "target_map_id": 1,
                    "priority": "heal",
                    "navigation_hint": "south",
                })
            }).encode("utf-8")
        ),
    )

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)

    # 1. Party com 3 Pokemon todos machucados (HP ~48%) aciona needs_center_heal=True mesmo acima de 30%
    hurt3 = {
        "map_bank": 3, "map_id": 20, "player_x": 10, "player_y": 60, "badges": 0,
        "p1_lvl": 9, "p1_hp": 14, "p1_maxhp": 29,
        "p2_lvl": 4, "p2_hp": 8, "p2_maxhp": 17,
        "p3_lvl": 4, "p3_hp": 8, "p3_maxhp": 17,
    }
    ctx_r2 = strat.build_context(hurt3, None, False, 124)
    assert ctx_r2["needs_center_heal"] is True
    g_r2 = strat._heuristic_goal(ctx_r2)
    assert (g_r2.target_map_bank, g_r2.target_map_id) == (3, 1) and g_r2.priority == "heal" and g_r2.navigation_hint == "south"

    # Roteamento coerente em Route 22, Route 1 N/S e Viridian City
    g_r22_hurt = strat._heuristic_goal(strat.build_context({**hurt3, "map_id": 41}, None, False, 124))
    assert (g_r22_hurt.target_map_bank, g_r22_hurt.target_map_id) == (3, 1) and g_r22_hurt.navigation_hint == "east"
    g_r1_n = strat._heuristic_goal(strat.build_context({**hurt3, "map_id": 19, "player_y": 10}, None, False, 124))
    assert (g_r1_n.target_map_bank, g_r1_n.target_map_id) == (3, 1) and g_r1_n.navigation_hint == "north"
    g_r1_s = strat._heuristic_goal(strat.build_context({**hurt3, "map_id": 19, "player_y": 30}, None, False, 124))
    assert (g_r1_s.target_map_bank, g_r1_s.target_map_id) == (3, 0) and g_r1_s.navigation_hint == "south"
    g_vir_far_w = strat._heuristic_goal(strat.build_context({**hurt3, "map_id": 1, "player_x": 15, "player_y": 28}, None, False, 124))
    assert (g_vir_far_w.target_map_bank, g_vir_far_w.target_map_id) == (5, 4) and g_vir_far_w.navigation_hint == "east"
    g_vir_door = strat._heuristic_goal(strat.build_context({**hurt3, "map_id": 1, "player_x": 26, "player_y": 27}, None, False, 124))
    assert (g_vir_door.target_map_bank, g_vir_door.target_map_id) == (5, 4) and g_vir_door.navigation_hint == "north"

    # 2. Fluxo real de ida ao Centro (5,4): alinhamento + permanecer dentro ate curar + sair ao sul apos cura + repetivel
    strat._ollama_cooldown_until = 1e18
    strat.reset({**hurt3, "map_id": 1, "player_x": 26, "player_y": 27}, None)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 4)
    strat._ollama_cooldown_until = 0.0  # libera mock LLM ao entrar em (5,4)

    b_enter1 = strat.update({**hurt3, "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 8}, None, False, 124)
    assert b_enter1 == 0.0  # Sem bonus gratis na porta do Centro; precisa curar primeiro
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 4)
    assert strat.current_goal.navigation_hint == "north"

    # Caminha ate o balcao da Nurse Joy (y=4) -> muda para interact sem reiniciar para explore
    strat.update({**hurt3, "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 4}, None, False, 124)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 4)
    assert strat.current_goal.navigation_hint == "interact"

    # Se sair e voltar sem curar -> tambem paga 0.0
    strat.update({**hurt3, "map_bank": 3, "map_id": 1, "player_x": 26, "player_y": 27}, None, False, 124)
    b_bounce = strat.update({**hurt3, "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 8}, None, False, 124)
    assert b_bounce == 0.0

    # Apos curar 100%, Strategist vira imediatamente para sair ao sul -> (3, 1)
    healed3 = {
        "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 4, "badges": 0,
        "p1_lvl": 9, "p1_hp": 29, "p1_maxhp": 29,
        "p2_lvl": 4, "p2_hp": 17, "p2_maxhp": 17,
        "p3_lvl": 4, "p3_hp": 17, "p3_maxhp": 17,
    }
    strat.update(healed3, None, False, 124)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (3, 1)
    assert strat.current_goal.navigation_hint == "south"
    assert strat.current_goal.priority == "explore"

    # Ao retornar ferido, porta continua 0.0 e objetivo aponta para dentro de (5, 4)
    strat.update({**hurt3, "map_bank": 3, "map_id": 1, "player_x": 26, "player_y": 27}, None, False, 124)
    b_enter2 = strat.update({**hurt3, "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 8}, None, False, 124)
    assert b_enter2 == 0.0
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 4)

    # 3. Route 22 contra Rival Gary: 3 Pokemon Lv 7+3+3 (soma=13 >= 12, mas max_mon_level=7 < 11) -> manda treinar
    underleveled_sum = {
        "map_bank": 3, "map_id": 41, "player_x": 30, "player_y": 10, "badges": 0,
        "p1_lvl": 7, "p1_hp": 24, "p1_maxhp": 24,
        "p2_lvl": 3, "p2_hp": 14, "p2_maxhp": 14,
        "p3_lvl": 3, "p3_hp": 14, "p3_maxhp": 14,
    }
    g_gary_prep = strat._heuristic_goal(strat.build_context(underleveled_sum, None, False, 124))
    assert (g_gary_prep.target_map_bank, g_gary_prep.target_map_id) == (3, 1)
    assert g_gary_prep.navigation_hint == "east" and "11" in g_gary_prep.sub_goal

    # 4. RamAdvisor recomenda A para Nurse Joy se houver Pokémon desmaiado mesmo com HP total = 85%
    adv = RamAdvisor()
    ram_heal = _ram_with_dialogue("Would you like to rest your tired POKeMON? YES NO")
    bonus_fainted = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.A_IDX,
        ram_array=ram_heal, party_level=13, map_key=(5, 4), party_hp_pct=0.85, has_fainted=True,
    )
    assert np.isclose(bonus_fainted, adv.YES_NO_BONUS)
    assert np.isclose(adv.get_embedding()[1], adv.A_IDX / 5.0)
    strat.close()


def test_v32g_forest_no_false_retreat_center_x_alignment_and_anti_switch_hallucination(monkeypatch):
    import struct
    from src.reader import RamReader

    enc32 = 0x11223344
    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    sb2 = 0x024000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    struct.pack_into("<I", ram, 262144 + 0x500C, 0x02000000 | sb2)
    struct.pack_into("<I", ram, sb2 + 0x0F20, enc32)
    ram[sb1 + 0x0FE5] = 0x02  # Pokedex ativa
    struct.pack_into("<HH", ram, sb1 + 0x0310, 13, 2 ^ (enc32 & 0xFFFF))  # 2 Potions

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18

    # 1. Viridian Forest (1,0): Lead Lv9 saudavel (25/28 = 89%) + 2 reservas fracos feridos (9/17, 4/13) -> NAO recua
    forest_info = {
        "map_bank": 1, "map_id": 0, "player_x": 29, "player_y": 62, "badges": 0,
        "p1_lvl": 9, "p1_hp": 25, "p1_maxhp": 28,
        "p2_lvl": 4, "p2_hp": 9, "p2_maxhp": 17,
        "p3_lvl": 2, "p3_hp": 4, "p3_maxhp": 13,
    }
    ctx_forest = strat.build_context(forest_info, ram, in_battle=False, total_flags=125)
    assert ctx_forest["needs_center_heal"] is False
    g_forest = strat._heuristic_goal(ctx_forest)
    assert (g_forest.target_map_bank, g_forest.target_map_id) == (15, 2)
    assert g_forest.navigation_hint == "north"

    # Mas se o lead cair para HP < 38% (ou 50% sem pocoes), passa a pedir cura
    hurt_lead = {**forest_info, "p1_hp": 10}
    assert strat.build_context(hurt_lead, ram, in_battle=False, total_flags=125)["needs_center_heal"] is True

    # 2. Centro Pokemon (5,4): alinhamento horizontal ate o balcao da Nurse Joy (x=7, y=4)
    g_left = strat._heuristic_goal(strat.build_context({**hurt_lead, "map_bank": 5, "map_id": 4, "player_x": 4, "player_y": 4}, ram, False, 125))
    g_right = strat._heuristic_goal(strat.build_context({**hurt_lead, "map_bank": 5, "map_id": 4, "player_x": 10, "player_y": 4}, ram, False, 125))
    g_ctr = strat._heuristic_goal(strat.build_context({**hurt_lead, "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 4}, ram, False, 125))
    assert g_left.navigation_hint == "east"
    assert g_right.navigation_hint == "west"
    assert g_ctr.navigation_hint == "interact"

    # Viridian City (3,1) no quadrante leste superior (x>=24, y<20) desvia a oeste para subir a Rota 2
    g_vir_e = strat._heuristic_goal(strat.build_context({**forest_info, "map_bank": 3, "map_id": 1, "player_x": 32, "player_y": 15}, ram, False, 125))
    g_vir_c = strat._heuristic_goal(strat.build_context({**forest_info, "map_bank": 3, "map_id": 1, "player_x": 20, "player_y": 15}, ram, False, 125))
    assert (g_vir_e.target_map_bank, g_vir_e.target_map_id) == (3, 20) and g_vir_e.navigation_hint == "west"
    assert (g_vir_c.target_map_bank, g_vir_c.target_map_id) == (3, 20) and g_vir_c.navigation_hint == "north"

    # 3. Em batalha com 0 pocoes e ativo vivo (40% HP): LLM emitindo priority="heal", sub_goal="switch_to_backup" eh corrigido para fight
    struct.pack_into("<HH", ram, sb1 + 0x0310, 0, 0)
    b0 = RamReader._BATTLE_MONS_OFFSET
    struct.pack_into("<H", ram, b0 + 0x28, 10)
    struct.pack_into("<H", ram, b0 + 0x2C, 25)

    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)
        def read(self):
            return self._buf.read()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=None: FakeResp(
            json.dumps({
                "response": json.dumps({
                    "sub_goal": "switch_to_backup",
                    "target_map_bank": 3,
                    "target_map_id": 41,
                    "priority": "heal",
                    "navigation_hint": "interact",
                })
            }).encode("utf-8")
        ),
    )
    strat._ollama_cooldown_until = 0.0
    strat.update({"map_bank": 3, "map_id": 41, "p1_lvl": 9, "p1_hp": 10, "p1_maxhp": 25}, ram, in_battle=True, total_flags=125)
    assert strat.current_goal.priority == "explore"
    assert strat.current_goal.sub_goal == "Win active Pokemon battle"
    strat.close()


def test_v32i_pokecenter_tactical_signal_and_viridian_forest_corridor():
    from src.reader import RamReader
    import struct

    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    ram[sb1 + 0x0FE5] = 0x02  # Pokedex ativa

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18

    # 1. Centro Pokemon (5,4) com HP < 85% ou fainted >= 1 -> center_heal (tactical_signal=1.0); saudavel -> 0.0
    hurt_pc = {
        "map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 8, "gMain_callback2": 0x080565B5,
        "p1_lvl": 9, "p1_hp": 15, "p1_maxhp": 28,
        "p2_lvl": 4, "p2_hp": 17, "p2_maxhp": 17,
    }
    strat.update(hurt_pc, ram, False, 125)
    assert np.isclose(strat.get_tactical_signal(), 1.0)

    healthy_pc = {**hurt_pc, "p1_hp": 28}
    strat.update(healthy_pc, ram, False, 125)
    assert np.isclose(strat.get_tactical_signal(), 0.0)

    # 2. Viridian Forest (1,0): corredor superior (py<=16, px>10) orienta "west"; sul orienta "north"
    ctx_top = strat.build_context(
        {"map_bank": 1, "map_id": 0, "player_x": 25, "player_y": 12, "p1_lvl": 9, "p1_hp": 26, "p1_maxhp": 28},
        ram, False, 125,
    )
    g_top = strat._heuristic_goal(ctx_top)
    assert (g_top.target_map_bank, g_top.target_map_id) == (15, 2)
    assert g_top.navigation_hint == "west"

    ctx_south = strat.build_context(
        {"map_bank": 1, "map_id": 0, "player_x": 29, "player_y": 55, "p1_lvl": 9, "p1_hp": 26, "p1_maxhp": 28},
        ram, False, 125,
    )
    assert strat._heuristic_goal(ctx_south).navigation_hint == "north"
    strat.close()


def test_advisor_rejects_pokemon_nickname_prompts_in_lab_and_capture():
    adv = RamAdvisor()

    # 1. Overworld no Oak's Lab (4,3) mesmo com party_level=0: prompt de nickname exige B (rejeitar apelido)
    ram_lab_nick = _ram_with_dialogue("Do you want to give a nickname to this BULBASAUR? YES NO")
    rew_b = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.B_IDX,
        ram_array=ram_lab_nick, party_level=0, map_key=(4, 3), party_hp_pct=1.0,
    )
    assert np.isclose(rew_b, adv.YES_NO_BONUS)
    assert adv._current_situation == adv.SIT_YES_NO
    assert adv._yes_no_rec_action == adv.B_IDX

    rew_a = adv.update(
        in_battle=False, script_lock=True, action_idx=adv.A_IDX,
        ram_array=ram_lab_nick, party_level=0, map_key=(4, 3), party_hp_pct=1.0,
    )
    assert rew_a == 0.0

    # 2. Pos-captura em batalha: buffer de overworld vazio, mas gDisplayedStringBattle (0x2298C) pede nickname
    adv.reset()
    ram_bat = np.zeros(262144 + 0x6000, dtype=np.uint8)
    inv = {v: k for k, v in RamAdvisor.CHAR_MAP.items() if isinstance(k, int) and len(v) == 1}
    msg = "give a nickname to the captured pidgey?"
    encoded = [inv[ch] for ch in msg if ch in inv] + [0xFF]
    ram_bat[0x2298C : 0x2298C + len(encoded)] = encoded

    rew_cap_b = adv.update(
        in_battle=True, script_lock=False, action_idx=adv.B_IDX,
        ram_array=ram_bat, party_level=9, map_key=(3, 19), party_hp_pct=0.9,
    )
    assert adv._current_situation == adv.SIT_YES_NO
    assert adv._yes_no_rec_action == adv.B_IDX
    assert np.isclose(rew_cap_b, adv.YES_NO_BONUS)


def test_v32l_pre_gary_heal_threshold_and_llm_heal_hallucination_guard(monkeypatch):
    import struct

    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    ram[sb1 + 0x0FE5] = 0x02  # Pokedex ativa, 0 potions

    strat = Strategist(advisor=RamAdvisor(), async_mode=False)

    # 1. Viridian (3,1) com lead a 66.7% HP (16/24) ou 0 pocoes a 68% -> pede cura no Center (5,4)
    hurt_pre_gary = {
        "map_bank": 3, "map_id": 1, "player_x": 20, "player_y": 28, "badges": 0,
        "p1_lvl": 9, "p1_hp": 16, "p1_maxhp": 24,
    }
    ctx_vir = strat.build_context(hurt_pre_gary, ram, False, 125)
    assert ctx_vir["needs_center_heal"] is True
    g_vir = strat._heuristic_goal(ctx_vir)
    assert (g_vir.target_map_bank, g_vir.target_map_id) == (5, 4)

    # Com Oak's Parcel em Viridian (3,1), 0 pocoes e 62.5% HP -> mantem foco direto na entrega em Pallet Lab
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 349, 1)
    ctx_parcel = strat.build_context({**hurt_pre_gary, "p1_hp": 15}, ram, False, 121)
    assert ctx_parcel["needs_center_heal"] is False
    g_parcel = strat._heuristic_goal(ctx_parcel)
    assert (g_parcel.target_map_bank, g_parcel.target_map_id) == (3, 19)
    # So desvia para cura carregando Parcel se estiver critico (< 25% HP ou desmaiado)
    ctx_parcel_crit = strat.build_context({**hurt_pre_gary, "p1_hp": 5}, ram, False, 121)
    assert ctx_parcel_crit["needs_center_heal"] is True
    assert (strat._heuristic_goal(ctx_parcel_crit).target_map_bank, strat._heuristic_goal(ctx_parcel_crit).target_map_id) == (5, 4)
    struct.pack_into("<HH", ram, sb1 + 0x03B8, 0, 0)

    class FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)
        def read(self):
            return self._buf.read()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    # 2. Mock LLM tentando mandar de (3,1) para (3,19) com priority="heal" -> travado em (5,4) PokeCenter!
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=None: FakeResp(
            json.dumps({
                "response": json.dumps({
                    "sub_goal": "Heal injured party members",
                    "target_map_bank": 3,
                    "target_map_id": 19,
                    "priority": "heal",
                    "navigation_hint": "south",
                })
            }).encode("utf-8")
        ),
    )
    strat.reset(hurt_pre_gary, ram)
    strat._ollama_cooldown_until = 0.0
    strat.update({**hurt_pre_gary, "player_x": 26, "player_y": 27}, ram, False, 125)
    assert (strat.current_goal.target_map_bank, strat.current_goal.target_map_id) == (5, 4)
    assert strat.current_goal.priority == "heal"

    # 3. Alinhamento em rota selvagem (3,19) nunca paga bonus quando meta vigente e "heal"
    b_wild_route_heal = strat.update(
        {"map_bank": 3, "map_id": 19, "player_x": 10, "player_y": 2, "p1_lvl": 9, "p1_hp": 16, "p1_maxhp": 24},
        ram, False, 125,
    )
    assert b_wild_route_heal == 0.0

    # 4. Mock LLM alucinando "Go to Pewter Center" no quarto (4,1) com HP cheio -> limpo pelo fallback
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=None: FakeResp(
            json.dumps({
                "response": json.dumps({
                    "sub_goal": "Go to Pewter Center",
                    "target_map_bank": 4,
                    "target_map_id": 0,
                    "priority": "heal",
                    "navigation_hint": "east",
                })
            }).encode("utf-8")
        ),
    )
    healthy_room = {"map_bank": 4, "map_id": 1, "player_x": 5, "player_y": 4, "p1_lvl": 5, "p1_hp": 20, "p1_maxhp": 20}
    strat.reset(healthy_room, ram)
    strat._ollama_cooldown_until = 0.0
    strat.update({**healthy_room, "player_x": 6}, ram, False, 112)
    assert strat.current_goal.priority == "explore"
    assert "Pewter Center" not in strat.current_goal.sub_goal
    strat.close()


def _make_ram_with_map_layout(pw: int, ph: int, blocked_coords: set[tuple[int, int]], ledge_coords: set[tuple[int, int]] = ()):
    import struct

    border = 7
    w = pw + 2 * border
    h = ph + 2 * border
    ram = np.zeros(262144 + 0x6000, dtype=np.uint8)
    sb1 = 0x025000
    struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1)
    map_off = 0x026000
    struct.pack_into("<iiI", ram, 262144 + 0x5040, w, h, 0x02000000 | map_off)
    for gy in range(h):
        for gx in range(w):
            tx, ty = gx - border, gy - border
            if tx < 0 or tx >= pw or ty < 0 or ty >= ph:
                entry = (1 << 10) | 0x001
            elif (tx, ty) in ledge_coords:
                entry = (1 << 10) | 0x087
            elif (tx, ty) in blocked_coords:
                entry = (1 << 10) | 0x001
            else:
                entry = 0x011
            struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), entry)
    return ram, sb1


def test_v32m_kanto_bfs_navigation_pre_event_heal_and_anti_farm():
    import struct
    from src.kanto_maps import KantoNavigator

    # 1. Labirinto em S sintetico espelhando Viridian Forest (1,0) -> North Gate (5,9):
    # Coluna x=12 bloqueada de y=0..11 (aberta em y=12..13); corredor oeste x=5 sobe a (5,9)
    blocked_vf = {(12, y) for y in range(0, 12)} | {(12, y) for y in range(14, 20)}
    ram_vf, sb1 = _make_ram_with_map_layout(25, 20, blocked_vf)
    nav = KantoNavigator()
    # Em (13, 4) ao lado do muro x=12, oeste esta bloqueado -> BFS manda SOUTH ate a abertura em y=12
    h1, d1 = nav.get_direction_and_distance(ram_vf, (1, 0), 13, 4, (15, 2))
    assert h1 == "south" and d1 > 0
    # Na abertura (13, 12) -> BFS manda WEST para cruzar o muro em x=12
    h2, d2 = nav.get_direction_and_distance(ram_vf, (1, 0), 13, 12, (15, 2))
    assert h2 == "west" and 0 < d2 < d1
    # No corredor oeste (5, 12) -> BFS manda NORTH direto ao North Gate (5, 9)
    h3, d3 = nav.get_direction_and_distance(ram_vf, (1, 0), 5, 12, (15, 2))
    assert h3 == "north" and 0 < d3 < d2

    # 2. Pulo de barranco sul (0x087) em Rota 1 (3, 19) -> Pallet (3, 0):
    ram_r1, _ = _make_ram_with_map_layout(25, 42, blocked_coords=set(), ledge_coords={(x, 20) for x in range(25)})
    h_r1, d_r1 = nav.get_direction_and_distance(ram_r1, (3, 19), 12, 19, (3, 0))
    assert h_r1 == "south" and d_r1 is not None and d_r1 > 0

    # 3. Cura pro-ativa pre-evento em Pallet Lab (4, 3) com Pokedex, 0 pocoes, 15/24 HP (62.5% -> Mom (4,0)) e Pewter (3,2)
    ram_pre = np.zeros(262144 + 0x6000, dtype=np.uint8)
    struct.pack_into("<I", ram_pre, 262144 + 0x5008, 0x02000000 | sb1)
    ram_pre[sb1 + 0x0FE5] = 0x02  # Pokedex ativa, 0 potions
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18

    ctx_lab_124 = strat.build_context(
        {"map_bank": 4, "map_id": 3, "player_x": 6, "player_y": 5, "badges": 0, "p1_lvl": 7, "p1_hp": 15, "p1_maxhp": 24},
        ram_pre, False, 124,
    )
    assert ctx_lab_124["upcoming_major_event"] == "pallet_route1_prep"
    assert ctx_lab_124["needs_center_heal"] is True
    g_lab_heal = strat._heuristic_goal(ctx_lab_124, ram_array=ram_pre)
    assert g_lab_heal.priority == "heal" and (g_lab_heal.target_map_bank, g_lab_heal.target_map_id) == (3, 0)

    # Em Viridian (3, 1) pre-Gary com 1 Potion e 16/24 HP (66.7%) -> upcoming viridian_gary_and_forest -> PokéCenter (5,4)
    ctx_vir_pre = strat.build_context(
        {"map_bank": 3, "map_id": 1, "player_x": 20, "player_y": 28, "badges": 0, "p1_lvl": 10, "p1_hp": 16, "p1_maxhp": 24},
        ram_pre, False, 125,
    )
    assert ctx_vir_pre["upcoming_major_event"] == "viridian_gary_and_forest"
    assert ctx_vir_pre["needs_center_heal"] is True

    # 4. Detector anti-farm de cura repetida durante Oak's Parcel e arranhoes + loop de mapas + reset ao ganhar flag
    strat.reset({"map_bank": 5, "map_id": 4, "player_x": 7, "player_y": 4, "badges": 0, "p1_lvl": 7, "p1_hp": 15, "p1_maxhp": 24}, ram_pre)
    auth1, pen1 = strat.record_heal_event((5, 4), 15, 24, 24, 15 / 24, 0, has_parcel=True, has_pokedex=False, badges=0, potions=0)
    assert auth1 is True and pen1 == 0.0
    # 2a cura na mesma viagem com Parcel a 19/24 HP -> bloqueada + penalizada
    auth2, pen2 = strat.record_heal_event((5, 4), 19, 24, 24, 19 / 24, 0, has_parcel=True, has_pokedex=False, badges=0, potions=0)
    assert auth2 is False and np.isclose(pen2, CFG.strategist_farm_loop_penalty)
    assert strat.is_farming_detected is True

    # Oscilacao de mapas (5,4)->(3,1)->(3,19) repetida 2x sem progresso -> penalidade anti-farm
    strat.reset({"map_bank": 3, "map_id": 1, "player_x": 24, "player_y": 28, "badges": 0, "p1_lvl": 10, "p1_hp": 24, "p1_maxhp": 24}, ram_pre)
    seq = [(5, 4), (3, 1), (3, 19), (5, 4), (3, 1), (3, 19)]
    pens = [
        strat.update({"map_bank": b, "map_id": m, "player_x": 10, "player_y": 10, "p1_lvl": 10, "p1_hp": 24, "p1_maxhp": 24}, ram_pre, False, 125)
        for b, m in seq
    ]
    assert min(pens) <= CFG.strategist_farm_loop_penalty
    assert strat.is_farming_detected is True

    # Nova Event Flag reseta o alerta de farm
    strat.update({"map_bank": 3, "map_id": 20, "player_x": 10, "player_y": 70, "p1_lvl": 10, "p1_hp": 24, "p1_maxhp": 24}, ram_pre, False, 126)
    assert strat.is_farming_detected is False
    strat.close()


def test_v32n_oak_lab_mart_landmarks_viridian_forest_commitment_and_non_punitive_heal():
    import struct
    from src.kanto_maps import KantoNavigator

    nav = KantoNavigator()
    ram_lab, sb1 = _make_ram_with_map_layout(14, 14, blocked_coords={(6, 3)})
    # Dentro do Oak's Lab (4,3) -> Prof. Oak em (6,3), tile alvo (6,4)
    h_far, d_far = nav.get_direction_and_distance(ram_lab, (4, 3), 6, 10, (4, 3))
    assert h_far == "north" and d_far == 6
    h_oak, d_oak = nav.get_direction_and_distance(ram_lab, (4, 3), 6, 4, (4, 3))
    assert h_oak == "interact" and d_oak == 0
    # Saida do Oak's Lab (4,3) -> (3,0) e Viridian Mart (5,3) -> (3,1)
    h_exit_lab, d_exit_lab = nav.get_direction_and_distance(ram_lab, (4, 3), 6, 10, (3, 0))
    assert h_exit_lab == "south" and d_exit_lab == 2
    ram_mart, _ = _make_ram_with_map_layout(12, 9, blocked_coords=set())
    h_exit_mart, d_exit_mart = nav.get_direction_and_distance(ram_mart, (5, 3), 4, 3, (3, 1))
    assert h_exit_mart == "south" and d_exit_mart == 4

    # Compromisso em Viridian Forest (1,0): em 51% HP (42/82) mantem meta no North Gate (15,2)
    ram_vf, sb1_vf = _make_ram_with_map_layout(55, 69, blocked_coords=set())
    ram_vf[sb1_vf + 0x0FE5] = 0x02
    strat = Strategist(advisor=RamAdvisor(), async_mode=False)
    strat._ollama_cooldown_until = 1e18
    vf_info = {
        "map_bank": 1, "map_id": 0, "player_x": 20, "player_y": 30, "badges": 0,
        "p1_lvl": 11, "p1_hp": 17, "p1_maxhp": 32,
        "p2_lvl": 5, "p2_hp": 12, "p2_maxhp": 25,
        "p3_lvl": 4, "p3_hp": 13, "p3_maxhp": 25,
    }
    ctx_vf = strat.build_context(vf_info, ram_vf, False, 125)
    assert ctx_vf["needs_center_heal"] is False
    g_vf = strat._heuristic_goal(ctx_vf, ram_array=ram_vf)
    assert (g_vf.target_map_bank, g_vf.target_map_id) == (15, 2)

    # Em emergencia critica (< 25% HP) dentro de (1,0), libera cura
    vf_crit = {**vf_info, "p1_hp": 5, "p2_hp": 5, "p3_hp": 5}
    assert strat.build_context(vf_crit, ram_vf, False, 125)["needs_center_heal"] is True

    # Recuo saudavel da Viridian Forest (rank=15) ao PokéCenter (5,4) suprime bonus de cura sem punir (pen=0.0)
    strat.reset({**vf_info, "map_bank": 1, "map_id": 0}, ram_vf)
    auth_bt, pen_bt = strat.record_heal_event((5, 4), 20, 32, 32, 20 / 32, 0, has_parcel=False, has_pokedex=True, badges=0, potions=0)
    assert auth_bt is False and pen_bt == 0.0
    strat.close()
