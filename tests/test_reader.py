import struct
import numpy as np

from src.reader import RamReader


def _make_ram(
    sb1_offset: int = 0x025000,
    map_width: int = 24,
    map_height: int = 24,
    map_offset: int = 0x031000,
) -> bytearray:
    ram = bytearray(262144 + 0x6000)
    if sb1_offset:
        struct.pack_into("<I", ram, 262144 + 0x5008, 0x02000000 | sb1_offset)
    if map_offset:
        struct.pack_into("<iiI", ram, 262144 + 0x5040, map_width, map_height, 0x02000000 | map_offset)
    return ram


def test_saveblock1_and_event_flags():
    ram = _make_ram(sb1_offset=0x025000)
    assert RamReader.get_saveblock1_ptr(ram) == 0x025000

    # Escreve bits em event flags permanentes (offset 0x0EE0 dentro do SaveBlock1; bytes 0..3 são voláteis)
    flags_start = 0x025000 + 0x0EE0
    ram[flags_start + 5] = 0b10101100  # 4 bits permanentes
    ram[flags_start + 10] = 0b11111111  # 8 bits permanentes
    assert RamReader.event_flags_sum(ram) == 12

    # Key items (Oak's Parcel = 349, qty = 1)
    key_items_start = 0x025000 + 0x03B8
    struct.pack_into("<HH", ram, key_items_start, 349, 1)
    assert RamReader.get_key_items(ram) == [349]
    assert RamReader.has_oaks_parcel(ram) is True

    # Potions (item_id = 13) e TMs (não vazias)
    items_start = 0x025000 + 0x02B8
    struct.pack_into("<HH", ram, items_start, 13, 3)
    assert RamReader.get_potions_count(ram) == 3

    tms_start = 0x025000 + 0x040C
    struct.pack_into("<HH", ram, tms_start, 289, 2)
    assert RamReader.get_tms_count(ram) == 2

    # P1 status (offset 0x0294 + 80)
    assert RamReader.get_p1_status(ram) == 0
    struct.pack_into("<I", ram, 0x025000 + 0x0294 + 80, 0x08)  # Poison
    assert RamReader.get_p1_status(ram) == 1


def test_collision_grid_all_tile_types_and_object_events():
    w, h = 24, 24
    map_off = 0x031000
    sb1_off = 0x025000
    ram = _make_ram(sb1_offset=sb1_off, map_width=w, map_height=h, map_offset=map_off)

    # Player no SaveBlock1 em (px=5, py=5)
    px, py = 5, 5
    struct.pack_into("<hh", ram, sb1_off, px, py)

    # Preenche todo o mapa com walkable (collision=0, id=0x001)
    for gy in range(h):
        for gx in range(w):
            struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), 0x0001)

    def set_tile(tx: int, ty: int, raw_entry: int) -> None:
        gx, gy = tx + 7, ty + 7
        struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), raw_entry)

    # Parede com collision=1 ao norte (5, 4) -> TILE_BLOCKED (0)
    set_tile(5, 4, (1 << 10) | 0x001)
    # Borda do mapa 0x03FF a oeste (4, 5) -> TILE_BLOCKED (0)
    set_tile(4, 5, 0x03FF)
    # Mato/encontro a leste (6, 5) -> TILE_GRASS (2)
    set_tile(6, 5, 0x000D)
    # Warp / porta ao sul (5, 6) e porta solida de PokeCenter (4, 6) -> TILE_WARP (3)
    set_tile(5, 6, 0x0013)
    set_tile(4, 6, (1 << 10) | 0x062)
    # Arvore solida (collision=1, metatile 0x01C) a noroeste (4, 4) -> TILE_BLOCKED (0)
    set_tile(4, 4, (1 << 10) | 0x01C)

    # Slot 0: jogador com bit 16 isPlayer (0x10000) — NÃO pode aparecer como NPC no centro!
    struct.pack_into("<I", ram, 0x36E38, 0x00018001)
    struct.pack_into("<hh", ram, 0x36E38 + 16, px + 7, py + 7)

    # Slot 1: NPC ativo visível em (6, 6) -> TILE_NPC (4)
    base1 = 0x36E38 + 36
    struct.pack_into("<I", ram, base1, 0x00000001)
    struct.pack_into("<hh", ram, base1 + 16, 6 + 7, 6 + 7)

    # Slot 2: NPC invisível (bit 13 = 0x2000) em (6, 4) -> deve permanecer TILE_WALKABLE (1)
    base2 = 0x36E38 + 2 * 36
    struct.pack_into("<I", ram, base2, 0x00002001)
    struct.pack_into("<hh", ram, base2 + 16, 6 + 7, 4 + 7)

    # Passa info com valor lixo de ponteiro (21884) como o stable-retro real faz
    grid = RamReader.get_collision_grid(ram, info={"player_x": 21884, "player_y": 21884})
    assert grid.shape == (9, 9)
    assert grid.dtype == np.uint8

    # Centro (4, 4) é o jogador em tile caminhável
    assert grid[4, 4] == RamReader.TILE_WALKABLE
    assert grid[3, 4] == RamReader.TILE_BLOCKED  # (5, 4)
    assert grid[3, 3] == RamReader.TILE_BLOCKED  # (4, 4) arvore solida nao pode virar TILE_WARP
    assert grid[4, 3] == RamReader.TILE_BLOCKED  # (4, 5)
    assert grid[4, 5] == RamReader.TILE_GRASS    # (6, 5)
    assert grid[5, 4] == RamReader.TILE_WARP     # (5, 6)
    assert grid[5, 3] == RamReader.TILE_WARP     # (4, 6)
    assert grid[5, 5] == RamReader.TILE_NPC      # (6, 6)
    assert grid[3, 5] == RamReader.TILE_WALKABLE # (6, 4) invisível ignorado

    norm = RamReader.get_collision_grid_normalized(ram, info={"player_x": 21884, "player_y": 21884})
    assert norm.dtype == np.float32
    assert np.isclose(norm[5, 5], 1.0)
    assert np.isclose(norm[5, 4], 0.75)
    assert np.isclose(norm[4, 5], 0.50)
    assert np.isclose(norm[4, 4], 0.25)
    assert np.isclose(norm[3, 4], 0.0)


def test_collision_grid_out_of_bounds_and_null_safety():
    assert np.all(RamReader.get_collision_grid(None) == 0)

    ram = _make_ram(sb1_offset=0, map_width=10, map_height=10, map_offset=0x031000)
    # Sem SaveBlock1, fallback usa info válido; posição (0, 0) em mapa 10x10 deixa parte sul/leste fora do mapa
    for i in range(10 * 10):
        struct.pack_into("<H", ram, 0x031000 + 2 * i, 0x0001)

    grid = RamReader.get_collision_grid(ram, info={"player_x": 0, "player_y": 0})
    # Para px=0, py=0: gx = 0 + 7 + dx >= 10 quando dx >= 3 (colunas 7,8 e linhas 7,8 ficam fora do mapa)
    assert np.all(grid[7:, :] == RamReader.TILE_BLOCKED)
    assert np.all(grid[:, 7:] == RamReader.TILE_BLOCKED)
    assert grid[4, 4] == RamReader.TILE_WALKABLE


def test_enrich_info_from_ram_party_enemy_coords_and_badges():
    sb1_off = 0x026000
    ram = _make_ram(sb1_offset=sb1_off)

    # Coordenadas reais no SaveBlock1: (12, 9)
    struct.pack_into("<hh", ram, sb1_off, 12, 9)

    # 3 insígnias ligadas no byte 0x0FE4 do SaveBlock1
    ram[sb1_off + RamReader._BADGES_FLAG_OFFSET] = 0b00000111

    # gPlayerParty slot 1 (0x24284): lvl=16, hp=35, maxhp=44, status=0x08 (Poison)
    p1 = RamReader._PLAYER_PARTY_OFFSET
    ram[p1 + 84] = 16
    struct.pack_into("<I", ram, p1 + 80, 0x08)
    struct.pack_into("<HH", ram, p1 + 86, 35, 44)

    # gEnemyParty slot 1 (0x2402C): lvl=14, hp=18, maxhp=36
    e1 = RamReader._ENEMY_PARTY_OFFSET
    ram[e1 + 84] = 14
    struct.pack_into("<HH", ram, e1 + 86, 18, 36)

    # Simula info corrompido pelo stable-retro data.json
    info = {
        "player_x": 21884,
        "player_y": 21884,
        "p1_lvl": 16,
        "p1_hp": 14,
        "p1_maxhp": 0,
        "e1_lvl": 4,
        "e1_hp": 27920,
    }

    enriched = RamReader.enrich_info_from_ram(info, ram)
    assert enriched["player_x"] == 12
    assert enriched["player_y"] == 9
    assert RamReader.party_level(enriched) == 16
    assert RamReader.party_hp(enriched) == 35
    assert RamReader.party_max_hp(enriched) == 44
    assert RamReader.party_size(enriched) == 1
    assert RamReader.enemy_hp(enriched) == 18
    assert RamReader.max_enemy_level(enriched) == 14
    assert RamReader.badges(enriched) == 3
    assert RamReader.get_p1_status(ram) == 1


def test_battle_callback_and_encrypted_bag_pockets():
    assert RamReader.is_in_battle({"gMain_callback2": 0x080565B5}) is False
    assert RamReader.is_in_battle({"gMain_callback2": 0x08010509}) is True
    assert RamReader.is_in_battle({"gMain_callback2": 0x08011101}) is True

    sb1_off = 0x02557C
    sb2_off = 0x0245D8
    enc_key = 0x5250
    ram = _make_ram(sb1_offset=sb1_off)
    struct.pack_into("<I", ram, 262144 + 0x500C, 0x02000000 | sb2_off)
    struct.pack_into("<I", ram, sb2_off + 0x0F20, enc_key)

    assert RamReader.get_saveblock2_ptr(ram) == sb2_off
    assert RamReader.get_encryption_key(ram) == enc_key

    # bagPocket_Items em 0x0310: 1 Potion (13) e 2 Super Potions (14) XORadas com enc_key
    struct.pack_into("<HH", ram, sb1_off + 0x0310, 13, 1 ^ enc_key)
    struct.pack_into("<HH", ram, sb1_off + 0x0310 + 4, 14, 2 ^ enc_key)
    assert RamReader.get_potions_count(ram) == 3

    # bagPocket_TMHM em 0x0464: 1 TM (289) XORado com enc_key
    struct.pack_into("<HH", ram, sb1_off + 0x0464, 289, 1 ^ enc_key)
    assert RamReader.get_tms_count(ram) == 1


def test_has_pokedex_flag_bit():
    sb1_off = 0x025000
    ram = _make_ram(sb1_offset=sb1_off)
    assert RamReader.has_pokedex(ram) is False

    # FLAG_SYS_POKEDEX_GET = 0x829 -> offset 0x0FE5 bit 0x02
    ram[sb1_off + RamReader._POKEDEX_FLAG_OFFSET] = RamReader._POKEDEX_FLAG_MASK
    assert RamReader.has_pokedex(ram) is True


def test_is_script_locked_iwram_addresses():
    ram = _make_ram(sb1_offset=0x025000)
    assert RamReader.is_script_locked(ram) is False
    info_clean = RamReader.enrich_info_from_ram({}, ram)
    assert info_clean["script_lock"] == 0

    ram[262144 + 0x0F9C] = 1
    assert RamReader.is_script_locked(ram) is True
    info_locked = RamReader.enrich_info_from_ram({}, ram)
    assert info_locked["script_lock"] == 1

    ram[262144 + 0x0F9C] = 0
    ram[262144 + 0x0EB0] = 3
    assert RamReader.is_script_locked(ram) is True
    assert RamReader.enrich_info_from_ram({}, ram)["script_lock"] == 1


def test_solid_doors_scripted_tutorial_and_teachy_tv():
    w, h = 24, 24
    map_off = 0x031000
    sb1_off = 0x025000
    ram = _make_ram(sb1_offset=sb1_off, map_width=w, map_height=h, map_offset=map_off)
    struct.pack_into("<hh", ram, sb1_off, 5, 5)
    for gy in range(h):
        for gx in range(w):
            struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), 0x0001)

    def set_tile(tx: int, ty: int, raw_entry: int) -> None:
        gx, gy = tx + 7, ty + 7
        struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), raw_entry)

    set_tile(4, 5, 0x0007)                 # Escada do quarto (walkable warp)
    set_tile(6, 5, 0x0291)                 # Tapete de saida do Oak's Lab
    set_tile(5, 4, (1 << 10) | 0x2A3)      # Porta solida de casa em Pallet
    set_tile(5, 6, (1 << 10) | 0x2AC)      # Porta solida do Oak's Lab

    grid = RamReader.get_collision_grid(ram)
    assert grid[4, 3] == RamReader.TILE_WARP
    assert grid[4, 5] == RamReader.TILE_WARP
    assert grid[3, 4] == RamReader.TILE_WARP
    assert grid[5, 4] == RamReader.TILE_WARP

    assert RamReader.is_scripted_tutorial({"gMain_callback2": 0x08107F11}) is True
    assert RamReader.is_scripted_tutorial({"gMain_callback2": 0x080565B5}) is False

    assert RamReader.has_teachy_tv(ram) is False
    struct.pack_into("<HH", ram, sb1_off + 0x03B8, RamReader.ITEM_TEACHY_TV, 1)
    assert RamReader.has_teachy_tv(ram) is True

    # FLAG_HIDE_OAK_IN_HIS_LAB (0x02B) ligada -> Oak ausente; desligada ou ram None -> True
    assert RamReader.is_oak_in_lab(None) is True
    assert RamReader.is_oak_in_lab(ram) is True
    ram[sb1_off + RamReader._HIDE_OAK_LAB_FLAG_OFFSET] |= RamReader._HIDE_OAK_LAB_FLAG_MASK
    assert RamReader.is_oak_in_lab(ram) is False


def test_hm_obstacles_map_to_blocked_while_npcs_stay_tile_npc():
    w, h = 24, 24
    map_off = 0x031000
    sb1_off = 0x025000
    ram = _make_ram(sb1_offset=sb1_off, map_width=w, map_height=h, map_offset=map_off)
    struct.pack_into("<hh", ram, sb1_off, 5, 5)
    for gy in range(h):
        for gx in range(w):
            struct.pack_into("<H", ram, map_off + 2 * (gy * w + gx), 0x0001)

    # Cuttable tree (gfx=95) em (6,5), Rock Smash (gfx=96) em (4,5), Strength boulder (gfx=97) em (5,4), NPC normal (gfx=18) em (5,6)
    objs = [(1, 95, 6, 5), (2, 96, 4, 5), (3, 97, 5, 4), (4, 18, 5, 6)]
    for idx, gfx, tx, ty in objs:
        base = RamReader._OBJECT_EVENTS_OFFSET + idx * RamReader._OBJECT_EVENT_SIZE
        struct.pack_into("<I", ram, base, 0x00000001)
        ram[base + 5] = gfx
        struct.pack_into("<hh", ram, base + 16, tx + 7, ty + 7)

    npcs, hms = RamReader.get_active_objects(ram)
    assert npcs == {(5, 6)}
    assert hms == {(6, 5), (4, 5), (5, 4)}

    grid = RamReader.get_collision_grid(ram)
    assert grid[4, 5] == RamReader.TILE_BLOCKED  # Cut tree
    assert grid[4, 3] == RamReader.TILE_BLOCKED  # Rock Smash
    assert grid[3, 4] == RamReader.TILE_BLOCKED  # Strength boulder
    assert grid[5, 4] == RamReader.TILE_NPC      # NPC normal preserva TILE_NPC


def test_v32n_volatile_event_flags_excluded_and_permanent_preserved():
    ram = _make_ram(sb1_offset=0x025000)
    flags_start = 0x025000 + 0x0EE0

    # Flags volateis (0x000..0x01F, 0x3E9 no byte 0x7D, 0x808 no byte 0x101) devem ser ignoradas
    ram[flags_start + 0x00] = 0xFF
    ram[flags_start + 0x03] = 0xFF
    ram[flags_start + (0x3E9 >> 3)] |= 1 << (0x3E9 & 7)
    ram[flags_start + (0x808 >> 3)] |= 1 << (0x808 & 7)
    assert RamReader.event_flags_sum(ram) == 0

    # Flags permanentes (0x566 Bug Catcher Rick, 0x820 badge, 0x829 Pokedex) devem ser contadas
    for flag_id in (0x566, 0x820, 0x829):
        ram[flags_start + (flag_id >> 3)] |= 1 << (flag_id & 7)
    assert RamReader.event_flags_sum(ram) == 3
