from __future__ import annotations

import struct
from collections import deque
from typing import Optional

from src.reader import RamReader

SOUTH_LEDGE_METATILES: frozenset[int] = frozenset({0x086, 0x087, 0x088})

KANTO_LANDMARKS: dict[tuple[tuple[int, int], tuple[int, int]], tuple[tuple[int, int], ...]] = {
    # Pallet Town (3, 0)
    ((3, 0), (3, 19)): ((12, 0), (13, 0)),
    ((3, 0), (4, 3)): ((16, 14),),
    ((3, 0), (4, 0)): ((6, 8),),
    # Route 1 (3, 19)
    ((3, 19), (3, 1)): ((11, 0), (12, 0)),
    ((3, 19), (3, 0)): ((12, 39), (13, 39)),
    # Viridian City (3, 1)
    ((3, 1), (3, 20)): ((20, 0), (21, 0), (22, 0)),
    ((3, 1), (5, 4)): ((26, 27),),
    ((3, 1), (5, 3)): ((36, 20),),
    ((3, 1), (3, 19)): ((23, 39), (24, 39)),
    ((3, 1), (3, 41)): ((0, 17), (0, 18)),
    # Route 2 (3, 20)
    ((3, 20), (15, 0)): ((3, 51), (4, 52), (5, 52)),
    ((3, 20), (3, 2)): ((9, 0), (10, 0)),
    ((3, 20), (3, 1)): ((9, 79), (10, 79)),
    # Viridian Forest South Gate (15, 0)
    ((15, 0), (1, 0)): ((7, 1),),
    ((15, 0), (3, 20)): ((7, 10),),
    # Viridian Forest (1, 0)
    ((1, 0), (15, 2)): ((5, 9), (5, 10)),
    ((1, 0), (15, 0)): ((29, 62), (30, 62)),
    # Viridian Forest North Gate (15, 2)
    ((15, 2), (3, 20)): ((7, 1),),
    ((15, 2), (1, 0)): ((7, 10),),
    # Pewter City (3, 2)
    ((3, 2), (6, 1)): ((17, 26),),
    ((3, 2), (6, 2)): ((16, 18),),
    ((3, 2), (3, 21)): ((39, 18), (39, 19)),
    ((3, 2), (3, 20)): ((18, 39), (19, 39)),
    # Pokemon Centers & Red's House 1F
    ((5, 4), (5, 4)): ((7, 4),),
    ((5, 4), (3, 1)): ((7, 8),),
    ((6, 1), (6, 1)): ((7, 4),),
    ((6, 1), (3, 2)): ((7, 8),),
    ((4, 0), (4, 0)): ((5, 5),),
    ((4, 0), (3, 0)): ((3, 8), (4, 8)),
    ((4, 3), (4, 3)): ((6, 4),),
    ((4, 3), (3, 0)): ((5, 12), (6, 12), (7, 12)),
    ((5, 3), (3, 1)): ((3, 7), (4, 7), (5, 7)),
}

DOOR_STEP_DIRECTION: dict[tuple[tuple[int, int], tuple[int, int]], str] = {
    ((3, 0), (4, 3)): "north",
    ((3, 0), (4, 0)): "north",
    ((3, 0), (3, 19)): "north",
    ((3, 19), (3, 1)): "north",
    ((3, 19), (3, 0)): "south",
    ((3, 1), (5, 4)): "north",
    ((3, 1), (5, 3)): "north",
    ((3, 1), (3, 20)): "north",
    ((3, 1), (3, 19)): "south",
    ((3, 1), (3, 41)): "west",
    ((3, 20), (15, 0)): "north",
    ((3, 20), (3, 2)): "north",
    ((3, 20), (3, 1)): "south",
    ((15, 0), (1, 0)): "north",
    ((15, 0), (3, 20)): "south",
    ((1, 0), (15, 2)): "north",
    ((1, 0), (15, 0)): "south",
    ((15, 2), (3, 20)): "north",
    ((15, 2), (1, 0)): "south",
    ((3, 2), (6, 1)): "north",
    ((3, 2), (6, 2)): "north",
    ((3, 2), (3, 21)): "east",
    ((3, 2), (3, 20)): "south",
    ((5, 4), (5, 4)): "interact",
    ((5, 4), (3, 1)): "south",
    ((6, 1), (6, 1)): "interact",
    ((6, 1), (3, 2)): "south",
    ((4, 0), (4, 0)): "interact",
    ((4, 0), (3, 0)): "south",
    ((4, 3), (4, 3)): "interact",
    ((4, 3), (3, 0)): "south",
    ((5, 3), (3, 1)): "south",
}


def _geometric_fallback_hint(
    map_key: tuple[int, int],
    px: int,
    py: int,
    target_map_key: tuple[int, int],
    default_hint: str,
) -> str:
    if px <= 0 and py <= 0:
        return default_hint
    if (map_key, target_map_key) == ((3, 1), (3, 20)) and px >= 24 and 1 <= py < 20:
        return "west"
    if (map_key, target_map_key) == ((1, 0), (15, 2)):
        if py <= 16 and px > 10:
            return "west"
        if px <= 8 and py <= 33:
            return "north"
        if 9 <= px <= 26 and py <= 26:
            return "south"
        if 9 <= px <= 26 and 27 <= py <= 33:
            return "west"
        if px >= 27 and py < 23:
            return "south"
        if px >= 27 and 23 <= py <= 26:
            return "west"
    if (map_key, target_map_key) == ((3, 1), (5, 4)):
        if py < 25:
            return "south"
        if px > 28:
            return "west"
        if px < 24:
            return "east"
        return "north"
    if map_key in ((5, 4), (6, 1)) and target_map_key == map_key:
        if py > 4:
            return "north"
        if 1 <= px < 7:
            return "east"
        if px > 7:
            return "west"
        return "interact"
    if (map_key, target_map_key) == ((4, 3), (4, 3)):
        if py > 4:
            return "north"
        if 1 <= px < 6:
            return "east"
        if px > 6:
            return "west"
        return "interact"
    return default_hint


class KantoNavigator:
    """Navegador exato via reverse-BFS sobre a matriz de colisão da RAM do GBA."""

    MAX_CACHE_ENTRIES = 32

    def __init__(self) -> None:
        self._cache: dict[
            tuple[tuple[int, int], tuple[int, int], int, int, int],
            tuple[int, int, list[list[int]], list[list[str]]],
        ] = {}

    def _build_field(
        self,
        ram_array,
        map_key: tuple[int, int],
        target_map_key: tuple[int, int],
    ) -> Optional[tuple[int, int, list[list[int]], list[list[str]]]]:
        if ram_array is None or len(ram_array) < RamReader._BACKUP_MAP_LAYOUT_OFFSET + 12:
            return None

        width = RamReader._read_s32(ram_array, RamReader._BACKUP_MAP_LAYOUT_OFFSET)
        height = RamReader._read_s32(ram_array, RamReader._BACKUP_MAP_LAYOUT_OFFSET + 4)
        map_ptr = RamReader._read_u32(ram_array, RamReader._BACKUP_MAP_LAYOUT_OFFSET + 8)
        border = RamReader._MAP_BORDER_OFFSET
        pw = width - 2 * border
        ph = height - 2 * border
        if pw <= 0 or ph <= 0 or width > 512 or height > 512 or (map_ptr >> 24) != 0x02:
            return None

        cache_key = (map_key, target_map_key, width, height, map_ptr)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        targets = KANTO_LANDMARKS.get((map_key, target_map_key))
        if not targets:
            return None

        map_offset = map_ptr & 0x00FFFFFF
        needed_len = map_offset + 2 * (height * width)
        if len(ram_array) < needed_len:
            return None

        _, hm_obstacles = RamReader.get_active_objects(ram_array)
        is_outdoor_ledge_map = (map_key[0] == 3)
        walkable = [[False] * pw for _ in range(ph)]
        is_south_ledge = [[False] * pw for _ in range(ph)]

        for y in range(ph):
            row_off = map_offset + 2 * ((y + border) * width + border)
            for x in range(pw):
                entry = int(ram_array[row_off + 2 * x]) | (int(ram_array[row_off + 2 * x + 1]) << 8)
                metatile_id = entry & 0x03FF
                collision = (entry >> 10) & 0x03
                if collision == 0 and metatile_id != 0x03FF and (x, y) not in hm_obstacles:
                    walkable[y][x] = True
                elif is_outdoor_ledge_map and metatile_id in SOUTH_LEDGE_METATILES:
                    is_south_ledge[y][x] = True

        dist = [[-1] * pw for _ in range(ph)]
        dir_grid = [["none"] * pw for _ in range(ph)]
        queue: deque[tuple[int, int]] = deque()

        for tx, ty in targets:
            if 0 <= tx < pw and 0 <= ty < ph and walkable[ty][tx] and dist[ty][tx] == -1:
                dist[ty][tx] = 0
                dir_grid[ty][tx] = DOOR_STEP_DIRECTION.get((map_key, target_map_key), "none")
                queue.append((tx, ty))

        if not queue:
            return None

        # Para sair de (nx, ny) até (x, y), o passo é reverse_dir
        reverse_moves = (
            (0, -1, "south"),
            (0, 1, "north"),
            (-1, 0, "east"),
            (1, 0, "west"),
        )
        while queue:
            x, y = queue.popleft()
            next_d = dist[y][x] + 1
            for dx, dy, step_dir in reverse_moves:
                nx, ny = x + dx, y + dy
                if 0 <= nx < pw and 0 <= ny < ph and walkable[ny][nx] and dist[ny][nx] == -1:
                    dist[ny][nx] = next_d
                    dir_grid[ny][nx] = step_dir
                    queue.append((nx, ny))
            # Pulo unidirecional sobre barranco ao sul: (x, y-2) + south -> pula ledge em (x, y-1) e cai em (x, y)
            if y >= 2 and is_south_ledge[y - 1][x] and walkable[y - 2][x] and dist[y - 2][x] == -1:
                dist[y - 2][x] = next_d
                dir_grid[y - 2][x] = "south"
                queue.append((x, y - 2))

        if len(self._cache) >= self.MAX_CACHE_ENTRIES:
            self._cache.pop(next(iter(self._cache)))
        result = (pw, ph, dist, dir_grid)
        self._cache[cache_key] = result
        return result

    def get_direction_and_distance(
        self,
        ram_array,
        map_key: tuple[int, int],
        px: int,
        py: int,
        target_map_key: tuple[int, int],
        fallback_hint: str = "none",
    ) -> tuple[str, Optional[int]]:
        if (map_key, target_map_key) in KANTO_LANDMARKS and ram_array is not None:
            field = self._build_field(ram_array, map_key, target_map_key)
            if field is not None:
                pw, ph, dist, dir_grid = field
                if 0 <= px < pw and 0 <= py < ph:
                    d_val = dist[py][px]
                    if d_val == 0:
                        return DOOR_STEP_DIRECTION.get((map_key, target_map_key), fallback_hint), 0
                    if d_val > 0 and dir_grid[py][px] in ("north", "south", "east", "west"):
                        return dir_grid[py][px], d_val
        return _geometric_fallback_hint(map_key, px, py, target_map_key, fallback_hint), None
