# Sistema de Recompensas, Proteções e Currículo Dinâmico

As regras de recompensa e amostragem ficam centralizadas em [src/config.py](../src/config.py) (`CFG`), [src/progress.py](../src/progress.py) (`ProgressManager`, `EpisodeStats`, `RewardAccumulator`) e [src/env.py](../src/env.py).

---

## 1. Arquitetura de Recompensas e Anti-Reward-Hacking

Todas as parcelas são acumuladas em `RewardAccumulator` para auditoria no MLflow/TensorBoard. O princípio é **manter a exploração e o avanço na história como fontes dominantes de retorno**, neutralizando exploits encontrados em versões anteriores (placas de texto, troca de porta em loop, cura com HP cheio e fobia de batalha).

### Exploração e Navegação

| Componente | Valor / Fórmula (`CFG`) | Proteção / Regra Anti-Exploit |
| :--- | :--- | :--- |
| **Tile novo** (`explore`) | `explore_weight = 1.0` (`+0.5` se `map_bank in (1, 3)`) × `novelty_factor` | `novelty_factor = 0.50 + 0.50 / (1 + log1p(min(n_persistent, 50)))`. Dungeons (`bank == 1`) equiparados às rotas (`bank == 3`). Recuo não-cura em fronteira (`spawn_rank >= 13`, `cur_rank < spawn_rank` ou `(3, 41)`) e desvios com `Oak's Parcel` para Route 22/Route 2 reduzem exploração para `0.05x` (`backtrack_explore_scale`). Caps: `35.0` interior (`bank >= 4`) e `600.0` exterior. |
| **Novo mapa** (`map_disc`) | `new_map_bonus = 5.0` (interior) / `15.0` (`bank in (1, 3)`) / `80.0` (`frontier_advance_bonus`) | Pago após `stats.steps >= 2`. Bloqueado (`0.0`) ao recuar de fronteira (`spawn_rank >= 13` para rank menor ou Route 22) ou em desvios com `Oak's Parcel`; avanço além de `spawn_rank` recebe `+80.0`. |
| **Bússola direcional** (`milestone`) | `north_bonus_per_tile = 1.0` / tile novo no eixo (até `40.0` rotas / `80.0` dungeons `bank=1`) | Segue estritamente `strategist.current_goal.navigation_hint` (`north`, `south`, `east`, `west`), exigindo 1ª visita ao tile (`tile_visits == 1`), `not map_changed`, bounds monotônicos por mapa (nunca zerados ao alternar `nav_hint` ou cruzar bordas, absorvendo coordenadas de transição sem delta falso) e `clamp(delta, 3)`; `"interact"`/`"none"` não recompensam direção. |
| **Alinhamento Estratégico** (`strategist`) | `strategist_goal_bonus = 15.0` | Exige alcançar `(target_map_bank, target_map_id)` diferente do mapa de emissão, **não** estar em `_visited_maps_ep`, **não** pagar bônus em rotas selvagens sob meta `"heal"` nem gratuitamente na porta de Centros Pokémon `(5, 4)`/`(6, 1)`, e trava alucinações da 3B quando `needs_center_heal=True`. |

### Progresso na História e Marcos

| Componente | Valor (`CFG`) | Regra de Pagamento |
| :--- | :--- | :--- |
| **Event Flags** (`milestone`) | `+40.0` × novas flags | Pago somente se `total_flags > max_event_sum` (monotônico no episódio; `max_event_sum` é semeado pelo maior valor entre RAM e nome do `.state`). |
| **Oak's Parcel** (`milestone`) | `+150.0` (pegar) / `+300.0` (entregar) | Ao pegar no Viridian Mart (`349`), limpa `explore_reward_per_map`, `tile_visits` e bounds para incentivar a viagem de volta ao Lab `(4, 3)`. Entrega exige voltar sem a Parcel no Lab `(4, 3)`. |
| **Teachy TV** (`milestone`) | `+100.0` (`teachy_tv_bonus`) | 1× por episódio ao concluir o tutorial de captura do Old Man em Viridian (recebendo key item `366`). |
| **Insígnias** (`badge`) | `badge_weight = 100.0` / insígnia | Monotônico via `last_badges`. |

### Combate, Evolução e Cura

| Componente | Valor (`CFG`) | Regras e Guardrails |
| :--- | :--- | :--- |
| **First Strike** (`damage`) | `first_strike_bonus = 10.0` × `fatigue` | Pago 1× por batalha no primeiro dano causado ao inimigo. |
| **Efetividade de Tipo** (`damage`) | `super_effective_bonus = 3.0` × `fatigue` | Bônus adicional sempre que causar dano (`dmg_reward > 0`) usando golpe/matchup super-efetivo (`best_mult >= 2.0`). |
| **Dano proporcional** (`damage`) | `(dmg / initial_enemy_hp) * 20.0 * fatigue` | Usa `%` de HP removido (`hp_pct_scale = 20.0`), reforçando dano efetivo acima de fugas. |
| **Near-KO / Vitória** (`victory`) | `near_ko_bonus = 5.0` (`<10%` HP); `victory_bonus = 50.0` × `fatigue` | Ao vencer (`enemy_hp == 0`), ativa `post_battle_grace = 200` steps antes de encerrar por horizonte máximo, dando tempo para receber XP/level-up. |
| **Captura & Macros Táticas** (`milestone`/`tactical`) | `pokeball_throw_bonus = 5.0`, `capture_new_species_bonus = 65.0`, `mart_buy_bonus = 10.0`, `center_heal_macro_bonus = 10.0`, `forced_switch_bonus = 10.0`, `potion_macro_bonus = 5.0`, `+500.0` TM | O `Strategist` emite `tactical_signal` (`1.0` para troca/poção/captura/mart/`center_heal` em `(5, 4)`/`(6, 1)` com HP `< 85%` ou desmaiado, `0.5` para fuga crítica); `TACTICAL_MACRO` executa a macro correspondente em RAM (captura bloqueada com `0` poções e equipe crítica pós-Gary; `_run_pokecenter_heal_macro` aciona até `2x` por entrada mesmo no fade-in da porta; recuo de dungeon `rank >= 15` no Viridian Mart suprime `mart_buy_bonus` sem punição). |
| **Fuga Tática, Bloqueio em Treinador & Anti-Status/Switch Spam** (`idle_pen` / `heal`) | `flee_trainer_cursor_penalty = -1.0`; `flee_trainer_penalty = -5.0`; `status_move_spam_penalty = -1.5`; `voluntary_switch_spam_penalty = -4.0`; `unnecessary_flee_penalty = -25.0`; `smart_flee_bonus = +25.0` | Pré-step bloqueia apenas fuga ilegal em **treinadores** (`RUN` proibido); em **selvagens**, a política fica livre, pagando `-25.0` se fugir saudável (`>= 45%`), `+25.0` `smart_flee_bonus` ao fugir sem poções (`HP < 45%` ou desmaiado), penalizando `-4.0` ao abrir `PKMN` com ativo vivo ou trocar 2×+ sem dano, e liberando o currículo no Party Menu e `< 35%` HP. |
| **Fadiga de Batalhas** (`fatigue`) | Normal: `1.0 → 0.5 → 0.25 → 0.10`; rota com `max_mon_level < 14` e `badges == 0`: `1.0 (n≤4) → 0.6 (n≤6) → 0.3` (com Parcel em rota: `0.5 → 0.2 → 0.05`) | Incentiva grind até nível individual suficiente antes do Rival/Brock sem penalizar quem capturou reservas fracos. |
| **Level Up** (`levelup`) | `levelup_weight = 60.0` por nível até `level_cap` (`0.5x` se `in_battle and has_parcel`) | `level_cap = (24 + 12 * badges) + max(0, party_size - 1) * (10 + 4 * badges)` (sobre a soma de níveis da party), garantindo que capturar uma equipe completa não corte o XP de treinamento. |
| **Adversário Máximo** (`op_lvl`) | `max_op_level_reward_scale = 0.2` × `max_enemy_lvl_ever` | Incentiva enfrentar treinadores e áreas mais fortes. |
| **Cura no Centro Pokémon** (`heal`) | `heal_pct * heal_reward_scale` (`80.0`) + `center_full_heal_bonus` (`60.0` no Centro/Casa em cura total) | **Anti-farming estrito:** paga se `last_party_hp / max_hp < 0.70` (`heal_min_prior_hp_ratio`), `last_lead_hp_pct < 0.55` **ou** ao reviver Pokémon desmaiado (`cur_fainted < last_fainted_count`), exigindo ganho `>= max(3, int(0.15 * max_hp))` (ou revival) e tamanho da party inalterado. |
| **Whiteout & Grama Crítica** (`stuck` / `idle_pen`) | `whiteout_penalty = -60.0` (`terminate_on_whiteout = True`), `low_hp_battle_penalty = -25.0`, `unprepared_route22_penalty = -15.0`, `backtrack_combat_scale = 0.20` | Whiteout pesa `-60.0`; entrar em Route 22 `(3, 41)` com `badges == 0` e lead `< 70%` / `0` poções + `< 65%` / desmaiado paga `-15.0` (1× até curar `>= 85%`). Em grama selvagem sem Poções em estado crítico aplica `-25.0`, zera `First Strike` e limita combate a `0.20x`; combate selvagem em recuo de fronteira, Route 22 subnivelado ou desvio com `Oak's Parcel` também reduz para `0.20x`, e recuo trivial de fronteira saudável para `(5, 4)`/`(5, 3)` não paga bônus gratuito de cura/Mart. |

### Atualizações v32l (Pré-Gary & Anti-Recuo de Fronteira)
- **Viridian `(3, 1)` / Pewter `(3, 2)` pré-luta:** exige `lead_hp_pct >= 75%` (e `party_hp_pct >= 75%` quando `potions == 0`), além de cobrir retorno sem poções com `Oak's Parcel` em Viridian (`< 65%`), travando alucinações da LLM 3B que desviavam para rotas selvagens em vez do PokéCenter `(5, 4)`.
- **Antídoto ao farm de recuo em Viridian Forest (`events_125_m15_1_0`) e desvio de Parcel:** combate selvagem em recuo cai para `0.20x` (`backtrack_combat_scale`), exploração para `0.05x` (`backtrack_explore_scale`), avanço além da fronteira sobe para `+80.0` (`frontier_advance_bonus`), bússola em dungeon sobe para `80.0` (`max_compass_reward_per_map_dungeon`), e recuo saudável para Mart/PokéCenter em Viridian não paga bônus trivial de cura/compra.

### Atualizações v32m (Navegação RAM Reverse-BFS, Cura Pré-Evento, Anti-Farm no Strategist & Fade-in Fix)
- **Mapeamento exato via RAM (`src/kanto_maps.py`):** `KantoNavigator` calcula campo de distância *reverse-BFS* em cache diretamente sobre `gBackupMapLayout` (incluindo saltos unidirecionais de barranco `0x086–0x088` e obstáculos de HM ativos) para os marcos verificados de Kanto (`Pallet`, `Route 1`, `Viridian`, `Route 2`, `Gates`, `Viridian Forest` e `Pewter`). Tanto `Strategist.update()` quanto a bússola monotônica de `PokemonEnv` seguem a distância real do labirinto em S da Viridian Forest (e não apenas eixos simples), evitando o bolsão nordeste fechado.
- **Cura pró-ativa pré-evento & anti-farm geral no `Strategist`:** `_upcoming_major_event` orienta cura automática antes de eventos conhecidos (`Pallet -> Rota 1` em `events_124` sem Poções, `Viridian -> Gary/Forest`, `Pewter -> Brock`, `Cerulean -> Misty`, etc.). Em contrapartida, o detector anti-farm do `Strategist` monitora oscilações de mapas, curas repetidas durante `Oak's Parcel`, curas de arranhão e grind selvagem repetitivo, zerando bônus redundantes quando o farm é detectado.
- **Estabilidade do PokéCenter & Warps:** `_run_pokecenter_heal_macro` agora aguarda até `12` ticks o fade-in/callback da porta estabilizar em overworld (`cb2 == 0x080565B5`) antes de andar até `(7, 4)`, e `WARP_METATILES` inclui os tapetes de saída `0x179`/`0x2C6` para impedir checkpoints salvos sobre saídas de porta.

### Atualizações v32n (Orientação no Strategist, Recompensas/Punições Leves & Zero Falsos Positivos)
- **Event Flags permanentes + revalidação em overworld:** `RamReader.event_flags_sum()` ignora faixas voláteis (`0x000..0x01F`, `0x3E8..0x3FF`, `0x800..0x81F`, preservando `0x820+`), e `PokemonEnv` re-lê `event_flags_sum(ram_array)` no próprio frame limpo antes de chamar `ProgressManager.check_and_save()`.
- **`Voluntary switch spam!` corrigido:** checagem restrita a batalha ativa (`enemy_hp > 0`), ignorando *level up* (`max_hp` alterado) e flicker de slot da mesma espécie pós-KO.
- **Rebalanceamento leve (`CFG`) + supressão não-punitiva:** cura reduzida para `heal_reward_scale = 25.0`, `center_full_heal_bonus = 15.0`, `center_heal_macro_bonus = 10.0`; punições suavizadas (`whiteout_penalty = -30.0`, `low_hp_battle_penalty = -5.0`, `unprepared_route22_penalty = 0.0`, `unnecessary_flee_penalty = -8.0`, `strategist_farm_loop_penalty = -3.0`, `strategist_farm_wild_penalty = -2.0`, teto `-18.0`); recuo saudável de dungeon para `(5, 4)` (`rank >= 15`, HP `>= 40%`) apenas zera bônus de cura sem punir, e `is_farming_detected` zera exploração em mapas já pontuados/em recuo.
- **Compromisso de meta no `Strategist` + landmarks internos:** mapeados Prof. Oak `((4, 3), (4, 3)) -> (6, 4)` e saídas de `(4, 3)`/`(5, 3)`; carregando `Oak's Parcel` ou dentro de `Viridian Forest (1, 0)` só pede cura em emergência crítica (`HP < 25%`, ace desmaiado ou `>= 2` desmaiados em `< 45%`).

### Atualizações v32o (Desinflamento Mart/Poção & Rank Monotônico em `ProgressManager`)
- **Desinflamento de macros secundárias (`src/config.py`):** `mart_buy_bonus` reduzido de `80.0` para `10.0` e `potion_macro_bonus` de `25.0` para `5.0`, encerrando o atalho de abandonar Viridian Forest para farmar compra no Mart + Poções em batalha.
- **Supressão não-punitiva no Mart em recuo (`src/env.py`, `src/strategist.py`):** se o episódio nasceu na fronteira (`spawn_rank >= 15`), comprar em Viridian Mart `(5, 3)` segue permitido sem punição, porém paga `0.0` de bônus; o `Strategist` só emite sinal `mart_buy` em `(5, 3)` pós-Viridian Forest quando `potions == 0` ou `pokeballs == 0`.
- **Rank geográfico monotônico (`src/progress.py`):** `check_and_save()` não zera mais `_best_map_rank` ao atingir novo recorde de flags, e `check_and_save_map_milestone()` exige `rank > _best_map_rank` (ou `rank >= _best_map_rank` com novo recorde de flags), evitando poluir o currículo de fronteira com milhas de rank inferior (`Route 1` / `Viridian`).

---

## 2. Early Stopping e Proteções de Episódio

Em vez de aplicar punições contínuas severas que distorcem a função de valor (lição v27b/v28 em [DESIGN_GUIDELINES.md](../DESIGN_GUIDELINES.md)), o ambiente usa encerramento limpo e rastreamento de travamentos:

- **`STUCK` (`stuck_threshold = 150`):** `steps_on_cur_tile` é incrementado em movimento livre, mas **zerado** sempre que `_script_lock=True` ou `_in_battle_now=True`. Ao atingir `150` steps parado em overworld destravado, aplica `stuck_penalty = -0.08` e encerra (`terminated = True`).
- **`STAIRS LOOP`:** se houver 3 transições consecutivas `A → B → A` exclusivamente entre interiores (`map_bank == 4`) com intervalo `< 150` steps entre transições, encerra o episódio.
- **`DIALOGUE FREEZE` (`dialogue_stuck_terminate = 450`):** encerra caso o buffer de texto EWRAM permaneça estático por `450` steps fora de batalha (suspenso enquanto `RamReader.is_scripted_tutorial(info)` for verdadeiro).
- **Anti-Farming de Batalha:** se `battle_steps_total >= 200`, `battle_ratio > farm_ratio_threshold` (sorteado uniformemente em `[0.80, 0.95]` por episódio) e `kill_eff < 0.003` com `party_level >= 15`, encerra com `farm_terminate = True`.

---

## 3. Currículo Dinâmico (`ProgressManager` — Frontier Bias 50/30/20 + Genesis Anchor)

Para evitar que o agente passe semanas preso em Pallet Town ou, inversamente, esqueça como jogar o início, o `ProgressManager` mantém um pool dinâmico em `progress_states/`:

```text
Pool ordenado por _progression_key(path) = (stage, parcel_sub, rank, flags + rank/100)
  stage 0: início (Start.state.gz, pallet_exterior.state, events <= 123 sem rank)
  stage 1: pré-entrega e viagem da Parcel (m01..m09)
  stage 2: pós-entrega / Pokédex em Pallet Lab (events_124.state)
  stage 3: exploração pós-Pokédex (rank >= 10 ou flags >= 125; inclui Viridian Forest (15,0)=14 → (1,0)=15 → (15,2)=16 → Pewter (3,2)=17)
```

Quando há `>= 3` estados no pool, cada episódio sorteia o estado inicial conforme:

- **~50% Fronteira (`frontier_prob = 0.50`):** últimos `max(1, min(3, n // 3))` estados do ranking. Dentro deles, o estado de ponta (`frontier_states[-1]`) recebe **`frontier_top_state_share = 0.50`** (~25% do treino total) e os demais estados de fronteira dividem o restante.
- **~30% Intermediário (`intermediate_prob = 0.30`):** estados intermediários do pool para consolidar transições (Viridian Mart, retorno da Parcel, etc.).
- **~20% Inicial (`initial_prob = 0.20`) com Genesis Anchor:** dos `initial_states`, `genesis_anchor_share = 0.60` fica permanentemente ancorado nos primeiros `genesis_anchor_count = 2` estados (`Start.state.gz` e `pallet_exterior.state`), garantindo ~12% de episódios desde o zero independentemente de quantos marcos futuros sejam salvos.

### Critérios para Salvamento Orgânico (`is_clean_overworld_save_frame`)

Novos `.state` de evento (`check_and_save`) ou marco geográfico (`check_and_save_map_milestone` com `steps_in_current_map >= 2`) **só podem ser gravados no disco** quando todas as condições abaixo são verdadeiras:
- `gMain_callback2 == 0x080565B5` (overworld livre, fora de menu/cutscene/transição de mapa).
- `not _script_lock`, `not _in_battle_now`, `not _is_whiteout`.
- O centro `grid[4, 4]` não é um tile `TILE_WARP`.
- `party_level > 0` e `party_hp >= max(1, ceil(party_max_hp * 0.50))` (evita salvar estados moribundos que causam espiral de whiteout).

Entre os 4 workers paralelos (`num_cpu = 4`), `ProgressManager.sample_state()` chama `_load_best_from_disk(quiet=True)` e o `PokemonCallback` sincroniza `steps_state.txt` para atualizar o horizonte de episódio entre fases (`phase1 < 500k -> 5k`, `phase2 < 2M -> 10k`, `phase3 -> 8k`).
