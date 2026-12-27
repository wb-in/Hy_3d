# MMORPG Bulk Asset Queue (40 Single-Object PNGs)

Each file is a pre-sliced, centered **1024×1024 pure-white `#FFFFFF` PNG** containing **one single MMORPG object** (sliced from 10 clean 2×2 sheets, zero border touching, zero grid lines).

Kept in `batch_queue/` instead of `input/` so they don't trigger `guard.py`'s `MAX_PER_RUN = 6` block. Move 4–6 files at a time into `input/` and run **Local CPU 3D (Hunyuan3D-2mv-Turbo)** with `max_parallel: 4` and **`crop_sheet_views: false`**.

| # | File | Category |
|---:|---|---|
| 01 | `01_goblin_raider.png` | Forest Monsters |
| 02 | `02_mossy_stone_troll.png` | Forest Monsters |
| 03 | `03_oak_treant.png` | Forest Monsters |
| 04 | `04_crimson_imp.png` | Forest Monsters |
| 05 | `05_skeleton_soldier.png` | Undead Monsters |
| 06 | `06_lich_mage.png` | Undead Monsters |
| 07 | `07_stone_gargoyle.png` | Undead Monsters |
| 08 | `08_death_knight.png` | Undead Monsters |
| 09 | `09_magma_golem.png` | Boss Monsters |
| 10 | `10_frost_yeti.png` | Boss Monsters |
| 11 | `11_obsidian_demon_lord.png` | Boss Monsters |
| 12 | `12_spider_queen.png` | Boss Monsters |
| 13 | `13_dire_wolf.png` | Wild Animals |
| 14 | `14_wild_boar.png` | Wild Animals |
| 15 | `15_royal_stag.png` | Wild Animals |
| 16 | `16_grizzly_bear.png` | Wild Animals |
| 17 | `17_armored_warhorse.png` | Mounts |
| 18 | `18_desert_camel.png` | Mounts |
| 19 | `19_armored_war_rhino.png` | Mounts |
| 20 | `20_golden_griffin.png` | Mounts |
| 21 | `21_crystal_slime.png` | Small Creatures & Pets |
| 22 | `22_mushroom_sprite.png` | Small Creatures & Pets |
| 23 | `23_baby_red_wyvern.png` | Small Creatures & Pets |
| 24 | `24_golden_phoenix_owl.png` | Small Creatures & Pets |
| 25 | `25_double_battle_axe.png` | Melee Weapons |
| 26 | `26_spiked_warhammer.png` | Melee Weapons |
| 27 | `27_golden_scimitar.png` | Melee Weapons |
| 28 | `28_steel_halberd.png` | Melee Weapons |
| 29 | `29_elven_recurve_bow.png` | Adventurer Gear |
| 30 | `30_leather_arrow_quiver.png` | Adventurer Gear |
| 31 | `31_rune_spellbook.png` | Adventurer Gear |
| 32 | `32_tavern_lantern.png` | Adventurer Gear |
| 33 | `33_health_potion.png` | Loot & Potions |
| 34 | `34_blue_mana_flask.png` | Loot & Potions |
| 35 | `35_royal_gold_crown.png` | Loot & Potions |
| 36 | `36_gold_coin_sack.png` | Loot & Potions |
| 37 | `37_wooden_ale_barrel.png` | World Props |
| 38 | `38_healing_shrine_statue.png` | World Props |
| 39 | `39_medieval_camp_tent.png` | World Props |
| 40 | `40_iron_fire_brazier.png` | World Props |
