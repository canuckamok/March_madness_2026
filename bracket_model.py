"""
2026 March Madness Bracket Prediction Model
============================================
ELO-based model calibrated to match historical NCAA Tournament seed win rates:
  1 vs 16: 98.8%  |  2 vs 15: 93.1%  |  3 vs 14: 85.6%  |  4 vs 13: 79.4%
  5 vs 12: 64.4%  |  6 vs 11: 61.3%  |  7 vs 10: 61.1%  |  8 vs 9:  48.1%

Model components:
  1. Base ELO by seed — calibrated to match historical first-round win rates
  2. Win-rate bonus — reward teams with exceptional records vs. typical seed quality
  3. Strength-of-schedule proxy — conference tier multiplier
  4. Team-specific qualitative factors — injuries, momentum, coach, key players
"""

import math
from dataclasses import dataclass
from typing import Optional

# ─── ELO Base Ratings by Seed ─────────────────────────────────────────────────
# Calibrated so historical seed matchup win rates are reproduced:
#   P(A beats B) = 1 / (1 + 10^((ELO_B - ELO_A) / 400))
# Key calibration checkpoints:
#   1 vs 16: Δ=770 → P=98.8%  ✓
#   2 vs 15: Δ=452 → P=93.1%  ✓
#   3 vs 14: Δ=310 → P=85.6%  ✓
#   4 vs 13: Δ=235 → P=79.5%  ✓
#   5 vs 12: Δ=105 → P=64.7%  ✓
#   6 vs 11: Δ= 80 → P=61.3%  ✓
#   7 vs 10: Δ= 80 → P=61.3%  ✓
#   8 vs  9: Δ=-10 → P=48.6%  ✓ (9 seeds historically win more often)

SEED_ELO = {
    1: 1850, 2: 1680, 3: 1610, 4: 1560,
    5: 1495, 6: 1455, 7: 1420, 8: 1385,
    9: 1395, 10: 1340, 11: 1375, 12: 1390,
    13: 1325, 14: 1300, 15: 1228, 16: 1080,
}

# Typical win rate by seed (from seed vs seed):
#   ~70% for seeds 1-4, ~55-60% for 5-8
TYPICAL_WINRATE = {
    1: 0.84, 2: 0.79, 3: 0.74, 4: 0.71,
    5: 0.63, 6: 0.60, 7: 0.58, 8: 0.53,
    9: 0.52, 10: 0.50, 11: 0.52, 12: 0.50,
    13: 0.39, 14: 0.33, 15: 0.25, 16: 0.08,
}

# Conference ELO bonus (proxy for strength of schedule)
CONF_BONUS = {
    "ACC": 30, "SEC": 28, "Big12": 27, "BigTen": 27,
    "BigEast": 22, "Pac12": 18, "WCC": 15, "MWC": 12,
    "AAC": 10, "MAC": 5, "CUSA": 2, "BW": 0,
    "Summit": 0, "SoCon": 0, "Horizon": 0, "AE": -5,
    "SWAC": -10, "BigSouth": -5, "SunBelt": 2, "MVC": 8,
    "A10": 10, "Southland": -5, "Ivy": -8, "WAC": -5,
    "NEC": -10, "CAA": 0, "Independent": 5,
}


@dataclass
class Team:
    name: str
    seed: int
    region: str
    wins: int
    losses: int
    conference: str
    narrative_bonus: float  # qualitative adjustment: +/- pts
    notes: str = ""

    @property
    def win_rate(self) -> float:
        return self.wins / (self.wins + self.losses)

    @property
    def elo(self) -> float:
        # Base from seed
        base = SEED_ELO[self.seed]
        # Win-rate bonus vs expected win rate for this seed
        expected_wr = TYPICAL_WINRATE[self.seed]
        wr_bonus = (self.win_rate - expected_wr) * 60  # scale: 10% above avg → +6 ELO
        # Conference SOS proxy
        conf = CONF_BONUS.get(self.conference, 0)
        # Qualitative/narrative adjustment
        qual = self.narrative_bonus
        return base + wr_bonus + conf + qual


def win_prob(team_a: Team, team_b: Team) -> float:
    """P(team_a beats team_b) using ELO logistic formula."""
    return 1.0 / (1.0 + 10.0 ** ((team_b.elo - team_a.elo) / 400.0))


def pick_winner(team_a: Team, team_b: Team) -> tuple[Team, float]:
    """Return (winner, win_probability) — always picks higher-ELO team."""
    p = win_prob(team_a, team_b)
    if p >= 0.5:
        return team_a, p
    else:
        return team_b, 1.0 - p


# ─── 2026 NCAA Tournament Teams ───────────────────────────────────────────────
# Format: Team(name, seed, region, W, L, conference, narrative_bonus, notes)
#
# Narrative bonus key:
#   +8  = elite team well above seed (historic program, dominant season, elite coach)
#   +4  = solid above-average for seed
#    0  = typical for seed
#   -4  = below average for seed (injury, off-court issues, bad losses)
#   -8  = significantly weakened

teams_raw = [
    # ── EAST REGION ──────────────────────────────────────────────────────────
    Team("Duke",            1, "East",    32,  2, "ACC",     +8, "Cameron Boozer, #1 overall seed, 17-1 ACC"),
    Team("Siena",          16, "East",    20, 15, "MAAC",    -5, ""),
    Team("Ohio State",      8, "East",    21, 12, "BigTen",  -4, "Inconsistent year"),
    Team("TCU",             9, "East",    22, 11, "Big12",   +2, "Solid Big 12 program"),
    Team("St. John's",      5, "East",    28,  6, "BigEast", +6, "Rick Pitino, strong Big East run"),
    Team("Northern Iowa",  12, "East",    24,  9, "MVC",     +3, "MVC champs, experienced squad"),
    Team("Kansas",          4, "East",    23, 10, "Big12",   +3, "Bill Self, storied program"),
    Team("Cal Baptist",    13, "East",    22, 12, "WAC",    -2, ""),
    Team("Louisville",      6, "East",    23, 10, "ACC",     +1, ""),
    Team("South Florida",  11, "East",    20, 13, "AAC",    -3, ""),
    Team("Michigan State",  3, "East",    25,  7, "BigTen",  +6, "Tom Izzo, tournament legend"),
    Team("N Dakota State", 14, "East",    24,  9, "Summit",  +1, "Summit champs"),
    Team("UCLA",            7, "East",    23, 11, "BigTen",  +1, ""),
    Team("UCF",            10, "East",    21, 11, "BigTen",  +1, ""),
    Team("UConn",           2, "East",    29,  5, "BigEast", +8, "Dan Hurley, back-to-back champ culture"),
    Team("Furman",         15, "East",    24, 10, "SoCon",  +1, ""),

    # ── WEST REGION ──────────────────────────────────────────────────────────
    Team("Arizona",         1, "West",    32,  2, "Big12",   +7, "Tommy Lloyd, Big 12 champs, beat Houston"),
    Team("LIU",            16, "West",    22, 12, "NEC",    -6, ""),
    Team("Villanova",       8, "West",    24,  8, "BigEast", +3, "Always dangerous"),
    Team("Utah State",      9, "West",    28,  6, "MWC",     +5, "Strong record, Mountain West"),
    Team("Wisconsin",       5, "West",    24, 10, "BigTen",  +1, ""),
    Team("High Point",     12, "West",    26,  8, "BigSouth",+2, ""),
    Team("Arkansas",        4, "West",    26,  8, "SEC",     +4, "Calipari, Darius Acuff Jr."),
    Team("Hawaii",         13, "West",    22, 11, "BigWest", -2, ""),
    Team("BYU",             6, "West",    23, 11, "Big12",   +7, "AJ Dybantsa potential #1 pick, electrifying"),
    Team("Texas",          11, "West",    20, 13, "SEC",     +3, "First Four winner, power program"),
    Team("Gonzaga",         3, "West",    30,  3, "WCC",     +6, "Graham Ike 19.7 ppg, best WCC"),
    Team("Kennesaw State", 14, "West",    21, 13, "ASUN",   -2, ""),
    Team("Miami FL",        7, "West",    25,  8, "ACC",     +3, ""),
    Team("Missouri",       10, "West",    21, 12, "SEC",     +1, ""),
    Team("Purdue",          2, "West",    27,  8, "BigTen",  +6, "Big Ten champs, Braden Smith historic assists"),
    Team("Queens",         15, "West",    22, 11, "ASUN",   -3, ""),

    # ── MIDWEST REGION ───────────────────────────────────────────────────────
    Team("Michigan",        1, "Midwest", 31,  3, "BigTen",  +4, "Dusty May, Yaxel Lendeborg B10 POY; L.J. Cason out (ACL)"),
    Team("UMBC",           16, "Midwest", 20, 14, "AE",     -5, "First Four winner"),
    Team("Georgia",         8, "Midwest", 22, 10, "SEC",    +1, ""),
    Team("Saint Louis",     9, "Midwest", 28,  5, "A10",     +8, "Exceptional 28-5 record for a 9 seed!"),
    Team("Texas Tech",      5, "Midwest", 22, 10, "Big12",  -7, "JT Toppin torn ACL — huge loss"),
    Team("Akron",          12, "Midwest", 24,  9, "MAC",     +5, "3 senior guards 37%+ from 3, 3rd straight tourney"),
    Team("Alabama",         4, "Midwest", 23,  9, "SEC",    -5, "Labaron Philon star, but 2nd scorer arrested"),
    Team("Hofstra",        13, "Midwest", 23, 10, "CAA",     +1, ""),
    Team("Tennessee",       6, "Midwest", 22, 11, "SEC",     +3, "Nate Ament + Ja'Kobi Gillespie"),
    Team("Miami OH",       11, "Midwest", 31,  2, "MAC",    +10, "31-2! Undefeated regular season! First Four winner"),
    Team("Virginia",        3, "Midwest", 29,  5, "ACC",     +5, "Malik Thomas + Thijs de Ridder"),
    Team("Wright State",   14, "Midwest", 22, 12, "Horizon", +1, ""),
    Team("Kentucky",        7, "Midwest", 21, 13, "SEC",    -4, "Hot and cold, worst #7 per analysts"),
    Team("Santa Clara",    10, "Midwest", 26,  8, "WCC",     +7, "Highest-rated #10 per KenPom"),
    Team("Iowa State",      2, "Midwest", 27,  7, "Big12",   +8, "Elite defense, Jefferson 16.9/7.6, tourney experience"),
    Team("Tennessee St",   15, "Midwest", 20, 14, "SWAC",   -5, ""),

    # ── SOUTH REGION ─────────────────────────────────────────────────────────
    Team("Florida",         1, "South",   26,  7, "SEC",     +4, "Lost SEC semis, still dominant"),
    Team("Prairie View",   16, "South",   19, 15, "SWAC",   -6, "First Four winner"),
    Team("Clemson",         8, "South",   24, 10, "ACC",     +2, ""),
    Team("Iowa",            9, "South",   21, 12, "BigTen",  -1, ""),
    Team("Vanderbilt",      5, "South",   26,  8, "SEC",     +3, ""),
    Team("McNeese",        12, "South",   26,  8, "Southland",+3, "Strong record"),
    Team("Nebraska",        4, "South",   26,  6, "BigTen",  +5, "26-6 excellent record"),
    Team("Troy",           13, "South",   23, 10, "SunBelt", +1, ""),
    Team("North Carolina",  6, "South",   24,  8, "ACC",     +4, "Big program, always dangerous"),
    Team("VCU",            11, "South",   23, 10, "A10",     +4, "HAVOC defense, tournament-tested"),
    Team("Illinois",        3, "South",   24,  8, "BigTen",  +3, ""),
    Team("Penn",           14, "South",   20, 14, "Ivy",    -5, ""),
    Team("Saint Mary's",    7, "South",   27,  5, "WCC",     +8, "27-5 exceptional record for a 7 seed"),
    Team("Texas A&M",      10, "South",   20, 13, "SEC",    -1, ""),
    Team("Houston",         2, "South",   28,  6, "Big12",   +8, "Kelvin Sampson, elite program, home Sweet 16"),
    Team("Idaho",          15, "South",   22, 12, "BigSky",  +1, ""),
]

# Index by name for easy lookup
TEAMS = {t.name: t for t in teams_raw}


# ─── Bracket Structure ────────────────────────────────────────────────────────
# Each region: list of 8 first-round matchups in bracket order
# Bracket order matters for determining future matchups:
#   Game 1 winner plays Game 2 winner (top bracket half)
#   Game 3 winner plays Game 4 winner
#   Game 5 winner plays Game 6 winner
#   Game 7 winner plays Game 8 winner (bottom bracket half)
#   Winners of [1-2] vs [3-4], [5-6] vs [7-8] → Elite Eight

BRACKET = {
    "East": [
        # Matchup: (top_team, bottom_team)
        ("Duke",            "Siena"),           # 1v16
        ("Ohio State",      "TCU"),             # 8v9
        ("St. John's",      "Northern Iowa"),   # 5v12
        ("Kansas",          "Cal Baptist"),     # 4v13
        ("Louisville",      "South Florida"),   # 6v11
        ("Michigan State",  "N Dakota State"),  # 3v14
        ("UCLA",            "UCF"),             # 7v10
        ("UConn",           "Furman"),          # 2v15
    ],
    "West": [
        ("Arizona",         "LIU"),             # 1v16
        ("Villanova",       "Utah State"),      # 8v9
        ("Wisconsin",       "High Point"),      # 5v12
        ("Arkansas",        "Hawaii"),          # 4v13
        ("BYU",             "Texas"),           # 6v11
        ("Gonzaga",         "Kennesaw State"),  # 3v14
        ("Miami FL",        "Missouri"),        # 7v10
        ("Purdue",          "Queens"),          # 2v15
    ],
    "Midwest": [
        ("Michigan",        "UMBC"),            # 1v16
        ("Georgia",         "Saint Louis"),     # 8v9
        ("Texas Tech",      "Akron"),           # 5v12
        ("Alabama",         "Hofstra"),         # 4v13
        ("Tennessee",       "Miami OH"),        # 6v11
        ("Virginia",        "Wright State"),    # 3v14
        ("Kentucky",        "Santa Clara"),     # 7v10
        ("Iowa State",      "Tennessee St"),    # 2v15
    ],
    "South": [
        ("Florida",         "Prairie View"),    # 1v16
        ("Clemson",         "Iowa"),            # 8v9
        ("Vanderbilt",      "McNeese"),         # 5v12
        ("Nebraska",        "Troy"),            # 4v13
        ("North Carolina",  "VCU"),             # 6v11
        ("Illinois",        "Penn"),            # 3v14
        ("Saint Mary's",    "Texas A&M"),       # 7v10
        ("Houston",         "Idaho"),           # 2v15
    ],
}

# Final Four pairings: (Region1, Region2)
# East champ vs South champ, West champ vs Midwest champ
FINAL_FOUR_PAIRINGS = [("East", "South"), ("West", "Midwest")]


# ─── Simulation ──────────────────────────────────────────────────────────────

def simulate_region(region_name: str) -> tuple[Team, list]:
    """Simulate an entire region. Returns (champion, round_results)."""
    matchups = BRACKET[region_name]
    round_results = []

    # Round 1: 8 games → 8 winners
    r1_winners = []
    r1_details = []
    for a_name, b_name in matchups:
        a, b = TEAMS[a_name], TEAMS[b_name]
        winner, prob = pick_winner(a, b)
        loser = b if winner == a else a
        r1_details.append((a, b, winner, loser, prob))
        r1_winners.append(winner)
    round_results.append(("Round of 64", r1_details))

    # Round 2 (R32): pairs from R1 play
    r2_winners = []
    r2_details = []
    for i in range(0, len(r1_winners), 2):
        a, b = r1_winners[i], r1_winners[i+1]
        winner, prob = pick_winner(a, b)
        loser = b if winner == a else a
        r2_details.append((a, b, winner, loser, prob))
        r2_winners.append(winner)
    round_results.append(("Round of 32", r2_details))

    # Sweet 16
    s16_winners = []
    s16_details = []
    for i in range(0, len(r2_winners), 2):
        a, b = r2_winners[i], r2_winners[i+1]
        winner, prob = pick_winner(a, b)
        loser = b if winner == a else a
        s16_details.append((a, b, winner, loser, prob))
        s16_winners.append(winner)
    round_results.append(("Sweet 16", s16_details))

    # Elite Eight
    a, b = s16_winners[0], s16_winners[1]
    winner, prob = pick_winner(a, b)
    loser = b if winner == a else a
    round_results.append(("Elite Eight", [(a, b, winner, loser, prob)]))

    return winner, round_results


def simulate_tournament():
    all_results = {}
    region_champs = {}

    for region in ["East", "West", "Midwest", "South"]:
        champ, results = simulate_region(region)
        all_results[region] = results
        region_champs[region] = champ

    # Final Four
    ff_games = []
    ff_winners = []
    for r1, r2 in FINAL_FOUR_PAIRINGS:
        a, b = region_champs[r1], region_champs[r2]
        winner, prob = pick_winner(a, b)
        loser = b if winner == a else a
        ff_games.append((a, b, winner, loser, prob))
        ff_winners.append(winner)
    all_results["Final Four"] = ff_games

    # Championship
    a, b = ff_winners[0], ff_winners[1]
    champion, prob = pick_winner(a, b)
    loser = b if champion == a else a
    all_results["Championship"] = [(a, b, champion, loser, prob)]

    return champion, all_results, region_champs


# ─── Output Formatting ───────────────────────────────────────────────────────

def fmt_prob(p: float) -> str:
    return f"{p*100:.1f}%"

def fmt_elo(t: Team) -> str:
    return f"{t.elo:.0f}"

def flag(winner: Team, loser: Team) -> str:
    """Mark upsets."""
    if winner.seed > loser.seed:
        return f" ⚡ UPSET! ({winner.seed} over {loser.seed})"
    return ""


def print_bracket(champion, all_results, region_champs):
    print("=" * 72)
    print("  2026 NCAA MARCH MADNESS BRACKET — AI PREDICTION MODEL")
    print("  ELO-calibrated to historical seed win rates + team quality factors")
    print("=" * 72)

    for region in ["East", "West", "Midwest", "South"]:
        results = all_results[region]
        print(f"\n{'─'*72}")
        print(f"  {region.upper()} REGION")
        print(f"{'─'*72}")

        for round_name, games in results:
            print(f"\n  [{round_name}]")
            for a, b, winner, loser, prob in games:
                upset_flag = flag(winner, loser)
                print(f"    #{a.seed} {a.name:<22} (ELO {fmt_elo(a)}) vs "
                      f"#{b.seed} {b.name:<22} (ELO {fmt_elo(b)})")
                print(f"    → PICK: {winner.name}  ({fmt_prob(prob)} confidence){upset_flag}")
                print()

        champ = region_champs[region]
        print(f"  ★  {region} Region Champion: #{champ.seed} {champ.name}")

    print(f"\n{'═'*72}")
    print("  FINAL FOUR")
    print(f"{'═'*72}")
    for a, b, winner, loser, prob in all_results["Final Four"]:
        upset_flag = flag(winner, loser)
        print(f"\n  #{a.seed} {a.name} ({a.region}) vs #{b.seed} {b.name} ({b.region})")
        print(f"  → PICK: {winner.name}  ({fmt_prob(prob)} confidence){upset_flag}")

    print(f"\n{'═'*72}")
    print("  NATIONAL CHAMPIONSHIP")
    print(f"{'═'*72}")
    for a, b, winner, loser, prob in all_results["Championship"]:
        upset_flag = flag(winner, loser)
        print(f"\n  #{a.seed} {a.name} ({a.region}) vs #{b.seed} {b.name} ({b.region})")
        print(f"  → PICK: {winner.name}  ({fmt_prob(prob)} confidence){upset_flag}")

    print(f"\n{'★'*72}")
    print(f"  🏆  2026 NATIONAL CHAMPION: #{champion.seed} {champion.name.upper()}")
    print(f"{'★'*72}")


def print_team_elos():
    """Print ELO table for all teams."""
    print("\n" + "=" * 72)
    print("  TEAM ELO RATINGS (model inputs)")
    print("=" * 72)
    for region in ["East", "West", "Midwest", "South"]:
        region_teams = [t for t in teams_raw if t.region == region]
        region_teams.sort(key=lambda t: -t.elo)
        print(f"\n  {region.upper()} REGION  (ranked by ELO)")
        print(f"  {'Team':<25} Seed  Record    Conf       ELO   Notes")
        print(f"  {'─'*65}")
        for t in region_teams:
            print(f"  {t.name:<25}  #{t.seed:<3}  {t.wins}-{t.losses:<5}   {t.conference:<10} {t.elo:5.0f}  {t.notes[:35]}")


def print_key_upsets(all_results, region_champs):
    print("\n" + "=" * 72)
    print("  PREDICTED UPSETS & CINDERELLAS")
    print("=" * 72)
    upsets = []
    for region in ["East", "West", "Midwest", "South"]:
        for round_name, games in all_results[region]:
            for a, b, winner, loser, prob in games:
                if winner.seed > loser.seed:
                    upsets.append((region, round_name, winner, loser, prob))
    for a, b, winner, loser, prob in all_results["Final Four"] + all_results["Championship"]:
        if winner.seed > loser.seed:
            upsets.append(("Final Four/Champ", "", winner, loser, prob))

    if upsets:
        for region, round_name, winner, loser, prob in upsets:
            print(f"  ⚡  {winner.name} (#{winner.seed}) over {loser.name} (#{loser.seed})"
                  f"  —  {round_name}, {region}  ({fmt_prob(prob)})")
    else:
        print("  (No chalk-busting upsets predicted by model)")


if __name__ == "__main__":
    champion, all_results, region_champs = simulate_tournament()
    print_team_elos()
    print_bracket(champion, all_results, region_champs)
    print_key_upsets(all_results, region_champs)
