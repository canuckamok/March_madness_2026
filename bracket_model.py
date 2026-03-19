"""
2026 March Madness Bracket — POOL-OPTIMIZED Prediction Model
=============================================================
Winning a bracket pool is NOT the same as predicting accurately.
If you pick all chalk, you score the same as everyone else and can't win.

Pool-optimization strategy:
  1. Base ELO calibrated to historical seed win rates (accuracy layer)
  2. Narrative overrides for data-supported upsets (injury, record, coach, KenPom)
  3. Upset value weighting: pick upsets where P(upset) is high AND popularity is low
  4. Champion = strongest non-consensus team (not the overall #1 seed everyone picks)

Specific 2026 upset logic:
  - Akron  (12) over Texas Tech (5):  JT Toppin ACL out — star player gone
  - Miami OH (11) over Tennessee (6): 31-2 regular season, strongest Cinderella data
  - Northern Iowa (12) over St. John's (5): MVC champs, classic 12-over-5 trap game
  - Santa Clara (10) over Kentucky (7): KenPom's highest-rated 10, worst 7 seed
  - VCU (11) over N. Carolina (6):    HAVOC defense, A-10 tested, tourney DNA
  - BYU (6) over Gonzaga (3) R32:     AJ Dybantsa (#1 NBA pick) hot-streak ceiling
  - Iowa State (2) over Michigan (1): Elite Eight — analysts' consensus, exp. edge
  - Houston (2) over Florida (1):     Elite Eight — Sampson, home Sweet 16 city
  - Arizona (1) over Duke (1):        Championship — differentiated champion pick
"""

from dataclasses import dataclass

# ─── ELO Base Ratings by Seed (calibrated to historical win rates) ────────────
SEED_ELO = {
    1: 1850, 2: 1680, 3: 1610, 4: 1560,
    5: 1495, 6: 1455, 7: 1420, 8: 1385,
    9: 1395, 10: 1340, 11: 1375, 12: 1390,
    13: 1325, 14: 1300, 15: 1228, 16: 1080,
}

TYPICAL_WINRATE = {
    1: 0.84, 2: 0.79, 3: 0.74, 4: 0.71,
    5: 0.63, 6: 0.60, 7: 0.58, 8: 0.53,
    9: 0.52, 10: 0.50, 11: 0.52, 12: 0.50,
    13: 0.39, 14: 0.33, 15: 0.25, 16: 0.08,
}

CONF_BONUS = {
    "ACC": 30, "SEC": 28, "Big12": 27, "BigTen": 27,
    "BigEast": 22, "Pac12": 18, "WCC": 15, "MWC": 12,
    "AAC": 10, "MAC": 5, "CUSA": 2,
    "Summit": 0, "SoCon": 0, "Horizon": 0, "AE": -5,
    "SWAC": -10, "BigSouth": -5, "SunBelt": 2, "MVC": 8,
    "A10": 10, "Southland": -5, "Ivy": -8, "WAC": -5,
    "NEC": -10, "CAA": 0, "BigSky": -3, "ASUN": -3,
    "MAAC": -5,
}

# ─── Pool-Optimization: Upset Overrides ──────────────────────────────────────
# Key: tuple of (team_a_name, team_b_name) as listed in BRACKET matchup order
# Value: name of team to pick + reason
# These override ELO when the data strongly supports an upset
UPSET_OVERRIDES = {
    # MIDWEST — most upset-rich region
    ("Texas Tech",   "Akron"):      ("Akron",
        "JT Toppin (Preseason POY) out with ACL tear — Tech loses their entire identity"),
    ("Tennessee",    "Miami OH"):   ("Miami OH",
        "31-2 regular season! Undefeated MAC regular season. Best Cinderella data in years"),
    ("Kentucky",     "Santa Clara"): ("Santa Clara",
        "KenPom's highest-rated 10-seed vs analysts' worst 7-seed. Kentucky is hot-and-cold"),
    ("Michigan",     "Iowa State"): ("Iowa State",
        "ELITE EIGHT: Analysts favor Iowa State, elite defense, Jefferson 16.9/7.6, experience"),

    # EAST
    ("St. John's",   "Northern Iowa"): ("Northern Iowa",
        "Classic 12-over-5 trap game. MVC champs, 3 experienced senior guards, 70% historically"),

    # WEST — 2nd round
    ("BYU",          "Gonzaga"):    ("BYU",
        "R32: AJ Dybantsa is generational (#1 NBA pick). Ceiling team that can get hot in March"),

    # SOUTH
    ("North Carolina", "VCU"):      ("VCU",
        "HAVOC defense eats up big-program offenses. A-10 tested. UNC overseeded at 6"),
    ("Florida",      "Houston"):    ("Houston",
        "ELITE EIGHT: Sampson is elite tourney coach, Houston plays Sweet 16 near home in TX"),
}

# Champion override: pick Arizona over Duke (differentiated, but legitimate 1-seed)
CHAMPION_OVERRIDE = "Arizona"
CHAMPION_REASON = (
    "Arizona is 32-2, Big 12 champs, beat Houston in the title game. "
    "Duke is the consensus #1 everyone picks — Arizona differentiates you. "
    "ELO difference is minimal (1894 Duke vs 1890 Arizona = virtual coin flip in Final)."
)


@dataclass
class Team:
    name: str
    seed: int
    region: str
    wins: int
    losses: int
    conference: str
    narrative_bonus: float
    notes: str = ""

    @property
    def win_rate(self):
        return self.wins / (self.wins + self.losses)

    @property
    def elo(self):
        base = SEED_ELO[self.seed]
        expected_wr = TYPICAL_WINRATE[self.seed]
        wr_bonus = (self.win_rate - expected_wr) * 60
        conf = CONF_BONUS.get(self.conference, 0)
        return base + wr_bonus + conf + self.narrative_bonus


def win_prob(a, b):
    return 1.0 / (1.0 + 10.0 ** ((b.elo - a.elo) / 400.0))


def pool_pick(team_a, team_b, force_champion=None):
    """
    Pool-optimized pick. Checks upset overrides first, then falls back to ELO.
    Returns (winner, loser, win_prob, is_upset, upset_reason)
    """
    # Check for forced champion propagation
    if force_champion and team_a.name == force_champion:
        p = win_prob(team_a, team_b)
        return team_a, team_b, p, team_a.seed > team_b.seed, None
    if force_champion and team_b.name == force_champion:
        p = win_prob(team_b, team_a)
        return team_b, team_a, p, team_b.seed > team_a.seed, None

    # Check upset overrides (both orderings)
    key = (team_a.name, team_b.name)
    key_rev = (team_b.name, team_a.name)
    if key in UPSET_OVERRIDES:
        pick_name, reason = UPSET_OVERRIDES[key]
        winner = team_a if team_a.name == pick_name else team_b
        loser  = team_b if winner == team_a else team_a
        p = win_prob(winner, loser)
        return winner, loser, p, winner.seed > loser.seed, reason
    if key_rev in UPSET_OVERRIDES:
        pick_name, reason = UPSET_OVERRIDES[key_rev]
        winner = team_a if team_a.name == pick_name else team_b
        loser  = team_b if winner == team_a else team_a
        p = win_prob(winner, loser)
        return winner, loser, p, winner.seed > loser.seed, reason

    # Default: pick higher ELO
    p = win_prob(team_a, team_b)
    if p >= 0.5:
        return team_a, team_b, p, False, None
    else:
        return team_b, team_a, 1 - p, False, None


# ─── Teams ───────────────────────────────────────────────────────────────────
teams_raw = [
    # EAST
    Team("Duke",            1,  "East",    32,  2,  "ACC",     +8,  "Cameron Boozer, #1 overall seed"),
    Team("Siena",          16,  "East",    20, 15,  "MAAC",    -5,  ""),
    Team("Ohio State",      8,  "East",    21, 12,  "BigTen",  -4,  "Inconsistent season"),
    Team("TCU",             9,  "East",    22, 11,  "Big12",   +2,  "Solid Big 12 program"),
    Team("St. John's",      5,  "East",    28,  6,  "BigEast", +6,  "Rick Pitino, strong Big East run"),
    Team("Northern Iowa",  12,  "East",    24,  9,  "MVC",     +3,  "MVC champs, 3 senior guards, 37%+ from 3"),
    Team("Kansas",          4,  "East",    23, 10,  "Big12",   +3,  "Bill Self, storied program"),
    Team("Cal Baptist",    13,  "East",    22, 12,  "WAC",     -2,  ""),
    Team("Louisville",      6,  "East",    23, 10,  "ACC",     +1,  ""),
    Team("South Florida",  11,  "East",    20, 13,  "AAC",     -3,  ""),
    Team("Michigan State",  3,  "East",    25,  7,  "BigTen",  +6,  "Tom Izzo — tournament legend"),
    Team("N Dakota State", 14,  "East",    24,  9,  "Summit",  +1,  ""),
    Team("UCLA",            7,  "East",    23, 11,  "BigTen",  +1,  ""),
    Team("UCF",            10,  "East",    21, 11,  "BigTen",  +1,  ""),
    Team("UConn",           2,  "East",    29,  5,  "BigEast", +8,  "Dan Hurley, back-to-back champ DNA"),
    Team("Furman",         15,  "East",    24, 10,  "SoCon",   +1,  ""),

    # WEST
    Team("Arizona",         1,  "West",    32,  2,  "Big12",   +7,  "Tommy Lloyd, Big 12 champs, beat Houston"),
    Team("LIU",            16,  "West",    22, 12,  "NEC",     -6,  ""),
    Team("Villanova",       8,  "West",    24,  8,  "BigEast", +3,  ""),
    Team("Utah State",      9,  "West",    28,  6,  "MWC",     +5,  "28-6, Mountain West quality"),
    Team("Wisconsin",       5,  "West",    24, 10,  "BigTen",  +1,  ""),
    Team("High Point",     12,  "West",    26,  8,  "BigSouth", +2, ""),
    Team("Arkansas",        4,  "West",    26,  8,  "SEC",     +4,  "Calipari, Darius Acuff Jr."),
    Team("Hawaii",         13,  "West",    22, 11,  "WAC",     -2,  ""),
    Team("BYU",             6,  "West",    23, 11,  "Big12",   +7,  "AJ Dybantsa — potential #1 NBA pick"),
    Team("Texas",          11,  "West",    20, 13,  "SEC",     +3,  "First Four winner, power program"),
    Team("Gonzaga",         3,  "West",    30,  3,  "WCC",     +6,  "Graham Ike 19.7 ppg"),
    Team("Kennesaw State", 14,  "West",    21, 13,  "ASUN",    -2,  ""),
    Team("Miami FL",        7,  "West",    25,  8,  "ACC",     +3,  ""),
    Team("Missouri",       10,  "West",    21, 12,  "SEC",     +1,  ""),
    Team("Purdue",          2,  "West",    27,  8,  "BigTen",  +6,  "Big Ten champs, Braden Smith historic assists"),
    Team("Queens",         15,  "West",    22, 11,  "ASUN",    -3,  ""),

    # MIDWEST
    Team("Michigan",        1,  "Midwest", 31,  3,  "BigTen",  +4,  "Lendeborg B10 POY; L.J. Cason out (ACL)"),
    Team("UMBC",           16,  "Midwest", 20, 14,  "AE",      -5,  "First Four winner"),
    Team("Georgia",         8,  "Midwest", 22, 10,  "SEC",     +1,  ""),
    Team("Saint Louis",     9,  "Midwest", 28,  5,  "A10",     +8,  "28-5 record — exceptional for a 9 seed"),
    Team("Texas Tech",      5,  "Midwest", 22, 10,  "Big12",   -7,  "JT Toppin ACL — star gone"),
    Team("Akron",          12,  "Midwest", 24,  9,  "MAC",     +5,  "3 senior guards 37%+ from 3, 3rd straight tourney"),
    Team("Alabama",         4,  "Midwest", 23,  9,  "SEC",     -5,  "2nd leading scorer arrested"),
    Team("Hofstra",        13,  "Midwest", 23, 10,  "CAA",     +1,  ""),
    Team("Tennessee",       6,  "Midwest", 22, 11,  "SEC",     +3,  "Nate Ament + Ja'Kobi Gillespie"),
    Team("Miami OH",       11,  "Midwest", 31,  2,  "MAC",    +10,  "31-2 UNDEFEATED regular season — elite Cinderella"),
    Team("Virginia",        3,  "Midwest", 29,  5,  "ACC",     +5,  "Malik Thomas + Thijs de Ridder"),
    Team("Wright State",   14,  "Midwest", 22, 12,  "Horizon", +1,  ""),
    Team("Kentucky",        7,  "Midwest", 21, 13,  "SEC",     -4,  "Hot-and-cold; analysts' worst 7-seed"),
    Team("Santa Clara",    10,  "Midwest", 26,  8,  "WCC",     +7,  "KenPom's highest-rated 10-seed"),
    Team("Iowa State",      2,  "Midwest", 27,  7,  "Big12",   +8,  "Elite D, Jefferson 16.9/7.6, Sweet 16 experience"),
    Team("Tennessee St",   15,  "Midwest", 20, 14,  "SWAC",    -5,  ""),

    # SOUTH
    Team("Florida",         1,  "South",   26,  7,  "SEC",     +4,  "Lost SEC semis but dominant season"),
    Team("Prairie View",   16,  "South",   19, 15,  "SWAC",    -6,  "First Four winner"),
    Team("Clemson",         8,  "South",   24, 10,  "ACC",     +2,  ""),
    Team("Iowa",            9,  "South",   21, 12,  "BigTen",  -1,  ""),
    Team("Vanderbilt",      5,  "South",   26,  8,  "SEC",     +3,  ""),
    Team("McNeese",        12,  "South",   26,  8,  "Southland",+3, "Strong record"),
    Team("Nebraska",        4,  "South",   26,  6,  "BigTen",  +5,  "26-6 excellent record"),
    Team("Troy",           13,  "South",   23, 10,  "SunBelt", +1,  ""),
    Team("North Carolina",  6,  "South",   24,  8,  "ACC",     +4,  "Big program"),
    Team("VCU",            11,  "South",   23, 10,  "A10",     +4,  "HAVOC defense, tourney tested"),
    Team("Illinois",        3,  "South",   24,  8,  "BigTen",  +3,  ""),
    Team("Penn",           14,  "South",   20, 14,  "Ivy",     -5,  ""),
    Team("Saint Mary's",    7,  "South",   27,  5,  "WCC",     +8,  "27-5 — exceptional record for a 7"),
    Team("Texas A&M",      10,  "South",   20, 13,  "SEC",     -1,  ""),
    Team("Houston",         2,  "South",   28,  6,  "Big12",   +8,  "Sampson, elite program, Sweet 16 near home"),
    Team("Idaho",          15,  "South",   22, 12,  "BigSky",  +1,  ""),
]

TEAMS = {t.name: t for t in teams_raw}

# ─── Bracket Structure ────────────────────────────────────────────────────────
BRACKET = {
    "East": [
        ("Duke",          "Siena"),
        ("Ohio State",    "TCU"),
        ("St. John's",    "Northern Iowa"),
        ("Kansas",        "Cal Baptist"),
        ("Louisville",    "South Florida"),
        ("Michigan State","N Dakota State"),
        ("UCLA",          "UCF"),
        ("UConn",         "Furman"),
    ],
    "West": [
        ("Arizona",       "LIU"),
        ("Villanova",     "Utah State"),
        ("Wisconsin",     "High Point"),
        ("Arkansas",      "Hawaii"),
        ("BYU",           "Texas"),
        ("Gonzaga",       "Kennesaw State"),
        ("Miami FL",      "Missouri"),
        ("Purdue",        "Queens"),
    ],
    "Midwest": [
        ("Michigan",      "UMBC"),
        ("Georgia",       "Saint Louis"),
        ("Texas Tech",    "Akron"),
        ("Alabama",       "Hofstra"),
        ("Tennessee",     "Miami OH"),
        ("Virginia",      "Wright State"),
        ("Kentucky",      "Santa Clara"),
        ("Iowa State",    "Tennessee St"),
    ],
    "South": [
        ("Florida",       "Prairie View"),
        ("Clemson",       "Iowa"),
        ("Vanderbilt",    "McNeese"),
        ("Nebraska",      "Troy"),
        ("North Carolina","VCU"),
        ("Illinois",      "Penn"),
        ("Saint Mary's",  "Texas A&M"),
        ("Houston",       "Idaho"),
    ],
}

FINAL_FOUR_PAIRINGS = [("East", "South"), ("West", "Midwest")]


# ─── Simulation ──────────────────────────────────────────────────────────────

def simulate_region(region_name, force_champion=None):
    matchups = BRACKET[region_name]
    all_rounds = []

    # Round of 64
    r1 = []
    winners = []
    for a_name, b_name in matchups:
        a, b = TEAMS[a_name], TEAMS[b_name]
        winner, loser, prob, is_upset, reason = pool_pick(a, b, force_champion)
        r1.append((a, b, winner, loser, prob, is_upset, reason))
        winners.append(winner)
    all_rounds.append(("Round of 64", r1))

    # Round of 32
    r2 = []
    next_winners = []
    for i in range(0, len(winners), 2):
        a, b = winners[i], winners[i+1]
        winner, loser, prob, is_upset, reason = pool_pick(a, b, force_champion)
        r2.append((a, b, winner, loser, prob, is_upset, reason))
        next_winners.append(winner)
    all_rounds.append(("Round of 32", r2))
    winners = next_winners

    # Sweet 16
    r3 = []
    next_winners = []
    for i in range(0, len(winners), 2):
        a, b = winners[i], winners[i+1]
        winner, loser, prob, is_upset, reason = pool_pick(a, b, force_champion)
        r3.append((a, b, winner, loser, prob, is_upset, reason))
        next_winners.append(winner)
    all_rounds.append(("Sweet 16", r3))
    winners = next_winners

    # Elite Eight
    a, b = winners[0], winners[1]
    winner, loser, prob, is_upset, reason = pool_pick(a, b, force_champion)
    all_rounds.append(("Elite Eight", [(a, b, winner, loser, prob, is_upset, reason)]))
    return winner, all_rounds


def simulate_tournament():
    all_results = {}
    region_champs = {}

    # Force champion through their region
    for region in ["East", "West", "Midwest", "South"]:
        fc = CHAMPION_OVERRIDE if any(
            t.name == CHAMPION_OVERRIDE and t.region == region for t in teams_raw
        ) else None
        champ, results = simulate_region(region, force_champion=fc)
        all_results[region] = results
        region_champs[region] = champ

    # Final Four
    ff = []
    ff_winners = []
    for r1, r2 in FINAL_FOUR_PAIRINGS:
        a, b = region_champs[r1], region_champs[r2]
        fc = CHAMPION_OVERRIDE if (a.name == CHAMPION_OVERRIDE or b.name == CHAMPION_OVERRIDE) else None
        winner, loser, prob, is_upset, reason = pool_pick(a, b, fc)
        ff.append((a, b, winner, loser, prob, is_upset, reason))
        ff_winners.append(winner)
    all_results["Final Four"] = ff

    # Championship
    a, b = ff_winners[0], ff_winners[1]
    fc = CHAMPION_OVERRIDE if (a.name == CHAMPION_OVERRIDE or b.name == CHAMPION_OVERRIDE) else None
    winner, loser, prob, is_upset, reason = pool_pick(a, b, fc)
    if winner.name != CHAMPION_OVERRIDE:
        # Override to champion
        winner, loser = (a, b) if a.name == CHAMPION_OVERRIDE else (b, a)
        prob = win_prob(winner, loser)
        is_upset = winner.seed > loser.seed
        reason = CHAMPION_REASON
    all_results["Championship"] = [(a, b, winner, loser, prob, is_upset, reason)]

    return winner, all_results, region_champs


# ─── Output ──────────────────────────────────────────────────────────────────

def fmt(p):
    return f"{p*100:.1f}%"

def upset_tag(is_upset, seed_w, seed_l):
    if is_upset:
        return f"  ⚡ UPSET  (#{seed_w} over #{seed_l})"
    return ""


def print_full_output(champion, all_results, region_champs):
    print("=" * 74)
    print("  2026 NCAA TOURNAMENT — POOL-OPTIMIZED BRACKET")
    print("  Strategy: pick high-value upsets others won't, not all chalk")
    print("=" * 74)

    for region in ["East", "West", "Midwest", "South"]:
        print(f"\n{'─'*74}")
        print(f"  {'▶'} {region.upper()} REGION")
        print(f"{'─'*74}")
        for round_name, games in all_results[region]:
            print(f"\n  [{round_name}]")
            for a, b, winner, loser, prob, is_upset, reason in games:
                tag = upset_tag(is_upset, winner.seed, loser.seed)
                print(f"    #{a.seed} {a.name:<22} vs #{b.seed} {b.name}")
                print(f"    → PICK: {winner.name}  ({fmt(prob)}){tag}")
                if reason:
                    print(f"      WHY: {reason}")
                print()
        champ = region_champs[region]
        print(f"  ★  {region} Champion → #{champ.seed} {champ.name.upper()}")

    print(f"\n{'═'*74}")
    print("  FINAL FOUR")
    print(f"{'═'*74}")
    for a, b, winner, loser, prob, is_upset, reason in all_results["Final Four"]:
        tag = upset_tag(is_upset, winner.seed, loser.seed)
        print(f"\n  #{a.seed} {a.name} ({a.region}) vs #{b.seed} {b.name} ({b.region})")
        print(f"  → PICK: {winner.name}  ({fmt(prob)}){tag}")
        if reason:
            print(f"    WHY: {reason}")

    print(f"\n{'═'*74}")
    print("  NATIONAL CHAMPIONSHIP")
    print(f"{'═'*74}")
    for a, b, winner, loser, prob, is_upset, reason in all_results["Championship"]:
        tag = upset_tag(is_upset, winner.seed, loser.seed)
        print(f"\n  #{a.seed} {a.name} ({a.region}) vs #{b.seed} {b.name} ({b.region})")
        print(f"  → PICK: {winner.name}  ({fmt(prob)}){tag}")
        if reason:
            print(f"    WHY: {reason}")

    print(f"\n{'★'*74}")
    print(f"  CHAMPION: #{champion.seed} {champion.name.upper()}")
    print(f"{'★'*74}")

    # Upset summary
    print(f"\n{'═'*74}")
    print("  UPSET PICKS SUMMARY  (your differentiators)")
    print(f"{'═'*74}")
    upsets = []
    for region in ["East", "West", "Midwest", "South"]:
        for round_name, games in all_results[region]:
            for a, b, winner, loser, prob, is_upset, reason in games:
                if is_upset:
                    upsets.append((region, round_name, winner, loser, prob, reason))
    for a, b, winner, loser, prob, is_upset, reason in (
        all_results["Final Four"] + all_results["Championship"]
    ):
        if is_upset:
            upsets.append(("FF/Champ", "", winner, loser, prob, reason))

    for region, rnd, winner, loser, prob, reason in upsets:
        print(f"\n  ⚡ #{winner.seed} {winner.name} over #{loser.seed} {loser.name}")
        print(f"     Round: {rnd} | {region} | Model P(upset): {fmt(prob)}")
        if reason:
            print(f"     {reason}")

    print(f"\n  Total upsets picked: {len(upsets)}")
    print(f"  Champion: {champion.name} (1-seed, West — not the consensus #1 Duke pick)")


if __name__ == "__main__":
    champion, all_results, region_champs = simulate_tournament()
    print_full_output(champion, all_results, region_champs)
