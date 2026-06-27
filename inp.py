import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── Generate sample IPL data (replace with: matches = pd.read_csv("matches.csv"), deliveries = pd.read_csv("deliveries.csv")) ──

np.random.seed(42)

teams = ["Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bengaluru",
         "Kolkata Knight Riders", "Delhi Capitals", "Sunrisers Hyderabad",
         "Rajasthan Royals", "Punjab Kings"]

venues = ["Wankhede Stadium", "M. A. Chidambaram Stadium", "Eden Gardens",
          "Arun Jaitley Stadium", "Narendra Modi Stadium", "Chinnaswamy Stadium"]

players = {
    "Mumbai Indians":               ["Rohit Sharma", "Suryakumar Yadav", "Hardik Pandya", "Jasprit Bumrah", "Kieron Pollard"],
    "Chennai Super Kings":          ["MS Dhoni", "Ruturaj Gaikwad", "Ravindra Jadeja", "Devon Conway", "Moeen Ali"],
    "Royal Challengers Bengaluru":  ["Virat Kohli", "Glenn Maxwell", "Faf du Plessis", "Mohammed Siraj", "Dinesh Karthik"],
    "Kolkata Knight Riders":        ["Andre Russell", "Sunil Narine", "Shreyas Iyer", "Venkatesh Iyer", "Pat Cummins"],
    "Delhi Capitals":               ["David Warner", "Rishabh Pant", "Axar Patel", "Kuldeep Yadav", "Prithvi Shaw"],
    "Sunrisers Hyderabad":          ["Heinrich Klaasen", "Pat Cummins", "Travis Head", "Bhuvneshwar Kumar", "Abdul Samad"],
    "Rajasthan Royals":             ["Sanju Samson", "Jos Buttler", "Yashasvi Jaiswal", "Trent Boult", "Shimron Hetmyer"],
    "Punjab Kings":                 ["Shikhar Dhawan", "Liam Livingstone", "Sam Curran", "Arshdeep Singh", "Jonny Bairstow"],
}

seasons = [2020, 2021, 2022, 2023, 2024]

# --- matches dataframe ---
match_records = []
match_id = 1
for season in seasons:
    num_matches = 70
    for _ in range(num_matches):
        t1, t2 = np.random.choice(teams, 2, replace=False)
        winner  = np.random.choice([t1, t2])
        margin_type = np.random.choice(["runs", "wickets"])
        margin = np.random.randint(1, 100) if margin_type == "runs" else np.random.randint(1, 10)
        match_records.append({
            "match_id":    match_id,
            "season":      season,
            "team1":       t1,
            "team2":       t2,
            "winner":      winner,
            "venue":       np.random.choice(venues),
            "margin_type": margin_type,
            "margin":      margin,
            "toss_winner": np.random.choice([t1, t2]),
            "toss_decision": np.random.choice(["bat", "field"]),
        })
        match_id += 1

matches = pd.DataFrame(match_records)

# inject some missing values
matches.loc[np.random.choice(matches.index, 10), "winner"] = np.nan

# --- deliveries dataframe ---
delivery_records = []
for _, match in matches.iterrows():
    teams_in_match = [match["team1"], match["team2"]]
    for batting_team in teams_in_match:
        bowling_team = [t for t in teams_in_match if t != batting_team][0]
        batters = players[batting_team]
        bowlers = players[bowling_team]
        total_balls = np.random.randint(90, 120)
        for ball in range(total_balls):
            batter = np.random.choice(batters)
            bowler = np.random.choice(bowlers)
            runs_off_bat = np.random.choice([0,1,2,3,4,6], p=[0.35,0.30,0.12,0.02,0.14,0.07])
            extras = np.random.choice([0,1], p=[0.92, 0.08])
            delivery_records.append({
                "match_id":     match["match_id"],
                "season":       match["season"],
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "batter":       batter,
                "bowler":       bowler,
                "runs_off_bat": runs_off_bat,
                "extras":       extras,
                "total_runs":   runs_off_bat + extras,
                "is_wicket":    np.random.choice([0, 1], p=[0.95, 0.05]),
                "venue":        match["venue"],
            })

deliveries = pd.DataFrame(delivery_records)

print("Matches shape  :", matches.shape)
print("Deliveries shape:", deliveries.shape)

# ── Step 1: Check and clean matches data ──────────────────────────────────────
print("\nMissing values in matches:")
print(matches.isnull().sum())

# drop rows where winner is missing (can't analyze without result)
matches.dropna(subset=["winner"], inplace=True)
matches.drop_duplicates(inplace=True)
print("Matches after cleaning:", len(matches))

# ── Step 2: Check deliveries data ─────────────────────────────────────────────
print("\nMissing values in deliveries:")
print(deliveries.isnull().sum())

deliveries.drop_duplicates(inplace=True)
print("Deliveries after cleaning:", len(deliveries))

# ── Step 3: Top run scorers ───────────────────────────────────────────────────
top_scorers = (deliveries.groupby("batter")["runs_off_bat"]
                         .sum()
                         .sort_values(ascending=False)
                         .head(10)
                         .reset_index())
top_scorers.columns = ["Player", "Runs"]
print("\nTop 10 Run Scorers:\n", top_scorers)

# ── Step 4: Most successful teams (wins) ──────────────────────────────────────
team_wins = matches["winner"].value_counts().reset_index()
team_wins.columns = ["Team", "Wins"]
print("\nTeam Wins:\n", team_wins)

# ── Step 5: Venue-wise average score ──────────────────────────────────────────
venue_score = (deliveries.groupby(["match_id", "venue"])["total_runs"]
                         .sum()
                         .reset_index()
                         .groupby("venue")["total_runs"]
                         .mean()
                         .sort_values(ascending=False)
                         .reset_index())
venue_score.columns = ["Venue", "Avg Score"]
print("\nVenue-wise Avg Score:\n", venue_score)

# ── Step 6: Season-wise total runs ────────────────────────────────────────────
season_runs = deliveries.groupby("season")["total_runs"].sum().reset_index()
season_runs.columns = ["Season", "Total Runs"]
print("\nSeason-wise Runs:\n", season_runs)

# ── Step 7: Top wicket takers ─────────────────────────────────────────────────
top_wickets = (deliveries[deliveries["is_wicket"] == 1]
                         .groupby("bowler")["is_wicket"]
                         .sum()
                         .sort_values(ascending=False)
                         .head(10)
                         .reset_index())
top_wickets.columns = ["Bowler", "Wickets"]
print("\nTop 10 Wicket Takers:\n", top_wickets)

# ── Step 8: Toss impact - did toss winner win the match? ──────────────────────
matches["toss_win_match"] = matches["toss_winner"] == matches["winner"]
toss_impact = matches["toss_win_match"].value_counts()
print("\nToss Winner Won Match:\n", toss_impact)

# ── Step 9: Visualizations ────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 2, figsize=(16, 18))
fig.suptitle("IPL Data Analysis Dashboard", fontsize=18, fontweight="bold")

# Chart 1 - Top Run Scorers (horizontal bar)
axes[0, 0].barh(top_scorers["Player"][::-1], top_scorers["Runs"][::-1], color="steelblue", edgecolor="none")
axes[0, 0].set_title("Top 10 Run Scorers (All Seasons)")
axes[0, 0].set_xlabel("Total Runs")
axes[0, 0].grid(axis="x", linestyle="--", alpha=0.5)

# Chart 2 - Team Wins (bar chart)
axes[0, 1].bar(team_wins["Team"], team_wins["Wins"], color="coral", edgecolor="none")
axes[0, 1].set_title("Most Successful Teams (Wins)")
axes[0, 1].set_xlabel("Team")
axes[0, 1].set_ylabel("Number of Wins")
axes[0, 1].tick_params(axis="x", rotation=45)
axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

# Chart 3 - Season-wise Runs (line chart)
axes[1, 0].plot(season_runs["Season"], season_runs["Total Runs"],
                marker="o", color="green", linewidth=2, markersize=8)
axes[1, 0].set_title("Season-wise Total Runs")
axes[1, 0].set_xlabel("Season")
axes[1, 0].set_ylabel("Total Runs")
axes[1, 0].grid(axis="y", linestyle="--", alpha=0.5)

# Chart 4 - Venue Avg Score (bar chart)
axes[1, 1].barh(venue_score["Venue"][::-1], venue_score["Avg Score"][::-1], color="mediumpurple", edgecolor="none")
axes[1, 1].set_title("Venue-wise Average Score per Match")
axes[1, 1].set_xlabel("Average Total Runs")
axes[1, 1].grid(axis="x", linestyle="--", alpha=0.5)

# Chart 5 - Top Wicket Takers (bar chart)
axes[2, 0].bar(top_wickets["Bowler"], top_wickets["Wickets"], color="tomato", edgecolor="none")
axes[2, 0].set_title("Top 10 Wicket Takers (All Seasons)")
axes[2, 0].set_xlabel("Bowler")
axes[2, 0].set_ylabel("Wickets")
axes[2, 0].tick_params(axis="x", rotation=45)
axes[2, 0].grid(axis="y", linestyle="--", alpha=0.5)

# Chart 6 - Toss Impact (pie chart)
axes[2, 1].pie(toss_impact.values,
               labels=["Toss Winner Won", "Toss Winner Lost"],
               autopct="%1.1f%%", startangle=90,
               colors=["steelblue", "lightgray"])
axes[2, 1].set_title("Toss Impact on Match Result")

plt.tight_layout()
plt.savefig("ipl_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nChart saved as ipl_dashboard.png")

# ── Step 10: Key Insights ─────────────────────────────────────────────────────

print("\n===== IPL KEY INSIGHTS =====")
print(f"Total Matches Analysed : {len(matches)}")
print(f"Total Deliveries       : {len(deliveries):,}")
print(f"Total Runs Scored      : {deliveries['total_runs'].sum():,}")
print(f"Top Run Scorer         : {top_scorers.iloc[0]['Player']}  ({top_scorers.iloc[0]['Runs']} runs)")
print(f"Most Successful Team   : {team_wins.iloc[0]['Team']}  ({team_wins.iloc[0]['Wins']} wins)")
print(f"Top Wicket Taker       : {top_wickets.iloc[0]['Bowler']}  ({top_wickets.iloc[0]['Wickets']} wickets)")
print(f"Highest Scoring Venue  : {venue_score.iloc[0]['Venue']}  (avg {venue_score.iloc[0]['Avg Score']:.0f} runs)")
toss_pct = toss_impact[True] / toss_impact.sum() * 100
print(f"Toss Winner Won Match  : {toss_pct:.1f}% of the time")