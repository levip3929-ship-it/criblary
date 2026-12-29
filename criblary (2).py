"""CriBlary - a simple IPL stats chatbot.
Run:  pip install streamlit pandas requests
      streamlit run criblary.py
Data: Cricsheet (https://cricsheet.org), downloaded on first run.
"""
import io, os, re, zipfile, difflib
import pandas as pd
import requests
import streamlit as st

URL = "https://cricsheet.org/downloads/ipl_csv2.zip"
BOWLER_WICKETS = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}


def prepare(df):
    df = df[df["innings"] <= 2].copy()  # ignore super overs
    df["year"] = pd.to_datetime(df["start_date"]).dt.year
    for c in ["wides", "noballs"]:
        df[c] = df[c].fillna(0)
    df["faced"] = df["wides"] == 0
    df["legal"] = (df["wides"] == 0) & (df["noballs"] == 0)
    df["conceded"] = df["runs_off_bat"] + df["wides"] + df["noballs"]
    df["wkt"] = df["wicket_type"].isin(BOWLER_WICKETS)
    return df


@st.cache_data(ttl=86400, show_spinner="Loading IPL data...")
def load_data():
    r = requests.get(URL, headers={"User-Agent": "CriBlary/1.0"}, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv") and not n.endswith("_info.csv")]
        if "all_matches.csv" in names:
            names = ["all_matches.csv"]
        frames = [pd.read_csv(z.open(n), low_memory=False) for n in names]
    return prepare(pd.concat(frames, ignore_index=True))


def find_players(text, df):
    """Return dataset names (like 'V Kohli') mentioned in the text, in order."""
    counts = pd.concat([df["striker"], df["bowler"]]).value_counts()
    # exact names as written in the data (e.g. 'r sharma') come first
    exact, rest = [], text.lower()
    for name in sorted(counts.index, key=len, reverse=True):
        pattern = rf"(?<![a-z'-]){re.escape(name.lower())}(?![a-z'-])"
        hit = re.search(pattern, rest) if " " in name else None
        if hit:
            exact.append((hit.start(), name))
            rest = rest[:hit.start()] + "#" * len(name) + rest[hit.end():]
    words = re.findall(r"[a-z'#-]+", rest)
    skip = {"top", "run", "runs", "most", "stats", "vs", "in", "of", "the", "bowling",
            "batting", "wickets", "sixes", "fours", "ipl", "against", "and", "show", "for"}
    surnames = {}
    for name in counts.index:  # most active first
        surnames.setdefault(name.split()[-1].lower(), []).append(name)
    found = [name for _, name in sorted(exact)]
    for i, w in enumerate(words):
        if w in skip or len(w) < 3:
            continue
        key = w if w in surnames else next(iter(difflib.get_close_matches(w, surnames, 1, 0.85)), None)
        if not key:
            continue
        options = surnames[key]
        prev = words[i - 1] if i and words[i - 1] not in skip else ""
        if prev:  # 'rohit sharma' -> initials containing R
            narrowed = [n for n in options if prev[0].upper() in n.split()[0]] if len(prev) > 2 \
                else [n for n in options if n.split()[0].lower() == prev]
            options = narrowed or options
        if options[0] not in found:
            found.append(options[0])
    return found


def batting(df, p):
    d = df[df["striker"] == p]
    if d.empty:
        return f"No batting record for **{p}** here."
    runs = int(d["runs_off_bat"].sum())
    balls = int(d["faced"].sum())
    outs = int((df["player_dismissed"] == p).sum() + (df["other_player_dismissed"] == p).sum())
    per_match = d.groupby("match_id")["runs_off_bat"].sum()
    avg = f"{runs / outs:.2f}" if outs else "-"
    sr = f"{100 * runs / balls:.2f}" if balls else "-"
    return (f"**{p} - batting**\n\n"
            f"- Matches batted: {d['match_id'].nunique()}\n- Runs: {runs}\n"
            f"- Highest: {int(per_match.max())}\n- Average: {avg}\n- Strike rate: {sr}\n"
            f"- 50s / 100s: {int(per_match.between(50, 99).sum())} / {int((per_match >= 100).sum())}\n"
            f"- 4s / 6s: {int((d['runs_off_bat'] == 4).sum())} / {int((d['runs_off_bat'] == 6).sum())}")


def bowling(df, p):
    d = df[df["bowler"] == p]
    if d.empty:
        return f"No bowling record for **{p}** here."
    wkts, balls, runs = int(d["wkt"].sum()), int(d["legal"].sum()), int(d["conceded"].sum())
    econ = f"{6 * runs / balls:.2f}" if balls else "-"
    avg = f"{runs / wkts:.2f}" if wkts else "-"
    best = d.groupby("match_id").agg(w=("wkt", "sum"), r=("conceded", "sum")) \
            .sort_values(["w", "r"], ascending=[False, True]).iloc[0]
    return (f"**{p} - bowling**\n\n"
            f"- Matches bowled: {d['match_id'].nunique()}\n- Wickets: {wkts}\n"
            f"- Overs: {balls // 6}.{balls % 6}\n- Economy: {econ}\n- Average: {avg}\n"
            f"- Best: {int(best.w)}/{int(best.r)}")


def leaders(df, kind, n):
    if kind == "wickets":
        s = df[df["wkt"]].groupby("bowler").size()
    elif kind in ("sixes", "fours"):
        s = df[df["runs_off_bat"] == (6 if kind == "sixes" else 4)].groupby("striker").size()
    else:
        s = df.groupby("striker")["runs_off_bat"].sum()
    rows = [f"{i}. {name} - {int(v)}" for i, (name, v) in enumerate(s.nlargest(n).items(), 1)]
    return f"**Top {len(rows)}: {kind}**\n\n" + "\n".join(rows)


def teams(df, p):
    renamed = {"Royal Challengers Bangalore": "Royal Challengers Bengaluru",
               "Delhi Daredevils": "Delhi Capitals", "Kings XI Punjab": "Punjab Kings",
               "Rising Pune Supergiants": "Rising Pune Supergiant"}
    d = pd.concat([
        df.loc[df["striker"] == p, ["batting_team", "year"]].set_axis(["team", "year"], axis=1),
        df.loc[df["non_striker"] == p, ["batting_team", "year"]].set_axis(["team", "year"], axis=1),
        df.loc[df["bowler"] == p, ["bowling_team", "year"]].set_axis(["team", "year"], axis=1)])
    d["team"] = d["team"].replace(renamed)
    years = {team: ", ".join(map(str, sorted(g["year"].unique())))
             for team, g in d.groupby("team", sort=False)}
    matches = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "player_teams.csv")
    if os.path.exists(path):  # your team list, kept next to this file
        mine = pd.read_csv(path)
        matches = dict(mine.loc[mine["player"] == p, ["team", "matches"]].values)
    rows = []
    for team in dict.fromkeys([*years, *matches]):
        extra = f" ({matches[team]} matches in your file)" if team in matches else ""
        rows.append(f"- {team}: {years.get(team, 'season not known')}{extra}")
    return f"**{p} - IPL teams**\n\n" + "\n".join(rows)


def answer(question, df):
    q = question.lower()
    label = "All seasons"
    year = re.search(r"\b(20\d\d)\b", q)
    if year:
        label = f"IPL {year[1]}"
        df = df[df["year"] == int(year[1])]
        q = q.replace(year[1], "")
    if df.empty:
        return f"I have no data for {label}."

    players = find_players(q, df)
    n = re.search(r"top\s+(\d+)", q)
    n = min(int(n[1]), 25) if n else 5

    if len(players) >= 2:
        a, b = players[:2]
        d = df[(df["striker"] == a) & (df["bowler"] == b)]
        if d.empty:
            a, b = b, a
            d = df[(df["striker"] == a) & (df["bowler"] == b)]
        if d.empty:
            text = "They have not faced each other."
        else:
            outs = int((d["wkt"] & (d["player_dismissed"] == a)).sum())
            text = (f"**{a} vs {b}**\n\n- Runs: {int(d['runs_off_bat'].sum())}\n"
                    f"- Balls: {int(d['faced'].sum())}\n- Dismissals: {outs}")
    elif players:
        p = players[0]
        if re.search(r"team|franchise|played for", q):
            text = teams(df, p)
        elif re.search(r"bowl|wicket|econom", q):
            text = bowling(df, p)
        elif re.search(r"bat|run|strike|six|four|average", q):
            text = batting(df, p)
        else:
            parts = []
            if (df["striker"] == p).any():
                parts.append(batting(df, p))
            if (df["bowler"] == p).any():
                parts.append(bowling(df, p))
            text = "\n\n".join(parts)
    elif re.search(r"top|most|highest|leading|orange|purple", q):
        kind = ("wickets" if re.search(r"wicket|purple|bowler", q)
                else "sixes" if "six" in q else "fours" if "four" in q else "runs")
        text = leaders(df, kind, n)
    else:
        return ("Try: *Virat Kohli batting*, *Bumrah bowling 2024*, "
                "*Kohli vs Bumrah*, or *top 10 wicket takers 2023*.")
    return f"{text}\n\n_{label}_"


def all_player_teams(df):
    """One row per player per team, with the seasons they batted or bowled."""
    renamed = {"Royal Challengers Bangalore": "Royal Challengers Bengaluru",
               "Delhi Daredevils": "Delhi Capitals", "Kings XI Punjab": "Punjab Kings",
               "Rising Pune Supergiants": "Rising Pune Supergiant"}
    cols = ["player", "team", "year"]
    d = pd.concat([df[[who, side, "year"]].set_axis(cols, axis=1) for who, side in
                   [("striker", "batting_team"), ("non_striker", "batting_team"),
                    ("bowler", "bowling_team")]])
    d["team"] = d["team"].replace(renamed)
    d = d.drop_duplicates().sort_values(["player", "year"])
    d["year"] = d["year"].astype(str)
    out = d.groupby(["player", "team"], sort=False)["year"].agg(", ".join).reset_index()
    return out.rename(columns={"year": "seasons"})


def main():
    st.set_page_config(page_title="CriBlary", page_icon="🏏")
    st.title("🏏 CriBlary")
    st.caption("Ask me about IPL stats. Data: Cricsheet.")
    try:
        df = load_data()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.stop()

    st.download_button("Download all players' IPL teams",
                       all_player_teams(df).to_csv(index=False),
                       "player_teams.csv", "text/csv")

    history = st.session_state.setdefault(
        "history", [("assistant", "Hi, I'm CriBlary! Try *top 5 run scorers 2024*.")])
    for role, msg in history:
        st.chat_message(role).markdown(msg)

    if q := st.chat_input("Ask about a player, season or record"):
        st.chat_message("user").markdown(q)
        reply = answer(q, df)
        st.chat_message("assistant").markdown(reply)
        history += [("user", q), ("assistant", reply)]


if __name__ == "__main__":
    main()
