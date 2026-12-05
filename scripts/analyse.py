"""Analyse the synthetic ticket dataset and produce charts and a findings table.

Usage:
    python scripts/analyse.py
Reads data/tickets.csv, writes charts to outputs/ and prints the key findings.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PINK, MID, LIGHT, INK, MUTED = "#e0457b", "#f08bb0", "#f9d3e2", "#3d2f2e", "#8a7a78"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#d9cfcc",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "tickets.csv", parse_dates=["opened"])
    total = len(df)

    # 1. Pareto: which requests drive the volume?
    sub = df["subcategory"].value_counts()
    cum = sub.cumsum() / total * 100
    fig, ax = plt.subplots(figsize=(9, 4.6))
    colours = [PINK if c <= 62 else LIGHT for c in cum]
    ax.bar(sub.index, sub.values, color=colours)
    ax.set_ylabel("Tickets")
    ax.set_title("Where the volume comes from (Pareto)", loc="left", color=INK, fontweight="bold")
    ax.tick_params(axis="x", rotation=60)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax2 = ax.twinx()
    ax2.plot(sub.index, cum.values, color=INK, marker="o", markersize=3, linewidth=1.2)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative %")
    ax2.spines["top"].set_visible(False)
    save(fig, "01-pareto.png")

    # 2. Channel mix
    ch = df["channel"].value_counts(normalize=True).mul(100)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(ch.index[::-1], ch.values[::-1], color=[LIGHT, LIGHT, MID, PINK][-len(ch):])
    for y, v in enumerate(ch.values[::-1]):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of contacts")
    ax.set_title("How people contact the desk", loc="left", color=INK, fontweight="bold")
    save(fig, "02-channel-mix.png")

    # 3. When demand peaks (weekday x hour)
    df["weekday"] = df["opened"].dt.day_name().str[:3]
    df["hour"] = df["opened"].dt.hour
    order = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    heat = (df.pivot_table(index="weekday", columns="hour", values="ticket_id", aggfunc="count")
            .reindex(order).fillna(0) / df["opened"].dt.normalize().nunique() * 5)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    im = ax.imshow(heat.values, aspect="auto", cmap="RdPu")
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks(range(len(heat.columns)), [f"{h}:00" for h in heat.columns], rotation=45)
    ax.set_title("When demand peaks (average tickets per hour)", loc="left", color=INK, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025)
    save(fig, "03-demand-heatmap.png")

    # 4. Self-service opportunity: volume vs effort, coloured by candidate
    g = df.groupby(["subcategory", "self_service_candidate"]).agg(
        tickets=("ticket_id", "count"),
        median_minutes=("minutes_to_resolve", "median"),
        returned=("returned_for_info", "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for cand, colour, label in [(True, PINK, "Self-service candidate"), (False, "#c9bebb", "Needs an analyst")]:
        s = g[g["self_service_candidate"] == cand]
        ax.scatter(s["tickets"], s["median_minutes"], s=s["tickets"] / 12, color=colour, alpha=0.85,
                   label=label, edgecolor="white")
    for _, r in g.nlargest(6, "tickets").iterrows():
        ax.annotate(r["subcategory"], (r["tickets"], r["median_minutes"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Tickets in 6 months")
    ax.set_ylabel("Median minutes to resolve")
    ax.set_title("Quick wins: high volume, simple, repeatable", loc="left", color=INK, fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "04-self-service-opportunity.png")

    # 5. Reassignment hotspots
    re = df.groupby("category")["reassigned"].mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh(re.index, re.values, color=[PINK if v > 25 else LIGHT for v in re.values])
    for y, v in enumerate(re.values):
        ax.text(v + 0.8, y, f"{v:.0f}%", va="center", color=INK)
    ax.set_xlabel("% of tickets reassigned")
    ax.set_title("Where tickets bounce between teams", loc="left", color=INK, fontweight="bold")
    save(fig, "05-reassignment.png")

    # Findings
    cand = df[df["self_service_candidate"]]
    top_share = (sub.head(9).sum() / total) * 100
    phone_cand = cand[cand["channel"] == "Phone"]
    hours_saved = phone_cand["minutes_to_resolve"].sum() / 60 * 0.4 / 6  # if 40% shift, per month
    summary = {
        "Tickets analysed": f"{total:,}",
        "Period": f"{df['opened'].min():%d %b %Y} to {df['opened'].max():%d %b %Y}",
        "Share of contacts by phone": f"{ch.get('Phone', 0):.0f}%",
        "Top 9 request types, share of volume": f"{top_share:.0f}%",
        "Self-service candidates, share of volume": f"{len(cand) / total * 100:.0f}%",
        "Phone requests returned for missing info (candidates)": f"{phone_cand['returned_for_info'].mean() * 100:.0f}%",
        "Analyst hours a month released if 40% of candidate phone requests move to self-service": f"{hours_saved:,.0f}",
        "Busiest hour": f"{df['hour'].value_counts().idxmax()}:00",
        "Category with most reassignment": f"{re.idxmax()} ({re.max():.0f}%)",
    }
    lines = ["| Finding | Result |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in summary.items()]
    (OUT / "findings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
