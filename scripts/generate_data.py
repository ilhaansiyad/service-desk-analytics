"""Generate a synthetic service desk ticket dataset.

Every record is invented. The shape mirrors a typical NHS-style IT service desk
(categories, channels, sites, working hours) so the analysis is realistic,
but no real organisation's data is used.

Usage:
    python scripts/generate_data.py
Writes data/tickets.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = "2026-01-05"
END = "2026-06-30"
ROOT = Path(__file__).resolve().parent.parent

# category, subcategory, weight, median minutes to resolve, self-service candidate
CATALOGUE = [
    ("Accounts", "Password reset", 18, 9, True),
    ("Accounts", "Account unlock", 9, 8, True),
    ("Accounts", "MFA re-registration", 6, 14, False),
    ("Access", "Shared mailbox access", 7, 22, True),
    ("Access", "Shared drive / SharePoint access", 6, 25, True),
    ("Access", "Application access", 5, 35, True),
    ("Starters & leavers", "New starter set-up", 5, 55, True),
    ("Starters & leavers", "Leaver account removal", 3, 20, True),
    ("Devices", "Laptop fault", 6, 95, False),
    ("Devices", "Printer / scanner", 5, 40, False),
    ("Devices", "Device non-compliant (Intune)", 4, 45, False),
    ("Email", "Mailbox full", 4, 18, False),
    ("Email", "Calendar / delegate issue", 3, 30, False),
    ("Software", "Software install request", 5, 60, True),
    ("Software", "Clinical system error", 6, 75, False),
    ("Network", "VPN / remote access", 4, 35, False),
    ("Network", "Wi-Fi connectivity", 3, 40, False),
]

SITES = [f"Site {c}" for c in "ABCDEFGHIJKLMNOPQR"]  # 18 fictional sites
SITE_WEIGHTS = np.array([14, 11, 9, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2], dtype=float)
CHANNELS = ["Phone", "Email", "Portal", "Walk-in"]
HOURS = list(range(8, 18))
HOUR_P = np.array([6, 13, 11, 8, 6, 8, 11, 9, 6, 3], dtype=float)
HOUR_P /= HOUR_P.sum()


def main() -> None:
    rng = np.random.default_rng(SEED)
    days = pd.bdate_range(START, END)
    weights = np.array([c[2] for c in CATALOGUE], dtype=float)
    weights /= weights.sum()
    site_p = SITE_WEIGHTS / SITE_WEIGHTS.sum()

    rows = []
    ticket_no = 100000
    for day in days:
        # Mondays are busier; volume drifts slightly upward over time
        base = 72 + (12 if day.dayofweek == 0 else 0) + (day - days[0]).days * 0.03
        for _ in range(rng.poisson(base)):
            cat_i = rng.choice(len(CATALOGUE), p=weights)
            category, sub, _, median, self_serve = CATALOGUE[cat_i]

            # Arrival time: peaks at 9am and 2pm
            hour = int(rng.choice(HOURS, p=HOUR_P))
            minute = int(rng.integers(0, 60))
            opened = day + pd.Timedelta(hours=hour, minutes=minute)

            # Before self-service: most contacts arrive by phone
            channel = rng.choice(CHANNELS, p=[0.78, 0.12, 0.0, 0.10])
            resolve = max(2, rng.lognormal(np.log(median), 0.55))
            returned = rng.random() < (0.30 if channel == "Phone" and self_serve else 0.12)
            reassigned = rng.random() < (0.35 if category in ("Software", "Network", "Devices") else 0.12)
            fcr = (not reassigned) and resolve < 20 and rng.random() < 0.85

            rows.append({
                "ticket_id": f"INC{ticket_no}",
                "opened": opened,
                "channel": channel,
                "category": category,
                "subcategory": sub,
                "site": rng.choice(SITES, p=site_p),
                "priority": rng.choice(["P2", "P3", "P4"], p=[0.06, 0.74, 0.20]),
                "minutes_to_resolve": round(resolve, 1),
                "reassigned": reassigned,
                "returned_for_info": returned,
                "first_contact_resolution": fcr,
                "self_service_candidate": self_serve,
            })
            ticket_no += 1

    df = pd.DataFrame(rows).sort_values("opened")
    out = ROOT / "data" / "tickets.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic tickets to {out}")


if __name__ == "__main__":
    main()
