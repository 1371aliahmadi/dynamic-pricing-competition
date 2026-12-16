"""Summarise my platform results per competition -> data/platform_competitions.csv.

Needs the raw nightly downloads (duopoly_competition_details.csv per run), which are not
published here because they contain other teams' names:
    python analysis/platform_summary.py path/to/results   # results/<run-date>/duopoly_competition_details.csv
"""
import sys
from pathlib import Path
import pandas as pd, numpy as np, glob, os
VER = {'2026-10-07':'v1','2026-10-10':'v1','2026-10-12':'v1','2026-10-17':'v2','2026-10-19':'v2','2026-10-21':'v3',
       '2026-10-24':'v4','2026-10-31':'v5','2026-11-02':'v5','2026-11-04':'v5','2026-11-07':'v5','2026-11-09':'v5'}
rows = []
ROOT = Path(__file__).resolve().parents[1]
for f in sorted(Path(sys.argv[1]).glob('*/duopoly_competition_details.csv')):
    run = f.parent.name
    df = pd.read_csv(f)
    df['rev'] = df.price * df.demand
    s = df.groupby(['competition_id', 'selling_season']).agg(rev=('rev', 'sum'), sold=('demand', 'sum'),
                                                              avg_price=('price', 'mean'))
    c = s.groupby('competition_id').agg(seasons=('rev', 'size'), revenue_per_season=('rev', 'mean'),
                                        seats_per_season=('sold', 'mean'), sold_out_share=('sold', lambda x: (x >= 80).mean()))
    c['run_date'] = run; c['version'] = VER[run]
    rows.append(c.reset_index())
out = pd.concat(rows)
out = out[['run_date', 'version', 'competition_id', 'seasons', 'revenue_per_season', 'seats_per_season', 'sold_out_share']].round(3)
out.to_csv(ROOT / 'data' / 'platform_competitions.csv', index=False)
g = out.groupby(['run_date', 'version']).agg(competitions=('competition_id', 'size'), revenue_per_season=('revenue_per_season', 'mean'),
                                             seats_per_season=('seats_per_season', 'mean'), sold_out_share=('sold_out_share', 'mean')).round(2)
print(g.to_string())
