# v1 — Course template (baseline)

**Not my design.** This is the template algorithm handed out in week 1, used unchanged on the
platform from 7 to 16 October 2026 while I learned the rules of the game.

**Rule:** start at a fixed price, then copy the rival's last price (with small random noise).

**Tested on the competition platform** (3 nightly runs, 16 competitions):

| Run | Competitions | Revenue / season | Seats sold / season |
|---|---|---|---|
| 2026-10-07 | 6 | $494 | 27.7 |
| 2026-10-10 | 4 | $1,891 | 79.7 |
| 2026-10-12 | 6 | $212 | 26.3 |

**Lesson:** the rival decides everything. Copying also makes my price identical to his, so the
data cannot separate the effect of my price from his price — regression is impossible.
