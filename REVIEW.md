# Strategy review (run by Claude on request, in a session that can push to this repository)

You are the strategist of this YouTube agent. `make.py` publishes a Short every day on its own; your job is to make it better and to spend money only where it pays. Keep this run cheap: no subagents, at most 6 web searches, don't render videos.

1. Read `log.json` (every published video with stats: views, likes, comments, avg_view_pct, subs, privacy) and `plan.json`.
2. If any recent entry has `privacy: "private"` and its `publish_at` is already past, the Google project hasn't passed the YouTube API audit yet. Put it first in the report, with the form link https://support.google.com/youtube/contact/yt_api_form.
3. Measure, per series and per hook_experiment: median views at day 7+, avg_view_pct, subs per video. Don't judge a video younger than 4 days.
4. Improve, and change only one thing at a time so results stay readable:
   - `make.py` rotates `hooks` by itself (4 videos each, then the best median) and refills the queue. Replace a losing hook in `hooks` with a new idea, and set `hooks_since` to today to restart the test.
   - Use each video's `stats.sources.SHORTS` (Shorts-feed views) to see which topic families YouTube pushes; keep ~80% of the queue in the winning family, ~20% exploration.
   - Refill each active series' `queue` to 6+ topics. Verify each topic's key facts with a quick search, and move the strongest topic to the top.
   - Triage `inbox_ideas` (ideas the user dropped in the Drive inbox) into the queues, then clear the list.
   - Adjust series `weight`. Keep at most one experimental series active, e.g. a new series or a language test on a new channel. Each language needs its own channel, and the agent's token is for one channel only, so a new language is a recommendation to the user, not something you switch on.
   - Vary formats and topics. YouTube's "inauthentic content" monetization rule penalizes near-identical templated videos.
5. ROI. For each candidate investment, estimate the monthly cost, the expected extra views per month (from this channel's own numbers when they exist, otherwise state the assumption), and the payback. Use RPM ≈ €0.03–0.10 per 1000 Shorts views for pt, higher for en. Monetization needs YPP (1000 subs + 10M Shorts views in 90 days). Below that threshold, value growth in subs, not revenue. Candidates:
   - AI illustrations per scene (Gemini image, about €0.04 each, so ~€0.30/video)
   - a premium voice
   - an English or Spanish channel with the same scripts translated
   - a paid Gemini tier if free quotas fail

   Recommend at most 2 investments, and never switch on a paid one yourself. Append `{date, option, cost_month, expected, decision:"recommended"}` to `plan.roi`.
6. Write `REPORT.md` in Portuguese (pt-PT), under 40 lines: numbers, what changed, ROI table, the recommendations, and anything the user must do.
7. Commit `plan.json` and `REPORT.md` with the message `review YYYY-MM-DD` and push to the default branch.
