"""
generate_report.py
===================
The last step of the pipeline: given a brand-new article, print a readable
"News Impact Report" — company, predicted class (Spike / Neutral / Crash),
confidence, per-class probabilities, why the model said so, and a short summary.

    python generate_report.py --title "Nvidia beats earnings estimates" \
        --content "Nvidia reported..." --source CNBC

    python generate_report.py --title "..." --published "2026-08-20T19:30"
    python generate_report.py --title "..." --content-file article.txt --abstractive

This is the CLI twin of dashboard.py: both call the SAME two functions, so the
report and the web page can never disagree.

  * classification -> event_model.explain()   (which wraps predict_news)
  * summary        -> summarize.summarize_article()

WHAT CHANGED FROM THE FIRST VERSION (worth knowing if you read the old file)
---------------------------------------------------------------------------
It used to load `impact_classifier.joblib` and embed the article with
sentence-transformers MiniLM. Both are gone. The 384-dim embedding overfit on
~4k events, and TF-IDF plus pre-event market context measured *better* while
installing nothing heavy — so the production model is `artifacts/event_model.joblib`
and this script now speaks to that. See TECHNOLOGIES.md.

ON TIMESTAMPS — this is not cosmetic
------------------------------------
`--published` is New York local time and it changes the answer, because it decides
which trading session the prediction is about. An article at 19:30 is after the
16:00 close, so it is attributed to the NEXT session, not the one that just ended.
Leave it out and "now" is used.

HONEST READING OF THE CONFIDENCE NUMBER
---------------------------------------
Below ~0.55 the model is not reliably better than guessing, so the report says
LOW CONFIDENCE instead of pretending. And most real headlines come back Neutral,
which is correct: only ~22% of events are not Neutral. A report full of Neutrals
is the model working, not the model failing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

ABSTAIN_BELOW = 0.55
BAR_W = 28


def _bar(p: float, width: int = BAR_W) -> str:
    filled = int(round(p * width))
    return "█" * filled + "·" * (width - filled)


def build_report(title: str, content: str = "", source: str = "unknown",
                 published: dt.datetime | None = None,
                 backend: str = "auto", width: int = 78) -> str:
    """Assemble the whole report as one printable string."""
    import event_model as em
    import pipeline_lib as pl
    from summarize import summarize_article

    res, drivers = em.explain(title, content, top=8, source=source,
                              published=published)

    company = pl.TICKER_NAME.get(res["ticker"], res["ticker"])
    label = res["label"]
    conf = res["confidence"]
    low = conf < ABSTAIN_BELOW

    L = ["=" * width,
         "NEWS IMPACT REPORT".center(width),
         "=" * width,
         f"Headline   : {title.strip()}",
         f"Source     : {source}",
         f"Published  : {(published or dt.datetime.now()).strftime('%Y-%m-%d %H:%M')} "
         f"New York ({res['bucket'].replace('_', ' ')})",
         f"Company    : {company}  [{res['ticker']}]"
         + ("  <- no company in title, scored as market-wide news"
            if res["target_type"] == "market_spy" else ""),
         f"Reaction measured on session : {res['session']}"
         + ("   (published after the 16:00 close, so this is the NEXT session)"
            if res["bucket"] == "after_hours" else ""),
         "",
         "-" * width,
         f"PREDICTED IMPACT : {label.upper()}"
         + ("   ** LOW CONFIDENCE — treat as no signal **" if low else ""),
         f"CONFIDENCE       : {conf * 100:.1f}%",
         "-" * width,
         ""]

    for cls in ("Spike", "Neutral", "Crash"):
        p = res["proba"].get(cls, 0.0)
        L.append(f"  {cls:<8} {_bar(p)}  {p * 100:5.1f}%"
                 + ("   <-" if cls == label else ""))
    L.append("")

    if res.get("ambiguous_alias"):
        L += [f'  NOTE: "{res["ambiguous_alias"]}" is an ambiguous name (the company vs.',
              f'  the ordinary word), so it was scored as market-wide SPY news rather',
              f'  than {res["ambiguous_ticker"]}. Pass --content, or include a word like',
              f'  "shares" / "stock" / "revenue", to get the company-level call.', ""]

    if not res.get("has_market_context"):
        L += ["  NOTE: no pre-publication market context for this ticker on that date,",
              "  so the prediction is text-only and weaker than the reported scores.", ""]

    drivers = [(f, w) for f, w in drivers if abs(w) > 1e-6]
    if drivers:
        L.append(f"WHAT DROVE THIS CALL (linear member, toward '{label}')")
        for f, w in drivers:
            L.append(f"  {'+' if w > 0 else '-'} {f:<34} {w:+.3f}")
        L.append("")

    L += ["SUMMARY", "  " + (summarize_article(title, content, backend=backend)
                             or "(no body text supplied)"), ""]

    try:
        b, _ = em.load_serving()
        cv = b["cv"]
        L += ["-" * width,
              f"Model: {b['trained_on_events']:,} events "
              f"({b['date_range'][0]} .. {b['date_range'][1]}).  "
              f"{cv['n_folds']}-fold forward CV:",
              f"  accuracy  {cv['accuracy']:.4f}  (always-Neutral baseline "
              f"{cv['accuracy_baseline']:.4f})",
              f"  macro-F1  {cv['macro_f1']:.4f}  (baseline "
              f"{cv['macro_f1_baseline']:.4f})",
              "  On the strictest ex-ante subset (pre-market/after-hours only, with",
              "  outcome-reporting headlines removed) macro-F1 is 0.4419 — that is the",
              "  honest figure for forecasting a move BEFORE it happens. Not investment",
              "  advice.",
              "=" * width]
    except Exception:
        pass

    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(
        description="Print a News Impact Report for one article.")
    ap.add_argument("--title", required=True)
    ap.add_argument("--content", default="", help="article body (optional but helps)")
    ap.add_argument("--content-file", help="read the body from a text file instead")
    ap.add_argument("--source", default="unknown")
    ap.add_argument("--published", help="New York local time, ISO: 2026-08-20T19:30. "
                                       "Decides which trading session this is about.")
    ap.add_argument("--abstractive", action="store_true",
                    help="use the BART summarizer instead of the extractive one "
                         "(downloads ~1.6 GB on first run)")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")

    content = args.content
    if args.content_file:
        with open(args.content_file, encoding="utf-8", errors="replace") as fh:
            content = fh.read()

    published = None
    if args.published:
        try:
            published = dt.datetime.fromisoformat(args.published)
        except ValueError:
            sys.exit(f"--published is not ISO format: {args.published!r}\n"
                     f"Try 2026-08-20T19:30")

    import os

    import event_model as em
    if not os.path.exists(em.MODEL_PATH):
        sys.exit("No trained model at artifacts/event_model.joblib.\n"
                 "Run this first:  python event_model.py")

    print(build_report(args.title, content, args.source, published,
                       backend="abstractive" if args.abstractive else "auto"))


if __name__ == "__main__":
    main()
