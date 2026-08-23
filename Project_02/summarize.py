"""
summarize.py
=============
Summarizes a single article on demand (used by generate_report.py when producing
the final "News Impact Report" for a Spike/Crash prediction — you don't want to
pre-summarize all ~48k articles, only the ones that actually get reported on).

TWO BACKENDS, AND WHY EXTRACTIVE IS THE DEFAULT
-----------------------------------------------
`summarize_article()` runs the extractive summarizer unless you explicitly ask for
`backend="abstractive"`. The extractive path is not a stub or a fallback — it is
the path this project actually runs on.

  1. EXTRACTIVE (default, always available) - TF-IDF centroid scoring with
     sklearn, which is already a hard dependency. Selects the sentences that best
     represent the document instead of generating new text.

     For financial news this is a smaller downgrade than it sounds. News is
     written inverted-pyramid, so the lead sentences already carry the summary,
     and an extractive method cannot hallucinate a number — which matters more
     here than fluency. It never invents an earnings figure that isn't in the
     source.

     Sentence score = 0.55 * cosine(sentence, document centroid)
                    + 0.30 * title-term overlap
                    + 0.15 * lead-position bonus
     Selected sentences are returned in ORIGINAL document order so the result
     reads as prose rather than as a ranked list.

  2. ABSTRACTIVE (opt in) - sshleifer/distilbart-cnn-12-6, a distilled BART
     fine-tuned for summarization, ~3x faster and ~2x smaller than
     facebook/bart-large-cnn at close to the same quality. Writes new sentences.

     It is opt-in for two measured reasons, not out of caution:

     (a) It downloads ~1.2 GB of weights on first call. A report generator should
         not start pulling files off the network the first time someone runs it.
     (b) transformers 5.x REMOVED the "summarization" pipeline task. On the
         installed 5.15.0, `pipeline("summarization", ...)` raises
         `KeyError: Unknown task summarization`, and there is no
         text2text-generation task to fall back to either. So this module drives
         the tokenizer and `model.generate()` directly, which still works. If you
         copy the old pipeline() idiom from a tutorial here, it will fail.

     Long-article handling: BART's encoder caps out around 1024 tokens (~700-800
     words). Longer articles are split into ~600-word chunks, each summarized
     independently, then the chunk summaries are concatenated and summarized ONE
     more time ("summarize the summaries") to fold them into a single coherent
     paragraph rather than a stitched list of fragments.

Both transformers (5.15.0) and torch (2.13.0+cpu) ARE installed in this
environment. They are simply not on the critical path: the classifier does not use
them at all, and the summary is presentation, not prediction.

PORTED FROM assessment_11/ai_news_summarization_colab.ipynb
----------------------------------------------------------
That notebook's approach is what `summarize_csv()` implements here: same model
(facebook/bart-large-cnn), same length settings (130/30), same batching, same
"merge the Unnamed overflow columns back into content" repair, same skip rule for
rows under 20 characters.

One thing had to change to make it run OUTSIDE Colab. The notebook calls

    summarizer = pipeline("summarization", model=MODEL_NAME, device=device)

which works on Colab because Colab ships transformers 4.x. On the transformers
5.15.0 installed here that raises `KeyError: Unknown task summarization` — the
task was removed from the pipeline registry in 5.x, and there is no
text2text-generation task to fall back to either. So `_load()` below tries
pipeline() first (fast path on Colab / any 4.x env) and falls back to driving
AutoTokenizer + model.generate() directly, which behaves identically and works on
both. Nothing else about the notebook's logic needed changing.
"""
from __future__ import annotations

import re
from functools import lru_cache

CHUNK_WORDS = 600

# facebook/bart-large-cnn is the notebook's choice: pretrained on CNN/DailyMail,
# i.e. exactly news-style summarization, so no fine-tuning is needed. ~1.6 GB.
MODEL_NAME = "facebook/bart-large-cnn"
# The lighter swap the notebook suggests for slow runs: ~3x faster, ~2x smaller.
LIGHT_MODEL = "sshleifer/distilbart-cnn-12-6"

# Summary length, matching the notebook.
MAX_SUMMARY_LEN = 130
MIN_SUMMARY_LEN = 30
BATCH_SIZE = 8

# Sentence boundary: ., ! or ? followed by whitespace and a capital/quote/digit.
# The negative lookbehind skips the common abbreviations that otherwise split a
# sentence in half — "Mr. Smith", "U.S. stocks", "$1.2B in Q3 vs. Q2".
_ABBREV = (r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bInc)(?<!\bCorp)(?<!\bCo)"
           r"(?<!\bLtd)(?<!\bJr)(?<!\bSr)(?<!\bSt)(?<!\bvs)(?<!\bU\.S)(?<!\bU\.K)"
           r"(?<!\be\.g)(?<!\bi\.e)(?<!\bapprox)(?<!\best)(?<!\bNo)(?<!\bFig)")
_SENT_RX = re.compile(_ABBREV + r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9$])")

_WORD_RX = re.compile(r"[a-z0-9']+")
_STOP = frozenset("""
a an the and or but if while of to in on at by for with from as is are was were be
been being it its this that these those there here he she they them his her their
we you i not no nor so than then too very can will just don should now s t d ll m
o re ve y about after all also any because before between both did do does doing
down during each few further had has have having how into more most other our out
over own same some such through under until up what when where which who whom why
""".split())


# ─────────────────────────────────────────────────────────────────────────────
# shared helpers
# ─────────────────────────────────────────────────────────────────────────────
def _chunk(text: str, chunk_words: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)]


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    """Split prose into sentences, dropping fragments too short to be useful.

    Also splits on newlines first, because scraped article bodies frequently drop
    the final period of a paragraph and would otherwise glue two paragraphs into
    one giant "sentence".
    """
    out = []
    for para in re.split(r"[\r\n]+", text or ""):
        para = para.strip()
        if not para:
            continue
        for s in _SENT_RX.split(para):
            s = s.strip()
            if len(s.split()) >= min_words:
                out.append(s)
    return out


def _norm(s: str) -> str:
    """Lowercase, collapse whitespace, normalise the quotes scrapers mangle."""
    s = (s or "").translate(str.maketrans("‘’“”–—",
                                          "''\"\"--"))
    return re.sub(r"\s+", " ", s).strip().lower()


def strip_title_prefix(title: str, content: str) -> str:
    """Drop a leading copy of the headline (and its ' | CNN Business' tail) off
    the body.

    Needed because this project's scraped `content` very often starts with
    `"<headline> | <section>"` and then runs straight into the first sentence with
    NO period in between. The sentence splitter therefore cannot separate them, so
    the headline ends up glued to sentence 1 — and since it matches the title
    perfectly it scores highest and the "summary" is just the headline again.

    Conservative: only fires when the body genuinely opens with the title.
    """
    content = (content or "").strip()
    t = _norm(title)
    if len(t) < 15 or not content:
        return content

    # walk the body building the same normalised form until it covers the title
    head = _norm(content[:len(title) + 60])
    if not head.startswith(t):
        return content

    # cut at the raw character offset whose normalised prefix first covers the title
    for i in range(len(t), len(content)):
        if len(_norm(content[:i])) >= len(t):
            rest = content[i:].lstrip()
            # then drop a "| CNN Business"-style separator + section name
            rest = re.sub(r"^[|–—-]\s*(?:[A-Z][\w.&']*\s?){1,4}", "",
                          rest).lstrip()
            return rest or content
    return content


# ─────────────────────────────────────────────────────────────────────────────
# 2. extractive backend — no heavy dependencies
# ─────────────────────────────────────────────────────────────────────────────
def summarize_extractive(title: str, content: str, n_sentences: int = 3,
                         max_chars: int = 600) -> str:
    """TF-IDF centroid extractive summary. Always available.

    Returns up to `n_sentences` sentences in their original order, capped at
    roughly `max_chars` characters.
    """
    content = (content or "").strip()
    content = strip_title_prefix(title, content)
    sents = split_sentences(content)

    if not sents:
        return (title or "").strip()
    if len(sents) <= n_sentences:
        return " ".join(sents)[:max_chars].strip()

    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                              max_features=20000)
        X = vec.fit_transform(sents)
    except ValueError:
        # every sentence was stop words only
        return " ".join(sents[:n_sentences])[:max_chars].strip()

    # (a) similarity to the document centroid — rows are already L2-normalised by
    # TfidfVectorizer, so a dot product IS the cosine.
    centroid = np.asarray(X.mean(axis=0))
    cnorm = np.linalg.norm(centroid)
    if cnorm > 0:
        centroid = centroid / cnorm
    central = (X @ centroid.T).ravel()
    central = central / central.max() if central.max() > 0 else central

    # (b) title-term overlap — a headline states the topic, so sentences sharing
    # its content words are the ones on topic.
    twords = {w for w in _WORD_RX.findall((title or "").lower())
              if w not in _STOP and len(w) > 2}
    if twords:
        overlap = np.array([
            len(twords & {w for w in _WORD_RX.findall(s.lower()) if w not in _STOP})
            / len(twords) for s in sents])
    else:
        overlap = np.zeros(len(sents))

    # (c) lead bias — news is inverted-pyramid, so earlier is more important.
    position = 1.0 - np.arange(len(sents)) / len(sents)

    score = 0.55 * central + 0.30 * overlap + 0.15 * position

    picked, used = [], 0
    for i in np.argsort(-score):
        s = sents[i]
        if used + len(s) > max_chars and picked:
            continue
        picked.append(int(i))
        used += len(s) + 1
        if len(picked) >= n_sentences:
            break

    return " ".join(sents[i] for i in sorted(picked)).strip()


# ─────────────────────────────────────────────────────────────────────────────
# 2. abstractive backend — the notebook's model, opt-in only
# ─────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=2)
def _load(model_name: str = MODEL_NAME):
    """Return a callable summarizer, preferring pipeline() when it exists.

    Returns (kind, obj) where kind is "pipeline" or "manual".

    On Colab (transformers 4.x) the notebook's `pipeline("summarization", ...)`
    works and is used as-is. On transformers 5.x that task no longer exists, so we
    fall back to AutoTokenizer + AutoModelForSeq2SeqLM + .generate(), which
    produces the same output. GPU is used automatically when available, exactly as
    the notebook does with `device = 0 if torch.cuda.is_available() else -1`.
    """
    import torch

    try:
        from transformers import pipeline
        device = 0 if torch.cuda.is_available() else -1
        return "pipeline", pipeline("summarization", model=model_name, device=device)
    except (KeyError, ValueError):
        # transformers >= 5: "summarization" was removed from the pipeline registry
        pass

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return "manual", (tok, model)


def summarize_batch(texts: list[str], model_name: str = MODEL_NAME,
                    max_length: int = MAX_SUMMARY_LEN,
                    min_length: int = MIN_SUMMARY_LEN,
                    batch_size: int = BATCH_SIZE, progress: bool = True) -> list[str]:
    """Summarize many texts. This is the batched path the notebook uses.

    Batching is what makes a few thousand articles practical: the per-call
    overhead of generate() dominates for single short documents.
    """
    import torch

    kind, obj = _load(model_name)
    out: list[str] = []

    rng = range(0, len(texts), batch_size)
    if progress:
        try:
            from tqdm.auto import tqdm
            rng = tqdm(rng, desc="Summarizing")
        except ImportError:
            pass

    for start in rng:
        batch = texts[start:start + batch_size]
        if kind == "pipeline":
            res = obj(batch, max_length=max_length, min_length=min_length,
                      do_sample=False, truncation=True)
            out.extend(r["summary_text"].strip() for r in res)
        else:
            tok, model = obj
            enc = tok(batch, truncation=True, max_length=1024, padding=True,
                      return_tensors="pt").to(model.device)
            with torch.no_grad():
                ids = model.generate(**enc, max_length=max_length,
                                     min_length=min_length, num_beams=4,
                                     length_penalty=2.0, no_repeat_ngram_size=3,
                                     early_stopping=True)
            out.extend(s.strip() for s in
                       tok.batch_decode(ids, skip_special_tokens=True))
    return out


def summarize_abstractive(title: str, content: str,
                          max_length: int = MAX_SUMMARY_LEN,
                          min_length: int = MIN_SUMMARY_LEN,
                          model_name: str = MODEL_NAME) -> str:
    """One article, abstractive. Raises ImportError if transformers/torch missing."""
    content = (content or "").strip()
    if not content:
        return title or ""

    chunks = _chunk(content)
    if len(chunks) == 1:
        return summarize_batch(chunks, model_name, max_length, min_length,
                               progress=False)[0]

    # summarize each chunk, then summarize the summaries into one paragraph
    parts = summarize_batch(chunks, model_name, max_length, min_length,
                            progress=False)
    return summarize_batch([" ".join(parts)], model_name, max_length,
                           min_length, progress=False)[0]


# ─────────────────────────────────────────────────────────────────────────────
# 3. whole-CSV mode — the notebook's end-to-end job
# ─────────────────────────────────────────────────────────────────────────────
def repair_overflow_columns(df):
    """Merge Excel/CSV 'Unnamed: N' overflow columns back into `content`.

    Straight from the notebook, and it is needed for the same reason here: an
    unescaped comma inside an article body pushes the tail of that body into extra
    columns. Dropping them would silently lose text, so they are re-joined instead.
    """
    extra = [c for c in df.columns if str(c).startswith("Unnamed")]
    if not extra:
        return df
    import pandas as pd

    def merge_row(row):
        parts = [str(row[c]) for c in extra if pd.notna(row[c])]
        base = str(row["content"]) if pd.notna(row.get("content")) else ""
        return (base + " " + " ".join(parts)).strip() if parts else row.get("content")

    df = df.copy()
    df["content"] = df.apply(merge_row, axis=1)
    print(f"  merged {len(extra)} overflow column(s) back into `content`")
    return df.drop(columns=extra)


def build_input_text(row) -> str:
    """title + description + content, skipping missing pieces."""
    parts = [str(row.get(c, "")) for c in ("title", "description", "content")]
    return " ".join(p for p in parts if p and p.lower() != "nan").strip()


def summarize_csv(in_path: str, out_path: str = None, backend: str = "extractive",
                  model_name: str = MODEL_NAME, limit: int = None,
                  batch_size: int = BATCH_SIZE, min_chars: int = 20):
    """Add a `summary` column to a news CSV and save it.

    backend="extractive"  CPU, no downloads, seconds for thousands of rows
    backend="abstractive" the notebook's BART path; wants a GPU

    Rows with under `min_chars` of text keep their original text, since there is
    nothing to compress — the notebook does the same.
    """
    import pandas as pd

    df = pd.read_csv(in_path, low_memory=False)
    df = repair_overflow_columns(df)
    if limit:
        df = df.head(limit).copy()
    print(f"  {len(df):,} rows from {in_path}")

    text = df.apply(build_input_text, axis=1).fillna("")
    long_enough = text.str.len() >= min_chars
    print(f"  {(~long_enough).sum():,} row(s) too short to summarize — kept as-is")

    summaries = text.copy()
    idx = text.index[long_enough]

    titles = (df["title"].fillna("") if "title" in df.columns
              else pd.Series("", index=df.index))

    if backend == "abstractive":
        got = summarize_batch(text.loc[idx].tolist(), model_name,
                              batch_size=batch_size)
        summaries.loc[idx] = got
    else:
        # Extractive gets the BODY only, with the title passed separately as the
        # scoring signal. Feeding it title+body (which is right for BART, since
        # the model needs the headline as context) would make the headline itself
        # the top-scoring "sentence" and the summary would just echo it.
        body = df.apply(lambda r: " ".join(
            str(r.get(c, "")) for c in ("description", "content")
            if str(r.get(c, "")).strip().lower() not in ("", "nan")), axis=1)
        summaries.loc[idx] = [summarize_extractive(titles.loc[i], body.loc[i])
                              for i in idx]

    df["summary"] = summaries.values
    out_path = out_path or in_path.replace(".csv", "_with_summary.csv")
    df.to_csv(out_path, index=False)
    print(f"  saved {out_path}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# public entry point
# ─────────────────────────────────────────────────────────────────────────────
def summarize_article(title: str, content: str, max_length: int = MAX_SUMMARY_LEN,
                      min_length: int = MIN_SUMMARY_LEN, backend: str = "auto") -> str:
    """Summarize one article.

    backend="auto"        extractive (default — no network, no model download)
    backend="extractive"  same thing, stated explicitly
    backend="abstractive" facebook/bart-large-cnn; downloads on first use

    "auto" deliberately does NOT try the neural model first. Reaching for it
    triggers a ~1.6 GB download on a machine where the extractive path is already
    good enough, and a report generator should not silently start pulling weights
    off the network the first time someone runs it.
    """
    content = (content or "").strip()
    if not content:
        return (title or "").strip()

    if backend == "abstractive":
        return summarize_abstractive(title, content, max_length, min_length)
    return summarize_extractive(title, content)


def which_backend(backend: str = "auto") -> str:
    """Reports which backend summarize_article() would use, without running it."""
    if backend != "abstractive":
        return "extractive (TF-IDF centroid, no downloads)"
    try:
        import transformers                 # noqa: F401
        import torch                        # noqa: F401
        return f"abstractive ({MODEL_NAME})"
    except ImportError as e:
        return f"abstractive requested but unavailable ({e.name} missing)"


if __name__ == "__main__":
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Summarize one article, or add a `summary` column to a CSV.")
    ap.add_argument("--csv", help="input CSV with title/description/content columns")
    ap.add_argument("--out", help="output CSV path (default: <input>_with_summary.csv)")
    ap.add_argument("--backend", choices=["extractive", "abstractive"],
                    default="extractive",
                    help="extractive = CPU, no download (default). "
                         "abstractive = BART, downloads ~1.6 GB, wants a GPU.")
    ap.add_argument("--light", action="store_true",
                    help=f"use {LIGHT_MODEL} instead of {MODEL_NAME}")
    ap.add_argument("--limit", type=int, help="only process the first N rows")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                    help="lower this to 4 or 2 on CUDA out-of-memory")
    args = ap.parse_args()

    model = LIGHT_MODEL if args.light else MODEL_NAME

    if args.csv:
        print(f"backend: {args.backend}" +
              (f" ({model})" if args.backend == "abstractive" else ""))
        summarize_csv(args.csv, args.out, backend=args.backend, model_name=model,
                      limit=args.limit, batch_size=args.batch_size)
        sys.exit(0)

    print(f"default backend : {which_backend()}")
    print(f"if asked for it : {which_backend('abstractive')}\n")

    demo_title = "Nvidia beats earnings expectations on data-center demand"
    demo_content = (
        "Nvidia reported fourth-quarter revenue of $22.1 billion on Wednesday, up "
        "265% from a year earlier and ahead of the $20.6 billion analysts polled by "
        "LSEG had expected. "
        "The company said data-center revenue reached $18.4 billion, more than "
        "quadrupling year over year as cloud providers continued to buy its H100 "
        "accelerators. "
        "Shares rose about 9% in extended trading following the release. "
        "Chief Executive Jensen Huang said demand for accelerated computing is "
        "surging across every industry and that the company is ramping supply of its "
        "next-generation Blackwell architecture. "
        "Gaming revenue, once Nvidia's largest segment, came in at $2.9 billion, "
        "roughly flat sequentially. "
        "For the current quarter Nvidia guided to $24.0 billion in revenue, plus or "
        "minus 2%, again above consensus. "
        "The results cement Nvidia's position as the primary beneficiary of the "
        "generative-AI buildout, though executives cautioned that supply of "
        "high-bandwidth memory remains a constraint into the second half."
    )
    print("EXTRACTIVE (default):")
    print(" ", summarize_article(demo_title, demo_content))

    if args.backend == "abstractive":
        print(f"\nABSTRACTIVE — {model} (downloads on first run):")
        print(" ", summarize_abstractive(demo_title, demo_content,
                                         model_name=model))
    else:
        print("\n(add --backend abstractive to also run the neural summarizer,")
        print(" or --csv <file> to summarize a whole news CSV)")
