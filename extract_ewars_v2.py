"""
Extract weekly counts from EDCD EWARS bulletin PDFs (v2).

Each bulletin has a comparison table with 4 numbers per disease:
  previous week | this week | change | same week last year
Header cells say which week/year each column is, so we read those instead of guessing.

Usage:  python extract_ewars_v2.py <folder_with_pdfs>
Writes: ewars_all_observations.csv   (every number found, with its source file/column)
        ewars_weekly_consolidated.csv (one row per Year/Epi_Week; own-bulletin value preferred)
        ewars_source_conflicts.csv   (same week reported differently in different bulletins)
"""
import re, sys, glob, os
import pandas as pd
from pypdf import PdfReader

CANON = {"age": "AGE", "sari": "SARI", "cholera": "Cholera", "dengue": "Dengue",
         "kalaazar": "Kala azar", "malaria": "Malaria", "malariavivax": "Malaria Vivax",
         "malariafalciparum": "Malaria Falciparum", "scrubtyphus": "Scrub Typhus",
         "entericfever": "Enteric Fever", "influenzalikeillness": "Influenza Like Illness"}
NAMES = (r"(AGE|SARI|Cholera|Dengue|Kala\s*azar|Malaria\s+Vivax|Malaria\s+Falciparum|Malaria|"
         r"Scrub\s+Typhus|Enteric\s+Fever|Influenza\s+Like\s+Illness)")
NUM = r"(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)"
ROW_LONG = re.compile(r"Number of\s+(?:Confirm(?:ed)?\s+)?" + NAMES + r"\s+Cases\s+Reported\s+" + NUM, re.I)
ROW_SHORT = re.compile(r"(?<![A-Za-z])" + NAMES + r"\s+" + NUM + r"(?!\d)", re.I)
HEAD = re.compile(r"EWARS Weekly Bulletin\s+Week\s+(\d{1,2}),\s*(\d{4})")
HEAD_FALLBACK = re.compile(r"Week\s+(\d{1,2}),\s*(\d{4})")
PREV = re.compile(r"Week\s+(\d{1,2}),\s*(\d{4})\s*\(\s*Previous\s*Week\s*\)", re.I)
LAST = re.compile(r"Week\s+(\d{1,2}),\s*(\d{4})\s*\(\s*Last\s*Year\s*Same\s*Week\s*\)", re.I)


def canon(name):
    return CANON[re.sub(r"\s+", "", name).lower()]


def parse(path):
    text = " ".join((p.extract_text() or "") for p in PdfReader(path).pages)
    text = re.sub(r"\s+", " ", text)
    h = HEAD.search(text) or HEAD_FALLBACK.search(text)
    if not h:
        return None, "week/year header not found"
    this_key = (int(h.group(2)), int(h.group(1)))
    pm, lm = PREV.search(text), LAST.search(text)
    prev_key = (int(pm.group(2)), int(pm.group(1))) if pm else None
    last_key = (int(lm.group(2)), int(lm.group(1))) if lm else None

    vals = {}
    for rx in (ROW_LONG, ROW_SHORT):
        for m in rx.finditer(text):
            d = canon(m.group(1))
            if d not in vals:
                vals[d] = tuple(int(x) for x in m.groups()[1:])
    if "Malaria" not in vals and "Malaria Vivax" in vals and "Malaria Falciparum" in vals:
        vals["Malaria"] = tuple(a + b for a, b in zip(vals["Malaria Vivax"], vals["Malaria Falciparum"]))
    table_def = ("psc_header" if "Probable/Suspect/Confirm" in text else
                 "long_form_confirmed" if ROW_LONG.search(text) else "short_form")
    out = {"this": this_key, "prev": prev_key, "last": last_key, "vals": vals, "table_def": table_def}
    core = ["AGE", "SARI", "Cholera", "Dengue", "Kala azar", "Malaria"]
    missing = [d for d in core if d not in vals]
    return out, ("missing: " + ", ".join(missing)) if missing else ""


def main(folder):
    obs, problems = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*.pdf"))):
        name = os.path.basename(f)
        try:
            res, note = parse(f)
        except Exception as ex:
            problems.append((name, f"unreadable: {ex}")); continue
        if res is None:
            problems.append((name, note)); continue
        if note:
            problems.append((name, note))
        for col, idx, key in (("previous_week", 0, res["prev"]), ("this_week", 1, res["this"]),
                              ("last_year_same_week", 3, res["last"])):
            if key is None:
                continue
            for d, v in res["vals"].items():
                if key[1] > 52:      # e.g. "Week 53, 2024" placeholder column (all zeros)
                    continue
                obs.append(dict(Year=key[0], Epi_Week=key[1], disease=d, value=v[idx],
                                source_type=col, source_file=name, table_def=res["table_def"]))
    df = pd.DataFrame(obs)
    df.to_csv("ewars_all_observations.csv", index=False)

    pri = {"this_week": 0, "previous_week": 1, "last_year_same_week": 2}
    df["pri"] = df.source_type.map(pri)
    # conflicts: same week/disease with different values across sources
    g = df.groupby(["Year", "Epi_Week", "disease"]).value.nunique()
    conf = g[g > 1].reset_index()[["Year", "Epi_Week", "disease"]]
    confl = df.merge(conf, on=["Year", "Epi_Week", "disease"]).sort_values(["Year", "Epi_Week", "disease", "pri"])
    confl.drop(columns="pri").to_csv("ewars_source_conflicts.csv", index=False)

    best = df.sort_values("pri").drop_duplicates(["Year", "Epi_Week", "disease"])
    wide = best.pivot(index=["Year", "Epi_Week"], columns="disease", values="value")
    src = best.pivot(index=["Year", "Epi_Week"], columns="disease", values="source_type")
    wide["source_type"] = src.apply(lambda r: "/".join(sorted(set(r.dropna()))), axis=1)
    wide = wide.reset_index()
    wide.to_csv("ewars_weekly_consolidated.csv", index=False)
    print(f"files read OK: {len(glob.glob(os.path.join(folder, '*.pdf'))) - len([p for p in problems if 'unreadable' in p[1]])}")
    print(f"observations: {len(df)}; unique weeks: {len(wide)}; conflicts: {len(conf)}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" ", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
