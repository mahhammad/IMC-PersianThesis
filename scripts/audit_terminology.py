#!/usr/bin/env python3
"""Index controlled terminology by source location and flag explicitly banned forms."""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("id", "file", "line", "column", "surface")
TRANSLATION = str.maketrans({"ي": "ی", "ك": "ک", "ى": "ی"})
# Leave mathematical / printed text searchable, but exclude comments and metadata.
META = re.compile(r"\\(?:label|(?:[A-Za-z]*cite[A-Za-z]*)(?:\[[^\]]*\])?|(?:eq|auto|page|C|c)?ref|url)\*?\{[^{}]*\}|(?<!\\)%.*")
# Preserve punctuation boundaries and accommodate common Persian plural and ezafe forms.
SUFFIX = r"(?:[‌ ]?(?:هایی|های|ها)|[‌]?(?:ای|ی))?ٔ?"
BOUNDARY = r"[\w\u200c\u064b-\u065f]"

def variants(value):
    return [v.strip() for v in value.split(";") if v.strip()]

def mask_metadata(line):
    return META.sub(lambda m: " " * len(m.group()), line).translate(TRANSLATION)

def term_pattern(forms, inflect=True):
    alternatives = []
    for form in sorted(set(forms), key=len, reverse=True):
        form = form.translate(TRANSLATION)
        ending = SUFFIX if inflect and re.search(r"[\u0600-\u06ff]$", form) else ""
        alternatives.append(re.escape(form) + ending)
    return re.compile(r"(?<!" + BOUNDARY + r")(?:" + "|".join(alternatives) + r")(?!" + BOUNDARY + r")", re.IGNORECASE)

def read_terms(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("Empty glossary or duplicate term IDs")
    return rows

def file_name(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)

def run(terms, sources, output, checks, quiet):
    patterns = [(r["id"], term_pattern([r["persian"], *variants(r["variants"])]),
        term_pattern(variants(r["forbidden"]), False) if r["forbidden"] else None) for r in terms]
    hits, flags = [], []
    for path in sources:
        name = file_name(path)
        # One-based column in Unicode code points; not UTF-8 bytes.
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            visible = mask_metadata(line)
            for identifier, index, forbidden in patterns:
                for m in index.finditer(visible):
                    hits.append((identifier, name, number, m.start() + 1, line[m.start():m.end()]))
                if forbidden is not None:
                    for m in forbidden.finditer(visible):
                        flags.append((identifier, name, number, m.start() + 1, line[m.start():m.end()]))
    hits.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(hits)
    elif not quiet:
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(hits)
    for identifier, path, line, col, surface in flags:
        print(f"{path}:{line}:{col}: {identifier}: {surface}", file=sys.stderr)
    print(f"{len(terms)} terms, {len({x[0] for x in hits})} observed IDs, "
          f"{len(hits)} matches, {len(flags)} forbidden-form matches.", file=sys.stderr)
    return int(checks and bool(flags))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", type=Path, help="Defaults to chapter 1 and chapter 2")
    parser.add_argument("--lexicon", type=Path, default=ROOT / "tex" / "terminology.tsv")
    parser.add_argument("--term", action="append", help="Limit to term IDs (repeatable)")
    parser.add_argument("--output", type=Path, help="Write the occurrence index as UTF-8 TSV")
    parser.add_argument("--check", action="store_true", help="Exit nonzero on explicit forbidden forms")
    parser.add_argument("--quiet", action="store_true", help="Only print flags and summary")
    args = parser.parse_args()
    terms = read_terms(args.lexicon)
    if args.term:
        unknown = set(args.term) - {r["id"] for r in terms}
        if unknown:
            parser.error(f"Unknown term IDs: {', '.join(sorted(unknown))}")
        terms = [r for r in terms if r["id"] in args.term]
    sources = args.sources or [ROOT / "tex" / f"chapter{i}.tex" for i in (1, 2)]
    return run(terms, sources, args.output, args.check, args.quiet)

if __name__ == "__main__":
    sys.exit(main())
