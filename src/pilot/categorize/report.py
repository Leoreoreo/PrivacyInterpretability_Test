"""Refills the generated appendix of REPORT_CATEGORIZE.md (all tables).   $PY -m pilot.categorize.report"""
import re

from pilot.categorize.common import ROOT, results_dir


def main():
    p = ROOT / "REPORT_CATEGORIZE.md"
    s = p.read_text()
    body = re.sub(r"^(#+) ", r"#\1 ", (results_dir() / "tables.md").read_text().split("\n", 1)[1].strip(), flags=re.M)
    a, b = "<!-- generated:tables -->", "<!-- end:tables -->"
    assert s.count(a) == 1 and s.count(b) == 1
    p.write_text(s[: s.index(a) + len(a)] + "\n\n" + body + "\n\n" + s[s.index(b):])
    print("refilled the appendix of REPORT_CATEGORIZE.md")


if __name__ == "__main__":
    main()
