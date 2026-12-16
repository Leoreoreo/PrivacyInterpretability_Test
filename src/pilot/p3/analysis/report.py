"""Refills the two generated appendices of REPORT_PILOT3.md (all tables, 30 audit pairs).   python -m pilot.p3.analysis.report"""
import re

from pilot.p3.common import ROOT

RES = ROOT / "results" / "pilot3"


def main():
    p = ROOT / "REPORT_PILOT3.md"
    s = p.read_text()
    for name, f in (("tables", "tables.md"), ("audit", "audit_30.md")):
        body = (RES / f).read_text().split("\n", 1)[1].strip()          # without the file's own title
        body = re.sub(r"^(#+) ", r"#\1 ", body, flags=re.M)              # one heading level down
        a, b = f"<!-- generated:{name} -->", f"<!-- end:{name} -->"
        assert s.count(a) == 1 and s.count(b) == 1, name
        s = s[: s.index(a) + len(a)] + "\n\n" + body + "\n\n" + s[s.index(b):]
    p.write_text(s)
    print("refilled the appendices of REPORT_PILOT3.md")


if __name__ == "__main__":
    main()
