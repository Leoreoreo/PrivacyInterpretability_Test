"""Refills the generated appendices of REPORT_STAGE1.md (all tables, 30 audit pairs).   python -m pilot.s1.analysis.report"""
import re

from pilot.p3.common import ROOT
from pilot.s1.common import results_dir


def main():
    p = ROOT / "REPORT_STAGE1.md"
    s = p.read_text()
    for name, f in (("tables", "tables.md"), ("audit", "audit_30.md")):
        body = (results_dir() / f).read_text().split("\n", 1)[1].strip()
        body = re.sub(r"^(#+) ", r"#\1 ", body, flags=re.M)
        a, b = f"<!-- generated:{name} -->", f"<!-- end:{name} -->"
        assert s.count(a) == 1 and s.count(b) == 1, name
        s = s[: s.index(a) + len(a)] + "\n\n" + body + "\n\n" + s[s.index(b):]
    p.write_text(s)
    print("refilled the appendices of REPORT_STAGE1.md")


if __name__ == "__main__":
    main()
