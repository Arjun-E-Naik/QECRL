"""
Automated Verification Script: Manuscript vs. Verified JSON Outputs & IOP QST Compliance
=======================================================================================
Checks:
  1. Abstract word count <= 300, single paragraph, zero \cite / \ref / \eqref.
  2. Zero broken escape sequences, stray Markdown tokens, or outdated v2/v3 labels.
  3. Exact numerical consistency between LaTeX tables/text and QECRL/results/*.json.
  4. Synchronization check between main.tex and manuscript.tex.
"""

from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
RES_DIR = ROOT / "results"


def check_sync(main_text: str, manu_text: str):
    assert main_text == manu_text, "main.tex and manuscript.tex are out of sync!"
    print("[OK] main.tex and manuscript.tex are identical.")


def check_abstract(tex: str):
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m, "Missing abstract environment!"
    abs_raw = m.group(1).strip()
    assert "\\cite" not in abs_raw, "Citation found inside abstract (forbidden by IOP)!"
    assert "\\ref" not in abs_raw and "\\eqref" not in abs_raw, "Cross-reference found inside abstract (forbidden by IOP)!"
    assert "\n\n" not in abs_raw, "Multiple paragraphs found inside abstract!"
    plain = re.sub(r"\$[^$]*\$", " NUM ", abs_raw)
    plain = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", plain)
    plain = re.sub(r"[{}\\]", " ", plain)
    words = [w for w in plain.split() if w.strip()]
    print(f"[OK] Abstract check: {len(words)} words (limit <= 300), single paragraph, 0 citations/refs.")
    assert len(words) <= 300, f"Abstract exceeds 300 words ({len(words)})!"


def check_iop_structure(tex: str):
    required = [
        r"\documentclass[12pt]{iopjournal}",
        r"\articletype{Paper}",
        r"\usepackage{placeins}",
        r"\FloatBarrier",
        r"\begin{proposition}",
        r"Arjun E Naik",
        r"0009-0001-0681-5396",
        r"bt24csd005@iiitn.ac.in",
        r"Jitendra Tembhurne",
        r"jtembhurne@iiitn.ac.in",
        r"\ack{",
        r"\funding{",
        r"\roles{Arjun E Naik (Student Researcher):",
        r"\data{",
        r"\section*{Competing interests}",
    ]
    for token in required:
        assert token in tex, f"Missing mandatory IOP command: {token}"
    assert "Temburne" not in tex, "Misspelled co-author name 'Temburne' found in manuscript!"
    assert "O(d^6)" not in tex and "d^6" not in tex, "Deprecated O(d^6) complexity found in manuscript!"
    assert "0.0023\\ \\mathrm{MB}" not in tex and "\\mathrm{MB}" not in tex, "Deprecated decimal MB unit found instead of binary MiB!"
    assert "derive exact $O(|c_{uv}|)$ correlated-noise discrepancy bounds" not in tex, "Deprecated Prop 1 'exact discrepancy bounds' wording found!"
    for req_repro in ["scipy.optimize.nnls", "0.20", r"\mathbf{A}_g^{(0)}", "10^{-6}", "small-ridge", "per-window detector-wise FWER-inspired", "miao2026qadapt", "nayak2026iterative", "darmawan2024optimal", "tab:glossary"]:
        assert req_repro in tex, f"Missing reproducibility token in manuscript: {req_repro}"
    for bad in ["\x08", "\x0c", "\\n ", "\\t ext", "\\f rac", "\\r ef", "**", "*pure*", "`", "Existing v2", "prior v2", "v3 architecture"]:
        assert bad not in tex, f"Suspicious broken escape, stray Markdown, or outdated version token found: {repr(bad)}"
    print("[OK] Mandatory IOP QST structure commands present; zero broken escapes or old-version labels.")


def check_refs_and_cites(tex: str, bib_text: str):
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = refs - labels
    assert not missing_refs, f"Undefined LaTeX labels referenced: {missing_refs}"

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cite_blocks = re.findall(r"\\cite\{([^}]+)\}", tex)
    cited = set()
    for blk in cite_blocks:
        for k in blk.split(","):
            cited.add(k.strip())
    missing_cites = cited - bib_keys
    assert not missing_cites, f"Undefined BibTeX keys cited: {missing_cites}"

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for fig in figs:
        fp = PAPER_DIR / fig
        assert fp.is_file(), f"Referenced figure missing: {fp}"
    print(f"[OK] All {len(refs)} \\ref targets, {len(cited)} citations, and {len(figs)} figure files verified.")


def check_numbers_against_json(tex: str):
    checks = []

    # 1. Master benchmark N=30 Table 2 exact checks (d=3,5,7)
    mb = json.loads((RES_DIR / "master_benchmark_n30.json").read_text())
    by_dm = {(r["distance"], r["model"]): r for r in mb}
    for d in (3, 5, 7):
        for m in (
            "Static-MWPM",
            "DGR (Tuned)",
            "Spitz-Corr (Tuned)",
            "EMA-Heuristic (Tuned)",
            "Prior-Only (No RL)",
            "RL-MWPM (LocalQuad)",
            "Oracle-MWPM",
        ):
            r = by_dm[(d, m)]
            s_ler = f"{r['mean_ler']:.5f}"
            assert s_ler in tex, f"Missing exact N=30 master LER {s_ler} for d={d}, {m}"
            checks.append(s_ler)

    # 2. d=9 LER exact error counts & means
    d9 = json.loads((RES_DIR / "master_d9_n20.json").read_text())
    for row in d9:
        s_ler = f"{row['mean_ler']:.5f}"
        err_tok = f"{row['logical_errors']}/5\\mathrm{{M}}"
        assert s_ler in tex and err_tok in tex, f"Missing d=9 LER/count ({s_ler}, {err_tok}) for {row['model']}"
        checks.append(s_ler)

    # 3. Support recovery Table 1 & Scalability Table 3
    nn = json.loads((RES_DIR / "nnls_recovery_and_scalability.json").read_text())
    for k in ("2", "3"):
        for s in ("nnls", "l1_nnls", "elastic_net", "nn_sbl"):
            row = nn["support_recovery"]["by_k_d5_W250"][k][s]
            tok = f"{row['solve_ms']:.2f}"
            assert tok in tex, f"Missing Table 1 solve_ms {tok} for k={k}, {s}"
            checks.append(tok)
    for d in ("3", "5", "7", "9"):
        val = f"{nn['scalability'][d]['upgraded_total_ms']:.2f}"
        assert val in tex, f"Missing RL-MWPM outer latency {val} ms for d={d}"
        checks.append(val)

    # 4. Option B LocalQuad-Cov Table 5 & Ablation N=30 Table 4
    ob = json.loads((RES_DIR / "option_b_localquad_cov_n30.json").read_text())
    for exp in ob["experiments"]:
        tok = f"{exp['summary']['RL-MWPM (LocalQuad-Cov, 2nd-Order)']['mean_ler']:.5f}"
        assert tok in tex, f"Missing Option B LocalQuad-Cov LER {tok} for {exp['regime']}"
        checks.append(tok)

    ab = json.loads((RES_DIR / "ablation_n30.json").read_text())
    for row in ab:
        tok = f"{row['mean_ler']:.5f}"
        assert tok in tex, f"Missing Table 4 ablation LER {tok} for d={row['distance']}, {row['configuration']}"
        checks.append(tok)

    # 5. Ancilla drift N=15 & Two-sided N=20
    anc = json.loads((RES_DIR / "ancilla_drift_n15.json").read_text())
    for row in anc["summary"]:
        tok = f"{row['mean_ler']:.5f}"
        assert tok in tex, f"Missing ancilla N=15 LER {tok} for {row['model']}"
        checks.append(tok)

    ts = json.loads((RES_DIR / "two_sided_and_inhomogeneous_n20.json").read_text())
    for tok in (f"{ts['mean_phat_rmse_onesided']:.5f}", f"{ts['mean_phat_rmse_twosided']:.5f}"):
        assert tok in tex, f"Missing two-sided RMSE {tok}"
        checks.append(tok)

    # 6. Hardware revision 90k shots exact error counts, discordant vs DGR pairs & independent power bound
    hw = json.loads((RES_DIR / "hardware_revision_summary.json").read_text())
    for row in hw:
        rl_hw = row["decoders"]["RL-MWPM (LocalQuad)"]
        n_new = str(rl_hw["errors"])
        d_s = rl_hw["discordant_vs_static"]
        d_d = rl_hw["discordant_vs_dgr"]
        s_pair = f"$({d_s[0]}, {d_s[1]})$"
        d_pair = f"$({d_d[0]}, {d_d[1]})$"
        assert f"${n_new}$" in tex, f"Missing hardware error count {n_new} for {row['tag']} d={row['distance']}"
        assert s_pair in tex and d_pair in tex, f"Missing hardware discordant pairs ({s_pair}, {d_pair}) for {row['tag']} d={row['distance']}"
        checks.extend([n_new, s_pair, d_pair])
    n_indep = hw[0]["decoders"]["RL-MWPM (LocalQuad)"]["power_analysis"]["n_indep_per_arm_4e4_vs_2e4"]
    assert f"{n_indep:,}".replace(",", "{,}") in tex, f"Missing independent power sample size {n_indep}"

    # 7. Exact randomized fair timings (Table 2 & master JSONs)
    for r in mb:
        if r["distance"] in (3, 5, 7) and r["model"] == "RL-MWPM (LocalQuad)":
            in_tok = f"{r['inner_round_us']:.3f}"
            out_tok = f"{r['outer_python_ms']:.2f}"
            assert in_tok in tex and out_tok in tex, f"Missing RL-MWPM timing {in_tok}/{out_tok} for d={r['distance']}"
            checks.extend([in_tok, out_tok])
    for row in d9:
        if row["model"] in ("Prior-Only (No RL)", "RL-MWPM (LocalQuad)"):
            in_tok = f"{row['inner_round_us']:.3f}"
            out_tok = f"{row['outer_python_ms']:.2f}"
            assert in_tok in tex and out_tok in tex, f"Missing d=9 timing {in_tok}/{out_tok} for {row['model']}"
            checks.extend([in_tok, out_tok])

    # 8. d=9 FWER threshold validation ablation check
    fwer_path = RES_DIR / "d9_fwer_threshold_ablation.json"
    if fwer_path.is_file():
        fw = json.loads(fwer_path.read_text())
        for key in ("FWER_alpha0.05_RL-MWPM", "FWER_alpha0.01_RL-MWPM", "FWER_alpha0.01_Prior-Only"):
            cnt_tok = f"${fw['fwer_results'][key]['logical_errors']}/5\\mathrm{{M}}$"
            assert cnt_tok in tex, f"Missing d=9 FWER ablation count {cnt_tok} for {key}"
            checks.append(cnt_tok)

    # 9. GitHub README.md synchronization check
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    stale_tokens = ["945/5M", "10.79 ms", "14.64 ms", "0.567", "2.83e-5", "2.07e-4", "1.89e-6", "0.944", "3.11e-4", "0.00133", "2.88x", "3.07x", "O(d^6)", "0.0023 MB"]
    found_stale = [tok for tok in stale_tokens if tok in readme_text]
    assert not found_stale, f"Stale metrics found in README.md: {found_stale}"
    for req_tok in ["943/5M", "938/5M", "8.34 ms", "9.59 ms", "2.96e-5", "2.23e-4", "0.402", "O(d^8)", "0.0023 MiB"]:
        assert req_tok in readme_text, f"README.md missing synchronized metric: {req_tok}"
    print(f"[OK] Verified {len(checks)} exact JSON-derived numbers present in manuscript and README.md synced.")


def main():
    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    manu_tex = (PAPER_DIR / "manuscript.tex").read_text(encoding="utf-8")
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    check_sync(main_tex, manu_tex)
    check_abstract(main_tex)
    check_iop_structure(main_tex)
    check_refs_and_cites(main_tex, bib_text)
    check_numbers_against_json(main_tex)
    print("[PASS] All paper consistency and IOP QST compliance checks succeeded.")


if __name__ == "__main__":
    main()
