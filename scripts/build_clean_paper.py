# Clean Paper Generator & Packager for QECRL (IOP QST)
from pathlib import Path
import shutil
import zipfile

def main():
    root = Path(__file__).resolve().parent.parent
    paper_dir = root / "paper"
    main_tex = paper_dir / "main.tex"
    manuscript_tex = paper_dir / "manuscript.tex"
    if main_tex.exists():
        shutil.copyfile(main_tex, manuscript_tex)
        print(f"Synchronized {main_tex} -> {manuscript_tex}")

    # Build clean submission archive (source + figures + class)
    bundle_path = paper_dir / "qst_submission_package.zip"
    include_files = [
        "main.tex",
        "manuscript.tex",
        "references.bib",
        "iopjournal.cls",
        "orcid.pdf",
        "latexmkrc",
    ]
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in include_files:
            p = paper_dir / fname
            if p.is_file():
                zf.write(p, arcname=fname)
        fig_dir = paper_dir / "figures"
        if fig_dir.is_dir():
            for fig in sorted(fig_dir.glob("*.png")):
                zf.write(fig, arcname=f"figures/{fig.name}")
    print(f"Packaged submission bundle: {bundle_path}")

if __name__ == "__main__":
    main()
