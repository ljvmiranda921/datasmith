import argparse
import time
from pathlib import Path

import httpx
from tqdm import tqdm

_BOOKS_DIR = Path("grammar_books")
_USER_AGENT = "grounding-synthetic-data/0.1 (+research)"

GRAMMARS: dict[str, str] = {
    # Czech
    "ces_FSICzechBasicCourse_PublicDomain": "https://www.livelingua.com/fsi/Czech%20-%20Basic%20Course%20-%20Manual.pdf",
    # Tagalog
    "tgl_FSITagalogHeadstartStudentText_PublicDomain": "https://fsi-languages.yojik.eu/languages/FSI/Tagalog/Headstart/Headstart%20for%20the%20Philippines.pdf",
    "tgl_FSITagalogHeadstartCulturalNotes_PublicDomain": "https://fsi-languages.yojik.eu/languages/FSI/Tagalog/Headstart/DLI%20Headstart%20for%20the%20Philippines%20Cultural%20Notes.pdf",
    # Cebuano
    "ceb_PeaceCorpsCebuanoLanguagePacket_PublicDomain": "https://www.livelingua.com/peace-corps/Cebuano/Cebuano%20Language%20Packet.pdf",
    "ceb_PeaceCorpsCebuano_PublicDomain": "https://www.livelingua.com/peace-corps/Cebuano/Peace%20Corps%20Cebuano.pdf",
    "ceb_BisayanGrammarAndNotes_PublicDomain": "https://ia601601.us.archive.org/27/items/bisayangrammarno00romurich/bisayangrammarno00romurich.pdf",
    # Swahili
    "swh_ElementarySwahili_CCBYSA40": "https://nulib-oer.github.io/swahili/files/mwangi_swahili.pdf",
    "swh_SwahiliLearnersReferenceGrammar_OpenAccess": "https://files.eric.ed.gov/fulltext/ED455681.pdf",
    # Yoruba
    "yor_YorubaGrammarSketch_OpenAccess": "https://afranaphproject.afranaphdatabase.com/images/stories/downloads/casefiles/YorubaGS.pdf",
    "yor_AnalysisOfYorubaWithEnglish_OpenAccess": "https://cos.northeastern.edu/wp-content/uploads/2018/09/Jolaade-Okanlawon-An-Analysis-of-Yoruba-with-English.pdf",
    # Kikuyu
    "kik_BasicSketchGrammarOfGikuyu_CCBYNC30": "https://www.ruf.rice.edu/~reng/kik/sketch.pdf",
    "kik_GikuyuNiKioigire_OpenAccess": "https://files.eric.ed.gov/fulltext/ED265733.pdf",
}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Download clean-license grammar-book PDFs into grammar_books/. Filenames follow iso3_title_license.pdf so build_grammar_index.py can pick up the language code from the prefix. Skips files that already exist.")
    parser.add_argument("--output_dir", type=Path, default=_BOOKS_DIR, help="Directory to save the PDFs into.")
    parser.add_argument("--only", nargs="+", default=None, help="Only download entries whose stem starts with one of these prefixes (e.g., 'ceb' or 'kik_BasicSketch'). Useful for retrying a single failure.")
    parser.add_argument("--overwrite", action="store_true", help="Re-download files that already exist.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    entries = GRAMMARS.items()
    if args.only:
        entries = [
            (s, u) for s, u in entries if any(s.startswith(p) for p in args.only)
        ]

    t0 = time.perf_counter()
    n_done, n_skipped, n_failed = 0, 0, 0
    with httpx.Client(
        follow_redirects=True,
        timeout=60.0,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        for stem, url in entries:
            out = args.output_dir / f"{stem}.pdf"
            if out.exists() and not args.overwrite:
                print(f"skip   {out} (exists)")
                n_skipped += 1
                continue
            try:
                download(client, url, out)
                n_done += 1
            except Exception as e:
                print(f"FAILED {stem}: {e}")
                n_failed += 1

    elapsed = time.perf_counter() - t0
    print(
        f"\nDone in {elapsed:.1f}s — {n_done} downloaded, {n_skipped} skipped, {n_failed} failed"
    )


def download(client: httpx.Client, url: str, out: Path):
    tmp = out.with_suffix(out.suffix + ".part")
    with client.stream("GET", url) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with (
            open(tmp, "wb") as f,
            tqdm(
                total=total, unit="B", unit_scale=True, desc=out.name, leave=False
            ) as bar,
        ):
            for chunk in r.iter_bytes(chunk_size=64 * 1024):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(out)
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"Got {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
