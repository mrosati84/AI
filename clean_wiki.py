"""Estrae testo pulito in streaming da un dump XML di Wikipedia (anche da 10+ GB).

Usa `xml.etree.ElementTree.iterparse` svuotando ogni `<page>` subito dopo averlo
processato, così la RAM resta costante (~pochi MB).

Esempio:
    # Estrai i primi 1000 MB (1 GB) di testo pulito
    uv run clean_wiki.py --input enwiki-2026-11-01-p1036546p1040218.xml --out enwiki_clean.txt --max-mb 1000

    # Oppure converti tutto il dump (--max-mb 0)
    uv run clean_wiki.py --input enwiki-2026-11-01-p1036546p1040218.xml --out enwiki_clean.txt
"""

import argparse
import html
import re
import time
import xml.etree.ElementTree as ET

# Regex pre-compilate per pulire velocemente il markup MediaWiki
RE_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
RE_REF = re.compile(r"<ref\b[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
RE_REF_SELF = re.compile(r"<ref\b[^>]*/\s*>", re.IGNORECASE)
RE_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
RE_DROP_LINK = re.compile(
    r"\[\[(?:File|Image|Category|Media|Special|Help|Wikipedia|Portal|Draft|Template):[^\]]*\]\]",
    re.IGNORECASE,
)
RE_WIKILINK_PIPE = re.compile(r"\[\[[^\]|]+\|([^\]]+)\]\]")
RE_WIKILINK = re.compile(r"\[\[([^\]]+)\]\]")
RE_EXT_LINK_LABEL = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
RE_EXT_LINK = re.compile(r"\[https?://[^\]]+\]")
RE_HEADING = re.compile(r"^=+\s*(.*?)\s*=+$", re.MULTILINE)
RE_QUOTES = re.compile(r"'{2,5}")
RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
RE_MULTI_NL = re.compile(r"\n{3,}")
RE_STOP_SECTIONS = re.compile(
    r"\n==\s*(?:References|External links|See also|Further reading|Notes|Bibliography)\s*==.*",
    re.DOTALL | re.IGNORECASE,
)


def clean_wikitext(raw: str) -> str:
    """Rimuove markup MediaWiki lasciando solo prosa leggibile."""
    text = html.unescape(raw)
    text = RE_STOP_SECTIONS.sub("", text)
    text = RE_COMMENT.sub("", text)
    text = RE_REF.sub("", text)
    text = RE_REF_SELF.sub("", text)
    text = RE_TABLE.sub("", text)

    # Rimuove template annidati (fino a 4 livelli)
    for _ in range(4):
        new_text = RE_TEMPLATE.sub("", text)
        if new_text == text:
            break
        text = new_text

    # Rimuove link a file/categorie e trasforma [[Target|Testo]] -> Testo
    for _ in range(2):
        text = RE_DROP_LINK.sub("", text)
    text = RE_WIKILINK_PIPE.sub(r"\1", text)
    text = RE_WIKILINK.sub(r"\1", text)

    text = RE_EXT_LINK_LABEL.sub(r"\1", text)
    text = RE_EXT_LINK.sub("", text)
    text = RE_HTML_TAG.sub("", text)
    text = RE_HEADING.sub(r"\n\1\n", text)
    text = RE_QUOTES.sub("", text)

    # Pulisce righe vuote, elenchi sporchi e spazi multipli
    lines = [RE_MULTI_SPACE.sub(" ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if not line.startswith(("|", "!", "{", "}"))]
    text = "\n".join(lines)
    text = RE_MULTI_NL.sub("\n\n", text).strip()
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Estrae articoli puliti da un dump XML di Wikipedia.")
    parser.add_argument("--input", required=True, help="File .xml di Wikipedia")
    parser.add_argument("--out", default="enwiki_clean.txt", help="File .txt pulito di output")
    parser.add_argument(
        "--max-mb",
        type=float,
        default=0.0,
        help="Ferma l'estrazione dopo N MB di testo pulito (0 = tutto il file)",
    )
    parser.add_argument("--min-chars", type=int, default=300, help="Scarta articoli più corti di N caratteri")
    args = parser.parse_args()

    max_bytes = int(args.max_mb * 1024 * 1024) if args.max_mb > 0 else 0
    written_bytes = 0
    articles = 0
    skipped = 0
    t0 = time.perf_counter()

    title = ""
    ns = ""
    raw_text = ""

    with open(args.out, "w", encoding="utf-8", buffering=1024 * 1024) as f_out:
        for _, elem in ET.iterparse(args.input, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]

            if tag == "title":
                title = elem.text or ""
            elif tag == "ns":
                ns = elem.text or ""
            elif tag == "text":
                raw_text = elem.text or ""
            elif tag == "page":
                # Solo articoli veri (ns == "0"), salta redirect e pagine vuote
                if ns == "0" and raw_text and not raw_text.lstrip().upper().startswith("#REDIRECT"):
                    cleaned = clean_wikitext(raw_text)
                    if len(cleaned) >= args.min_chars:
                        block = f"{title}\n\n{cleaned}\n\n"
                        f_out.write(block)
                        written_bytes += len(block.encode("utf-8"))
                        articles += 1
                    else:
                        skipped += 1
                else:
                    skipped += 1

                # Libera subito la memoria di questo <page>
                elem.clear()
                title = ""
                ns = ""
                raw_text = ""

                if articles > 0 and articles % 500 == 0:
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    mb = written_bytes / (1024 * 1024)
                    print(
                        f"\rArticoli: {articles:,} | Testo pulito: {mb:7.1f} MB | {mb / elapsed:5.1f} MB/s",
                        end="",
                        flush=True,
                    )

                if max_bytes and written_bytes >= max_bytes:
                    break

    elapsed = max(1e-6, time.perf_counter() - t0)
    mb = written_bytes / (1024 * 1024)
    print(
        f"\nCompletato in {elapsed:.1f}s: {articles:,} articoli estratti "
        f"({skipped:,} saltati) -> '{args.out}' ({mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
