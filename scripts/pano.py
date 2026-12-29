"""Shared agent board helper. The board stays small; finished blocks move to the archive.

  python scripts/pano.py               print the open board (this is all an agent needs to read)
  python scripts/pano.py kapat K2 H1   move the blocks of finished packages to the archive
  python scripts/pano.py ara K2        print archive lines that mention a package (cut to 400 chars)
  python scripts/pano.py boyut         fail when the board is over the size limit
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD = os.path.join(ROOT, "docs", "dev", "AJAN_KOORDINASYON.md")
ARCHIVE = os.path.join(ROOT, "docs", "dev", "AJAN_KOORDINASYON_ARSIV_2026_12.md")
LIMIT = 40 * 1024
LOG_HEADING = "## 5. Günlük"
HEAD = re.compile(r"(TESLIM|GOREV|CEVAP|SORU|NOT):")


def read(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8").replace("\r\n", "\n")


def split_blocks(text):
    """Blocks of the log: each starts at a line with a tag and runs to the next one."""
    blocks = []
    for line in text.split("\n"):
        if HEAD.match(line) or not blocks:
            blocks.append([])
        blocks[-1].append(line)
    return ["\n".join(b).strip("\n") for b in blocks]


def package_of(block):
    """The single package a block belongs to, or None when it covers several or none."""
    first = block.split("\n", 1)[0]
    ordered = re.findall(r"`TESLIM: ?([^`|\s]+)", block)
    if first.startswith("GOREV:"):
        return ordered[0] if len(set(ordered)) == 1 else None
    m = re.match(r"(?:TESLIM|CEVAP|SORU): *([^|\s]+) *(?:\||$|[A-ZÇĞİÖŞÜ])", first)
    return m[1] if m else None


def close(ids):
    raw = read(BOARD)
    head, log = raw.split(LOG_HEADING, 1)
    title, _, body = log.partition("\n")
    keep, moved = [], []
    for block in split_blocks(body):
        (moved if package_of(block) in ids else keep).append(block)
    if not moved:
        return "nothing matched: " + " ".join(ids)
    with open(ARCHIVE, "ab") as f:
        f.write(("\n" + "\n\n".join(moved) + "\n").encode("utf-8"))
    if read(BOARD) != raw:
        return "board changed meanwhile, archive has the blocks; run again"
    text = head + LOG_HEADING + title + "\n\n" + "\n\n".join(b for b in keep if b) + "\n"
    with open(BOARD, "wb") as f:
        f.write(text.encode("utf-8"))
    return f"moved {len(moved)} blocks, board {os.path.getsize(BOARD) // 1024} KB"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("oku", [])
    if cmd == "oku":
        print(read(BOARD))
    elif cmd == "kapat" and args:
        print(close(set(args)))
    elif cmd == "ara" and args:
        for n, line in enumerate(read(ARCHIVE).split("\n"), 1):
            if args[0] in line:
                at = max(0, line.find(args[0]) - 100)
                print(n, line[at:at + 400])
    elif cmd != "boyut":
        sys.exit(__doc__)
    size = os.path.getsize(BOARD)
    if size > LIMIT:
        print(f"BOARD TOO LARGE: {size // 1024} KB > {LIMIT // 1024} KB, close finished packages")
        sys.exit(1)


if __name__ == "__main__":
    main()
