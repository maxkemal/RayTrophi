"""Per-file executed-line report from a NODE_V8_COVERAGE directory."""
import glob, json, os, re, sys
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname


def executed(text, functions):
    # Skip the module body: what matters is the code inside functions that ran,
    # not data tables evaluated on import.
    functions = [f for f in functions
                 if not (f['functionName'] == '' and f['ranges'][0]['startOffset'] == 0)]
    ranges = sorted((r for f in functions for r in f['ranges']), key=lambda r: (r['startOffset'], -r['endOffset']))
    hit = bytearray(len(text))
    for r in ranges:
        hit[r['startOffset']:r['endOffset']] = (b'\x01' if r['count'] else b'\x00') * (r['endOffset'] - r['startOffset'])
    total = run = offset = 0
    for line in text.split('\n'):
        code = line.strip()
        if code and not code.startswith(('//', '/*', '*')):
            total += 1
            lead = len(line) - len(line.lstrip())
            if any(hit[offset + lead:offset + len(line.rstrip())]):
                run += 1
        offset += len(line) + 1
    return run, total


def main(coverage_dir, src_root):
    rows = {}
    for path in glob.glob(os.path.join(coverage_dir, '*.json')):
        for script in json.load(open(path, encoding='utf-8'))['result']:
            if not script['url'].startswith('file:'):
                continue
            local = url2pathname(unquote(urlsplit(script['url']).path))
            rel = os.path.relpath(local, src_root).replace('\\', '/')
            if rel.startswith('..'):
                continue
            with open(local, encoding='utf-8', newline='') as f:
                text = f.read()
            # V8 offsets are UTF-16 units; widen astral characters to match.
            text = re.sub('[\U00010000-\U0010ffff]', '  ', text)
            rows[rel] = executed(text, script['functions'])
    print(json.dumps(dict(sorted(rows.items())), indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
