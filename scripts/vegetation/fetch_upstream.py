"""Fetch the pinned ProcThreeTree commit and three.js into tests/vegetation_fixtures/local/upstream."""
import base64, hashlib, io, json, os, subprocess, tarfile, urllib.request

PTT_URL = 'https://github.com/SamG-Coder/ProcThreeTree.git'
PTT_SHA = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
THREE_VERSION = '0.187.0'
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'tests', 'vegetation_fixtures', 'local', 'upstream'))


def git(*args):
    subprocess.run(['git', *args], check=True)


def main():
    ptt = os.path.join(ROOT, 'ptt')
    if not os.path.isdir(ptt):
        git('clone', '--filter=blob:none', '--no-checkout', PTT_URL, ptt)
        git('-C', ptt, 'sparse-checkout', 'set', 'src', 'docs/phenology')
    git('-C', ptt, '-c', 'advice.detachedHead=false', 'checkout', PTT_SHA)
    three = os.path.join(ROOT, 'three')
    if not os.path.isdir(three):
        meta = json.load(urllib.request.urlopen('https://registry.npmjs.org/three/' + THREE_VERSION))
        data = urllib.request.urlopen(meta['dist']['tarball']).read()
        algo, want = meta['dist']['integrity'].split('-', 1)
        if base64.b64encode(hashlib.new(algo, data).digest()).decode() != want:
            raise SystemExit('three: integrity mismatch')
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for member in tar.getmembers():
                if not member.isfile() or '/' not in member.name:
                    continue
                path = os.path.abspath(os.path.join(three, member.name.split('/', 1)[1]))
                if not path.startswith(three + os.sep):
                    raise SystemExit('three: unsafe path ' + member.name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'wb') as out:
                    out.write(tar.extractfile(member).read())
    print(ROOT)


if __name__ == '__main__':
    main()
