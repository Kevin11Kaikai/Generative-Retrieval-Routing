"""Fetch or verify the exact Amazon Beauty archives used for this experiment."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


RAW = Path(__file__).resolve().parent / 'data' / 'beauty' / 'raw'
STANFORD = 'https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/'
UCSD = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon/'
ARCHIVES = {
    'reviews_Beauty_5.json.gz': (
        'e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe',
        (STANFORD, UCSD + 'categoryFilesSmall/'),
    ),
    'meta_Beauty.json.gz': (
        'c7977dc0e0ead14ac7df8c1c6de74da00e4bebfad87a0f0c5763d4c5bc9b53a0',
        (STANFORD, UCSD + 'metaFiles/'),
    ),
}


def verify(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'SHA256 mismatch for {path}: expected {expected}, got {actual}')
    return actual


def prepare(name, verify_only=False):
    destination = RAW / name
    expected, sources = ARCHIVES[name]
    # Preserve any existing local file on mismatch.
    if destination.exists() or verify_only:
        return verify(destination, expected)

    RAW.mkdir(parents=True, exist_ok=True)
    failures = []
    for base_url in sources:
        temporary = None
        try:
            with urlopen(base_url + name, timeout=45) as response:
                with NamedTemporaryFile(dir=RAW, suffix='.partial', delete=False) as out:
                    temporary = Path(out.name)
                    copyfileobj(response, out, length=1024 * 1024)
            digest = verify(temporary, expected)
            temporary.replace(destination)
            return digest
        except (OSError, ValueError) as error:
            failures.append(f'{base_url + name} ({error})')
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f'Could not fetch verified {name} from ' + ', '.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true',
                        help='Check both local archives without network access or file writes.')
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=len(ARCHIVES)) as pool:
        jobs = {name: pool.submit(prepare, name, args.verify_only) for name in ARCHIVES}
        for name, job in jobs.items():
            print('Verified', name, job.result(), flush=True)


if __name__ == '__main__':
    main()
