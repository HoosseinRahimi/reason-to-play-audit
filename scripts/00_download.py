import argparse
import os
import urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download

R = '0c674c3ff19b64a55f3fba6d862f5fb828292b74'
BASE_PATTERNS = ['behavior/**', 'results/behavioral/**']
AUDIT_EXTRA_PATTERNS = [
    'manifest.jsonl.gz',
    'checkpoints/**',
    'results/neural/master_encoding_data.csv',
    'catalog/**',
    'neural/**/*.alignment.json',
]
ARXIV_PDF_URL = 'https://arxiv.org/pdf/2605.08019v1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit-extras', action='store_true',
                    help='Also download master_encoding_data.csv, checkpoints, manifest, .alignment.json sidecars, and paper PDF')
    args = ap.parse_args()
    extras = args.audit_extras or os.environ.get('AUDIT_EXTRAS', '0') == '1'

    patterns = list(BASE_PATTERNS)
    if extras:
        patterns.extend(AUDIT_EXTRA_PATTERNS)

    p = snapshot_download('csbotos/reason-to-play', repo_type='dataset', revision=R,
                          allow_patterns=patterns, local_dir='data', max_workers=4)
    print(p)

    if extras:
        pdf_path = Path('data/paper/2605.08019v1_Reason_to_Play.pdf')
        if not pdf_path.exists():
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            print(f'Downloading {ARXIV_PDF_URL} -> {pdf_path}')
            urllib.request.urlretrieve(ARXIV_PDF_URL, pdf_path)


if __name__ == '__main__':
    main()
