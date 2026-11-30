"""Execute each notebook from a fresh local kernel and verify original artifacts stay unchanged."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/notebooks'
OUT.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument('--start', default='00')
parser.add_argument('--end', default='15', help='Last development notebook to run (two digits; maximum 15).')
parser.add_argument('--offline', action='store_true', help='Block external Python socket connections during execution.')
args = parser.parse_args()
if args.end > '15' or args.start > args.end:
    parser.error('Development verification covers 00-15. Use verify_holdout_notebook.py for the final evaluation.')

def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

protected = []
for folder in ['configs', 'data/raw', 'data/processed', 'reports/baselines', 'reports/random_forest', 'reports/layout_matching']:
    protected.extend(p for p in (ROOT / folder).rglob('*') if p.is_file() and 'holdout' not in p.parts)
before = {str(p.relative_to(ROOT)): fingerprint(p) for p in protected}
holdout = ROOT / 'data/processed/study/holdout/holdout.csv'
holdout_stat = (holdout.stat().st_size, holdout.stat().st_mtime_ns)

kernel_root = OUT / '_runtime/kernels'
spec_dir = kernel_root / 'project2-validation'
spec_dir.mkdir(parents=True, exist_ok=True)
spec = {'argv': [str(ROOT / '.venv/Scripts/python.exe'), '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'Project2 validation', 'language': 'python'}
(spec_dir / 'kernel.json').write_text(json.dumps(spec), encoding='utf-8')
# Validation-only guard: importing pandas still reads the development CSV header,
# but no read of the final holdout file is permitted.
GUARD = '''import sys as _audit_sys

def _protect_final_holdout(event, arguments):
    if event == "open" and arguments:
        path = str(arguments[0]).replace(chr(92), "/").lower()
        if "/holdout/" in path:
            raise RuntimeError("Final holdout access is forbidden during notebook verification")
_audit_sys.addaudithook(_protect_final_holdout)
'''
if args.offline:
    GUARD += """
def _block_external_network(event, arguments):
    if event == "socket.connect" and len(arguments) > 1:
        address = arguments[1]
        if isinstance(address, tuple) and str(address[0]) not in {"127.0.0.1", "::1", "localhost"}:
            raise RuntimeError("External network connections are blocked for cached notebook verification")
    if event == "socket.getaddrinfo" and arguments:
        if str(arguments[0]) not in {"127.0.0.1", "::1", "localhost"}:
            raise RuntimeError("External name lookup is blocked for cached notebook verification")
_audit_sys.addaudithook(_block_external_network)
"""
reference_cache_existed = (ROOT / 'data/raw/layout_reference_review/manifest.json').exists()
records = []
for path in sorted((ROOT / 'notebooks').glob('*.ipynb')):
    if path.name[:2] < args.start or path.name[:2] > args.end:
        continue
    nb = nbformat.read(path, as_version=4)
    first_code = next(c for c in nb.cells if c.cell_type == 'code')
    original_source = first_code.source
    first_code.source = GUARD + '\n' + original_source
    km = KernelManager(kernel_name='project2-validation',
                       kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    client = NotebookClient(nb, km=km, timeout=900, allow_errors=False,
                            resources={'metadata': {'path': str(ROOT / 'notebooks')}})
    started = time.time()
    print('START', path.name, flush=True)
    try:
        client.execute(cleanup_kc=True)
    finally:
        first_code.source = original_source
        nbformat.write(nb, path)
    nbformat.validate(nb)
    errors = [o for c in nb.cells if c.cell_type == 'code' for o in c.outputs if o.output_type == 'error']
    assert not errors
    count = sum(c.cell_type == 'code' for c in nb.cells)
    record = {'notebook': path.name, 'code_cells': count, 'seconds': round(time.time()-started, 2),
              'errors': 0, 'holdout_file_access_blocked': True, 'external_python_network_blocked': args.offline}
    records.append(record)
    print('PASS', json.dumps(record), flush=True)
    (OUT / 'execution_progress.json').write_text(json.dumps(records, indent=2), encoding='utf-8')

after = {str(p.relative_to(ROOT)): fingerprint(p) for p in protected}
assert before == after, 'Original data, configuration or model outputs changed'
assert holdout_stat == (holdout.stat().st_size, holdout.stat().st_mtime_ns)
report = {'notebooks': records, 'protected_files_unchanged': len(before), 'holdout_not_read': True,
          'holdout_size_mtime_unchanged': True, 'notebook_outputs': 'reports/notebooks',
          'external_python_network_blocked': args.offline,
          'download_branch_executed': any(r['notebook'].startswith('08_') for r in records) and not reference_cache_existed}
(OUT / f'execution_verification_{args.start}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print('ORIGINAL ARTIFACTS UNCHANGED:', len(before), flush=True)
