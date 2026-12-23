#!/usr/bin/env python3
"""Run the independent execution repository's focused CPU and static qualification."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Run sequentially; retain failed attempts and compact receipts outside committed source."""
    output = Path(os.environ.get('STAGED_VERIFICATION_DIR', ROOT / 'target/verification'))
    output.mkdir(parents=True, exist_ok=True)
    commands = [
        ['cargo', 'fmt', '--all', '--check'],
        ['cargo', 'test', '--locked', '--workspace', '--features', 'cpu'],
        ['cargo', 'run', '--locked', '-p', 'staged-consumer', '--example', 'series_simulation'],
        ['cargo', 'check', '--locked', '-p', 'staged-compute', '--no-default-features'],
        ['cargo', '+1.97.0', 'check', '--locked', '-p', 'staged-compute', '--features', 'cpu'],
        ['cargo', 'clippy', '--locked', '--workspace', '--all-features', '--all-targets', '--', '-D', 'warnings'],
        ['cargo', 'doc', '--locked', '--workspace', '--all-features', '--no-deps'],
        [sys.executable, 'tools/check_docs.py'],
        [sys.executable, 'tools/check_boundaries.py'],
    ]
    receipt = []
    environment = os.environ.copy()
    environment['RUSTDOCFLAGS'] = '-D warnings'
    for index, command in enumerate(commands, 1):
        print(f'[{index}/{len(commands)}] {" ".join(command)}', flush=True)
        with (output / f'{index:02}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        receipt.append({'command': command, 'exit_code': result.returncode})
        (output / 'commands.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if result.returncode:
            print((output / f'{index:02}.log').read_text()[-10000:])
            raise SystemExit(result.returncode)
    print(f'Qualification PASS; logs: {output}')


if __name__ == '__main__':
    main()
