#!/usr/bin/env python3
"""Run bounded native-only and native/staged Workflow integration, not performance or stress."""
from pathlib import Path
import datetime
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Run one job at a time and preserve command logs, including failed attempts."""
    output_root = Path(os.environ.get('STAGED_VERIFICATION_DIR', ROOT / 'target/verification/workflow-coexistence'))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = output_root / stamp
    output.mkdir(parents=True, exist_ok=True)
    native = ['--manifest-path', 'tests/native-workflow/Cargo.toml']
    commands = [
        ['cargo', 'fmt', '--all', '--check'],
        ['cargo', 'fmt', *native, '--check'],
        ['cargo', 'test', '--locked', '--offline', *native, '--test', 'native', '--', '--test-threads=1'],
        ['cargo', 'test', '--locked', '--offline', '-p', 'staged-consumer', '--features', 'workflow',
         '--test', 'coexistence', '--', '--test-threads=1'],
        ['cargo', 'test', '--locked', '--offline', '-p', 'staged-consumer', '--features', 'workflow',
         '--test', 'workflow', '--', '--test-threads=1'],
        ['cargo', 'clippy', '--locked', '--offline', *native, '--all-targets', '--', '-D', 'warnings'],
        ['cargo', 'clippy', '--locked', '--offline', '-p', 'staged-consumer', '--features', 'workflow',
         '--all-targets', '--', '-D', 'warnings'],
        [sys.executable, 'tools/check_workflow_boundaries.py'],
        [sys.executable, 'tools/check_boundaries.py'],
        [sys.executable, 'tools/check_docs.py'],
    ]
    receipt = []
    for index, command in enumerate(commands, 1):
        print(f'[{index}/{len(commands)}] {" ".join(command)}', flush=True)
        with (output / f'{index:02}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        receipt.append({'command': command, 'exit_code': result.returncode})
        (output / 'commands.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if result.returncode:
            print((output / f'{index:02}.log').read_text()[-10000:])
            raise SystemExit(result.returncode)
    print(f'Workflow coexistence qualification PASS; logs: {output}')


if __name__ == '__main__':
    main()
