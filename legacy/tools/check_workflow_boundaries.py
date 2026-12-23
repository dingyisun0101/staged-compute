#!/usr/bin/env python3
"""Check active native/combined application graphs without inspecting lockfile-only entries."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def tree(*arguments):
    """Read the locked normal/build dependency graph for exactly one consumer."""
    return subprocess.check_output(
        ['cargo', 'tree', '--locked', '--offline', '--prefix', 'none',
         '--edges', 'normal,build', *arguments], cwd=ROOT, text=True,
    )


def main():
    """Keep staged optional for applications and all numerical backends out of Workflow."""
    native = tree('--manifest-path', 'tests/native-workflow/Cargo.toml')
    assert 'scientific-workflow v' in native, native
    assert not re.search(r'^(?:staged[^ ]*|cubecl[^ ]*|cudarc|llvm-sys) v', native, re.M), native
    compute = tree('-p', 'staged-compute', '--all-features')
    assert 'scientific-workflow v' not in compute, compute
    ordinary_consumer = tree('-p', 'staged-consumer')
    assert 'scientific-workflow v' not in ordinary_consumer, ordinary_consumer
    combined = tree('-p', 'staged-consumer', '--features', 'workflow')
    assert 'native-workflow-fixture v' in combined, combined
    assert 'staged-compute v' in combined, combined
    assert 'scientific-workflow v' in combined, combined
    print('Workflow boundaries: PASS (native-only has no staged/CubeCL/CUDA; '
          'combined integration is application-owned; compute has no Workflow dependency)')


if __name__ == '__main__':
    main()
