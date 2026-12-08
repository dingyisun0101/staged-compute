#!/usr/bin/env python3
"""Verify execution has no upward dependencies or second active CPU runtime."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def tree(*features):
    """Read active Cargo edges, which differ from optional packages retained in Cargo.lock."""
    return subprocess.check_output(
        ['cargo', 'tree', '--locked', '-p', 'staged-compute', '--prefix', 'none', *features],
        cwd=ROOT, text=True,
    )


def main():
    """Check both lightweight consumption and the maintained single-pool backend path."""
    lightweight = tree('--no-default-features')
    assert len(lightweight.strip().splitlines()) == 1, lightweight
    enabled = tree('--all-features')
    assert not re.search(r'\b(staged-math|physics_in_parallel|scientific-workflow)\b', enabled), enabled
    cpu = {line.removesuffix(' (*)') for line in enabled.splitlines() if line.startswith('staged-cubecl-cpu ')}
    assert len(cpu) == 1, cpu
    assert not any(line.startswith('cubecl-cpu ') for line in enabled.splitlines()), enabled
    assert 'cubecl/cpu' not in (ROOT / 'Cargo.toml').read_text()
    print('Execution boundaries: PASS (no upward dependencies; default runtime-free; one maintained CPU runtime)')


if __name__ == '__main__':
    main()
