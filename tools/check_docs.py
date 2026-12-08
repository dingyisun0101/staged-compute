#!/usr/bin/env python3
"""Validate repository-owned Markdown links without contacting external sites."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Reject missing local guide/source targets; upstream vendored docs keep upstream ownership."""
    failures = []
    checked = 0
    documents = [ROOT / 'README.md', *sorted((ROOT / 'docs').rglob('*.md')),
                 *sorted((ROOT / 'src').rglob('*.md'))]
    for path in documents:
        content = re.sub(r'^```.*?^```[^\n]*', '', path.read_text(), flags=re.M | re.S)
        for target in re.findall(r'\[[^\]\n]+\]\(([^)\s]+)(?:\s+"[^"]*")?\)', content):
            url = urlsplit(target.strip('<>'))
            if url.scheme or not url.path:
                continue
            checked += 1
            resolved = (path.parent / unquote(url.path)).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                failures.append(f'{path.relative_to(ROOT)}: {target}')
    if failures:
        raise SystemExit('Broken local documentation links:\n' + '\n'.join(failures))
    print(f'Local documentation links: PASS ({checked} targets in {len(documents)} documents)')


if __name__ == '__main__':
    main()
