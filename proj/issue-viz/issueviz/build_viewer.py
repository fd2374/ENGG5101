#!/usr/bin/env python3
"""Embed a parsed trace (parse_trace.py JSON) into the self-contained HTML viewer."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def build(json_path, out_path, title=None):
    with open(json_path) as f:
        doc = json.load(f)
    data = json.dumps(doc, separators=(',', ':')).replace('</', '<\\/')
    with open(os.path.join(HERE, 'viewer_template.html'), encoding='utf-8') as f:
        tpl = f.read()
    name = title or doc.get('meta', {}).get('name', 'trace')
    html = tpl.replace('__TITLE__', name).replace('/*__DATA__*/', data)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    return os.path.getsize(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('json')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--title', default=None)
    a = ap.parse_args()
    n = build(a.json, a.out, a.title)
    print('wrote %s (%.2f MB)' % (a.out, n / 1e6), file=sys.stderr)


if __name__ == '__main__':
    main()
