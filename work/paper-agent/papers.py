"""Read-only access to the vault's papers, with a local, rebuildable FTS5 index."""
import argparse
import hashlib
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / '.cache'


def catalog():
    raw = ROOT / 'raw'
    for pdf in sorted(raw.rglob('*')):
        if (pdf.suffix.lower() == '.pdf' and pdf.is_file() and not pdf.is_symlink()
                and not any(s.startswith(('.', '~$')) for s in pdf.relative_to(raw).parts)
                and pdf.resolve().is_relative_to(raw.resolve())):
            yield pdf, re.sub(r'^\d{4}-\d\d-\d\d-', '', pdf.stem)


def lookup(name):
    found = [p for p, slug in catalog()
             if name in (slug, p.stem, p.name, p.relative_to(ROOT).as_posix())]
    if len(found) != 1:
        raise ValueError('没有唯一匹配的论文，请运行 list，再给出 raw/ 开头的完整相对路径。')
    return found[0]


def source_link(root, source, note_dir):
    """Match a raw path, or its short name if it identifies one source location."""
    ref = source.with_suffix('')
    names = [ref.as_posix()]
    if not any(p.stem.casefold() == ref.name.casefold() and p.parent != root/ref.parent and p.is_file()
               for p in (root/'raw').rglob('*')):
        names.append(ref.name)
    wiki = (r'\[\[(?:' + '|'.join(map(re.escape, names)) + r')(?:'
            + re.escape(source.suffix) + r')?(?=[|#]|\]\])')
    relative = Path(os.path.relpath(root/source, note_dir)).as_posix()
    markdown = r'\]\(<?' + re.escape(relative) + r'(?=[#)]|>\))'
    return re.compile(wiki + '|' + markdown, re.I)


def note_path(pdf, slug):
    note = ROOT / 'entity' / (slug + '.md')
    # A dated revision can share its slug with another PDF. In that case
    # require a source link, even for the conventional entity/<slug>.md.
    if (note.is_file() and not note.is_symlink()
            and not any(p != pdf and name == slug for p, name in catalog())):
        return note
    links = {}
    matches = []
    for section in ['entity', 'concepts']:
        for candidate in (ROOT/section).rglob('*.md'):
            if candidate.is_symlink() or any(s.startswith('.') for s in candidate.relative_to(ROOT).parts):
                continue
            if candidate.parent not in links:
                links[candidate.parent] = source_link(ROOT, pdf.relative_to(ROOT), candidate.parent)
            text = candidate.read_text(encoding='utf8')
            if links[candidate.parent].search(unquote(text)):
                matches.append(candidate)
    return matches[0] if len(matches) == 1 else None


def split_pages(text):
    pages = text.split('\f')
    if not pages[-1].strip():
        pages.pop()
    return [p.strip() for p in pages]


def extract(pdf):
    info = subprocess.check_output(['pdfinfo', str(pdf)], timeout=30)
    count = re.search(rb'^Pages:\s*(\d+)', info, re.M)
    if not count or int(count[1]) < 1:
        raise ValueError(f'{pdf.name} 无法确认物理页数。')
    n = int(count[1])
    def text(*flags):
        argv = ['pdftotext', '-layout', '-enc', 'UTF-8', *flags, str(pdf), '-']
        return subprocess.check_output(argv, timeout=100).decode('utf8').replace('\x00', '')

    pages = split_pages(text())
    if len(pages) != n:
        # Embedded fonts may emit form feeds inside a page. Ask Poppler for
        # physical pages individually only when normal splitting is ambiguous.
        pages = [text('-f', str(i), '-l', str(i), '-nopgbrk').replace('\f', ' ').strip()
                 for i in range(1, n + 1)]
    return pages


def selection(spec, count):
    if not spec:
        return list(range(1, count+1))
    result = []
    for block in spec.split(','):
        if not re.fullmatch(r'\d+(?:-\d+)?', block):
            raise ValueError('页码格式示例：1,4-6')
        bounds = [int(x) for x in block.split('-')]
        if not 1 <= bounds[0] <= bounds[-1] <= count:
            raise ValueError(f'页码超出范围或顺序有误，全文 {count} 页。')
        result.extend(range(bounds[0], bounds[-1]+1))
    return list(dict.fromkeys(result))


def tokens(s):
    # Chinese bigrams preserve partial matches without an external segmenter.
    for word in re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+', s.lower()):
        if len(word) > 1 and ord(word[0]) > 127:
            yield from (word[i:i+2] for i in range(len(word)-1))
        else:
            yield word


def sections(note):
    body = re.sub(r'\A---\n.*?\n---(?:\n|$)', '', note, count=1, flags=re.S)
    return [part.strip() for part in re.split(r'\n(?=## )', body) if part.strip()]


def update(db):
    db.execute('CREATE TABLE IF NOT EXISTS files (name TEXT PRIMARY KEY, fingerprint TEXT)')
    db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(name UNINDEXED, page UNINDEXED, body UNINDEXED, terms)')
    seen = set()
    old = dict(db.execute('SELECT * FROM files'))
    for pdf, slug in catalog():
        note = note_path(pdf, slug)
        for f in (pdf, note):
            if f is None:
                continue
            name = f.relative_to(ROOT).as_posix()
            if name in seen:
                continue
            seen.add(name)
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            digest = ('physical-v2:' if f == pdf else 'sections-v2:') + digest
            if old.get(name) == digest:
                continue
            db.execute('DELETE FROM chunks WHERE name=?', (name,))
            db.execute('INSERT OR REPLACE INTO files VALUES (?,?)', (name, digest))
            if f == pdf:
                pieces = enumerate(extract(pdf), start=1)
            else:
                parts = sections(f.read_text(encoding='utf8'))
                pieces = ((0, part) for part in parts)
            for page, body in pieces:
                db.execute('INSERT INTO chunks VALUES (?,?,?,?)',
                           (name, page, body, ' '.join(tokens(slug + ' ' + body))))
    for name in old.keys() - seen:
        db.execute('DELETE FROM chunks WHERE name=?', (name,))
        db.execute('DELETE FROM files WHERE name=?', (name,))


@contextmanager
def database():
    CACHE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE / 'papers.sqlite', timeout=60)
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            update(db)
        yield db
    finally:
        db.close()


def search(db, query, limit, ids=()):
    keys = list(dict.fromkeys(tokens(query)))
    if not keys or len(keys) > 80:
        raise ValueError('请给出简短的中英文关键词。')
    sql = 'SELECT name,page,body FROM chunks WHERE chunks MATCH ?'
    params = [' OR '.join(f'"{k}"' for k in keys)]
    if ids:
        paths = []
        for name in ids:
            pdf = lookup(name)
            slug = next(s for f,s in catalog() if f == pdf)
            paths.append(pdf.relative_to(ROOT).as_posix())
            note = note_path(pdf,slug)
            if note:
                paths.append(note.relative_to(ROOT).as_posix())
        sql += ' AND name IN (' + ','.join('?' for _ in paths) + ')'
        params.extend(paths)
    return db.execute(sql + ' ORDER BY rank LIMIT ?', [*params,limit]).fetchall()


def excerpt(body, query):
    line = ' '.join(body.split())
    lower = line.lower()
    offset = lower.find(' '.join(query.lower().split()))
    if offset < 0:
        matches = (lower.find(k) for k in tokens(query))
        offset = min((n for n in matches if n >= 0), default=0)
    start = max(0,offset-85)
    return ('…' if start else '') + line[start:start+390] + ('…' if len(line)>start+390 else '')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='cmd',required=True)
    subs.add_parser('list',help='列出原文和对应旧笔记')
    subs.add_parser('index',help='增量更新仅保存在本机的全文索引')
    find = subs.add_parser('search',help='按相关性检索原文页和中文笔记')
    find.add_argument('query')
    find.add_argument('--in',dest='ids',nargs='+')
    find.add_argument('-n',type=int,default=6,choices=range(1,51),metavar='1..50')
    for cmd in ['read','render']:
        p = subs.add_parser(cmd)
        p.add_argument('paper')
        p.add_argument('pages',nargs='?' if cmd=='read' else None,help='1,3-5')
    args = cli.parse_args()
    if args.cmd == 'list':
        for pdf, slug in catalog():
            note = note_path(pdf,slug)
            print(slug,pdf.relative_to(ROOT),note.relative_to(ROOT) if note else '未配对',sep='\t')
    elif args.cmd in ('index','search'):
        with database() as db:
            if args.cmd == 'index':
                print('PDF 篇数、PDF 页数、已索引的笔记数、无文字层页数')
                print(db.execute("""SELECT count(DISTINCT CASE WHEN page>0 THEN name END),
                    sum(page>0), count(DISTINCT CASE WHEN page=0 THEN name END),
                    sum(page>0 AND body='') FROM chunks""").fetchone())
            else:
                rows = search(db,args.query,args.n,args.ids)
                for name,page,body in rows:
                    print(f'[{name}' + (f'#page={page}' if page else '，笔记') + ']')
                    print(excerpt(body,args.query),'\n')
                if not rows:
                    print('没有命中，请尝试论文中的英文术语或其他同义词。')
    else:
        pdf = lookup(args.paper)
        pages = extract(pdf)
        for n in selection(args.pages,len(pages)):
            if args.cmd == 'read':
                print(f'\n--- {pdf.relative_to(ROOT)}#page={n} ---\n',pages[n-1] or '无文字层，请渲染核对。')
            else:
                CACHE.mkdir(exist_ok=True)
                folder = CACHE / pdf.relative_to(ROOT / 'raw').parent
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f'{pdf.stem}-p{n}'
                subprocess.run(['pdftoppm','-singlefile','-f',str(n),'-l',str(n),'-scale-to',
                                '2100','-png',str(pdf),str(target)],timeout=60,check=True)
                print(str(target)+'.png')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as error:
        print(error,file=sys.stderr)
        sys.exit(1)
