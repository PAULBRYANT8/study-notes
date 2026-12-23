"""Detect new raw material. Only a verified note or an explicit exclusion closes an item."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import unquote

from papers import source_link

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE / 'initial-raw.json'
STATE = HERE / '.local/processed.json'
PARTIAL = {'.tmp', '.temp', '.part', '.partial', '.download', '.crdownload', '.swp', '.bak'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def records():
    return json.loads(STATE.read_text(encoding='utf8')) if STATE.exists() else {}


def pending(age=90):
    known = set(json.loads(BASE.read_text(encoding='utf8'))) | set(records())
    raw = ROOT / 'raw'
    if not raw.is_dir() or raw.is_symlink():
        raise ValueError('找不到原文目录，或原文目录是符号链接。')
    items = []
    for p in sorted(raw.rglob('*')):
        if (any(s.startswith(('.', '~$')) for s in p.relative_to(raw).parts)
                or p.name.casefold() == 'readme.md' or p.suffix.lower() in PARTIAL
                or p.name.endswith('~') or not p.is_file() or p.is_symlink()
                or not p.resolve().is_relative_to(raw.resolve())):
            continue
        before = p.stat()
        if not before.st_size or time.time() - before.st_mtime < age:
            continue
        key = digest(p)
        after = p.stat()
        if key in known or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            continue
        known.add(key)
        items.append({'id': key, 'file': p.relative_to(ROOT).as_posix()})
    return items


def validate(note, source):
    path = ROOT / note
    if (not path.is_file() or path.is_symlink() or path.suffix != '.md'
            or not any(path.resolve().is_relative_to(ROOT/d) for d in ['entity', 'concepts'])):
        raise ValueError('需要库内对应的实体或概念笔记。')
    text = path.read_text(encoding='utf8')
    header, sep, body = text[4:].partition('\n---\n')
    if not text.startswith('---\n') or not sep or not body.strip() or not all(
            re.search('^' + field + ':', header, re.M)
            for field in ['title', 'type', 'created', 'updated', 'tags', 'sources']):
        raise ValueError('缺少规范的元数据或笔记正文。')
    if not source_link(ROOT, Path(source), path.parent).search(unquote(text)):
        raise ValueError('笔记未链接这份原文。')
    ref = path.resolve().relative_to(ROOT).with_suffix('').as_posix()
    names = [ref]
    sections = ('entity', 'concepts', 'comparisons', 'queries', 'raw', 'work', '个人学习笔记', 'docs')
    if not any(p.name == path.name and p != path.resolve()
               for section in sections for p in (ROOT/section).rglob('*.md')):
        names.append(path.stem)
    target = r'\[\[(?:' + '|'.join(map(re.escape, names)) + r')(?=[|#]|\]\])'
    for name in ('index.md', 'log.md'):
        if not re.search(target, (ROOT/name).read_text(encoding='utf8')):
            raise ValueError(f'{name} 中未发现这篇笔记的双链。')


def finish(key, note, reason=None):
    STATE.parent.mkdir(exist_ok=True, parents=True)
    with (STATE.parent/'intake.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = records()
        if key in data:
            return
        item = next((x for x in pending(0) if x['id'] == key), None)
        if not item:
            raise ValueError('原文已变动或不在待办中，请重新扫描。')
        if note:
            validate(note, item['file'])
            item['note'] = note
        elif reason and reason.strip():
            item['excluded'] = reason.strip()
        else:
            raise ValueError('非文章需说明排除原因。')
        data[key] = item
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=STATE.parent,
                                         delete=False) as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
        os.replace(f.name, STATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    scan = sub.add_parser('pending', help='列出已稳定 90 秒以上的新增材料')
    scan.add_argument('--now', action='store_true', help='同时列出刚复制的文件，供手动检查')
    done = sub.add_parser('finish', help='核验后记录完成状态')
    done.add_argument('id')
    group = done.add_mutually_exclusive_group(required=True)
    group.add_argument('--note', help='例如 entity/mas-gpt.md')
    group.add_argument('--non-article', help='只排除明确的非文章，并填写理由')
    args = parser.parse_args()
    if args.action == 'pending':
        print(json.dumps(pending(0 if args.now else 90), ensure_ascii=False, indent=2))
    else:
        finish(args.id, args.note, args.non_article)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
