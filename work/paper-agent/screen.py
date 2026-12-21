"""Filter recent arXiv Atom entries against local papers and earlier weekly notes."""
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import papers


def norm(title):
    return re.sub(r'[\W_]+', '', title.casefold())


def library():
    for directory in [papers.ROOT/'raw', papers.ROOT/'entity', papers.HERE/'weekly']:
        for path in directory.glob('*.md'):
            if not path.is_symlink():
                yield path.read_text(encoding='utf8')
    with papers.database() as db:
        for body, in db.execute('SELECT body FROM chunks WHERE page=1'):
            yield body


def screen(xml, known, now):
    titles = norm(known)
    ids = set(re.findall(r'(?<!\d)\d{4}\.\d{4,5}(?!\d)', known))
    seen = set()
    feed = ET.fromstring(xml)
    if feed.tag != '{http://www.w3.org/2005/Atom}feed':
        raise ValueError('输入不是 arXiv Atom feed。')
    for item in feed.findall('{*}entry'):
        title = ' '.join(item.findtext('{*}title', '').split())
        aid = re.sub(r'v\d+$', '', item.findtext('{*}id', '').rsplit('/', 1)[-1])
        if not re.fullmatch(r'\d{4}\.\d{4,5}', aid) or not norm(title):
            raise ValueError('条目缺少规范的论文编号或标题，请检查 arXiv 的响应。')
        posted = datetime.fromisoformat(item.findtext('{*}published', '').replace('Z', '+00:00'))
        if not posted.tzinfo:
            raise ValueError('首次提交日期缺少时区。')
        if not now-timedelta(days=7) <= posted <= now:
            continue
        key = norm(title)
        if aid in ids or key in seen or key in titles:
            continue
        ids.add(aid)
        seen.add(key)
        yield posted.date().isoformat(), aid, title


if __name__ == '__main__':
    try:
        for date, aid, title in screen(sys.stdin.buffer.read(), '\n'.join(library()), datetime.now(timezone.utc)):
            print(f'{date}\t{title}\thttps://arxiv.org/abs/{aid}')
    except (ET.ParseError, ValueError, OSError) as error:
        sys.exit(str(error))
