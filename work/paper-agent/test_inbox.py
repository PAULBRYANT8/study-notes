import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import inbox


class IntakeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / 'raw'
        self.raw.mkdir()
        (self.root/'entity').mkdir()
        self.state = self.root / 'local/processed.json'
        cfg = patch.multiple(inbox, ROOT=self.root, STATE=self.state, BASE=self.root/'start.json')
        cfg.start()
        self.addCleanup(cfg.stop)
        (self.root/'start.json').write_text('[]')

    def article(self):
        f = self.raw/'新文章.pdf'
        f.write_bytes(b'paper')
        return f

    def complete(self):
        note = self.root/'entity/demo.md'
        note.write_text('---\ntitle: demo\ntype: entity\ncreated: 2026-12-21\nupdated: 2026-12-21\ntags: [paper]\nsources:\n  - "[[raw/新文章]]"\n---\n\n结论\n\n## 摘要全译\n内容\n## 实验\n结果')
        (self.root/'index.md').write_text('[[demo|Demo]]')
        (self.root/'log.md').write_text('[[demo]]')
        return 'entity/demo.md'

    def test_clean_start_and_version_change(self):
        a = self.article()
        (self.root/'start.json').write_text(json.dumps([inbox.digest(a)]))
        self.assertFalse(inbox.pending(0))
        a.write_bytes(b'revision')
        self.assertEqual(len(inbox.pending(0)), 1)
        self.assertFalse(inbox.pending(300))

    def test_hidden_partial_symlink_duplicate_and_nested(self):
        a = self.article()
        (self.raw/'sub').mkdir()
        (self.raw/'sub/NEW.HTML').write_bytes(b'html')
        (self.raw/'sub/copy.PDF').write_bytes(a.read_bytes())
        for name in ['.temp.pdf', 'new.pdf.part', 'x.crdownload', 'README.md', 'empty.md']:
            (self.raw/name).write_bytes(b'' if name == 'empty.md' else b'x')
        (self.raw/'secret.md').symlink_to(self.root/'start.json')
        self.assertEqual(len(inbox.pending(0)), 2)

    def test_no_lost_or_duplicate_after_success(self):
        a = self.article()
        item = inbox.pending(0)[0]
        inbox.finish(item['id'], self.complete())
        self.assertEqual(a.read_bytes(), b'paper')
        self.assertEqual(inbox.pending(0), [])
        a.rename(self.raw/'same article.pdf')
        self.assertEqual(inbox.pending(0), [])

    def test_failures_do_not_consume(self):
        a = self.article()
        key = inbox.pending(0)[0]['id']
        note = self.complete()
        (self.root/'log.md').write_text('not recorded')
        for bad in [note, '../test.md', 'raw/新文章.pdf']:
            with self.assertRaises(ValueError):
                inbox.finish(key, bad)
        self.assertEqual(len(inbox.pending(0)), 1)
        self.complete()
        a.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            inbox.finish(key, note)
        self.assertFalse(self.state.exists())

    def test_non_article_requires_reason(self):
        self.article()
        key = inbox.pending(0)[0]['id']
        with self.assertRaises(ValueError):
            inbox.finish(key, None, ' ')
        inbox.finish(key, None, '仅含会议通知，非文章')
        self.assertFalse(inbox.pending(0))


if __name__ == '__main__':
    unittest.main()
