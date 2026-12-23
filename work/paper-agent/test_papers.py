import tempfile
import unittest
from pathlib import Path
from unittest import mock

import papers


class ReaderTest(unittest.TestCase):
    def test_pages_preserve_blank_and_final_delimiters(self):
        self.assertEqual(papers.split_pages('first\f\flast\f'), ['first', '', 'last'])
        self.assertEqual(papers.split_pages('one\f'), ['one'])

    def test_unknown_document_and_bad_page(self):
        for slug in ['../log', 'pipefill/../log', 'x', '']:
            with self.assertRaises(ValueError):
                papers.lookup(slug)
        with self.assertRaises(ValueError):
            papers.selection('0', 10)
        with self.assertRaises(ValueError):
            papers.selection('8-12', 10)
        self.assertEqual(papers.selection('2,4-5,4', 10), [2,4,5])

    def test_index_retrieves_original_and_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp)
            (vault/'raw').mkdir()
            (vault/'entity').mkdir()
            paper = vault/'raw/2026-12-01-demo.pdf'
            paper.write_bytes(b'initial')
            note = vault/'entity/demo.md'
            note.write_text('## 实验\n验证流水线气泡的利用率。')
            with mock.patch.multiple(papers, ROOT=vault, CACHE=vault/'cache'), mock.patch.object(papers, 'extract',return_value=['First', 'pipeline bubbles']) as extract:
                with papers.database() as db:
                    self.assertEqual(papers.search(db,'bubbles',5)[0][1],2)
                    self.assertEqual(papers.search(db,'气泡',5)[0][1],0)
                note.write_text('新增注意力实验')
                with papers.database() as db:
                    self.assertFalse(papers.search(db,'气泡',5))
                    self.assertTrue(papers.search(db,'注意力',5))
                self.assertEqual(extract.call_count,1)
                paper.unlink()
                with papers.database() as db:
                    self.assertFalse(papers.search(db,'bubbles',5))

    def test_excerpt_prefers_full_phrase(self):
        text = 'expert fill ' + 'b ' * 300 + 'expert specialization result'
        self.assertIn('expert specialization', papers.excerpt(text, 'expert specialization'))

    def test_note_frontmatter_is_not_a_result(self):
        note = '---\ntitle: hidden\n---\n正文\n## 实验\n图 1'
        self.assertEqual(papers.sections(note), ['正文', '## 实验\n图 1'])

    def test_nested_pdf_and_chinese_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'raw/系统').mkdir(parents=True)
            (root/'entity').mkdir()
            pdf = root/'raw/系统/新文章.PDF'
            pdf.touch()
            note = root/'entity/another-slug.md'
            note.write_text('来源 [[raw/系统/新文章.PDF|原文]]')
            (root/'raw/outside.pdf').symlink_to(pdf)
            with mock.patch.object(papers, 'ROOT', root):
                self.assertEqual(papers.lookup('raw/系统/新文章.PDF'), pdf)
                self.assertEqual(papers.note_path(pdf, '新文章'), note)
                self.assertEqual(len(list(papers.catalog())), 1)

    def test_interior_formfeed_is_not_a_physical_page(self):
        def fake(argv, **kwargs):
            if argv[0] == 'pdfinfo':
                return b'Pages:          2\n'
            if '-f' not in argv:
                return b'first\fcolumn\fsecond\f'
            n = argv[argv.index('-f') + 1]
            self.assertEqual(n, argv[argv.index('-l') + 1])
            return b'first\fcolumn\f' if n == '1' else b'second\f'
        with mock.patch.object(papers.subprocess, 'check_output', side_effect=fake):
            self.assertEqual(papers.extract(Path('doc.pdf')), ['first column', 'second'])

    def test_pairing_respects_short_link_boundaries_and_ambiguity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'raw/sub').mkdir(parents=True)
            (root/'entity').mkdir()
            (root/'concepts').mkdir()
            pdf = root/'raw/new.pdf'
            pdf.touch()
            note = root/'entity/topic.md'
            other = root/'concepts/other.md'
            other.write_text('[[new-version]]')
            with mock.patch.object(papers, 'ROOT', root):
                self.assertIsNone(papers.note_path(pdf, 'new'))
                note.write_text('[[new|原文]]')
                self.assertEqual(papers.note_path(pdf, 'new'), note)
                (root/'raw/sub/new.pdf').touch()
                self.assertIsNone(papers.note_path(pdf, 'new'))
                note.write_text('[原文](../raw/new.pdf#page=2)')
                self.assertEqual(papers.note_path(pdf, 'new'), note)

    def test_duplicate_identifiers_are_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp)
            (vault/'raw').mkdir()
            for day in ['01','02']:
                (vault/'raw'/f'2026-12-{day}-demo.pdf').touch()
            with mock.patch.object(papers,'ROOT',vault):
                with self.assertRaises(ValueError):
                    papers.lookup('demo')
                self.assertEqual(papers.lookup('2026-12-02-demo.pdf').name,'2026-12-02-demo.pdf')
                (vault/'entity').mkdir()
                note = vault/'entity/demo.md'
                note.write_text('[[raw/2026-12-01-demo]]')
                self.assertEqual(papers.note_path(papers.lookup('2026-12-01-demo.pdf'), 'demo'), note)
                self.assertIsNone(papers.note_path(papers.lookup('2026-12-02-demo.pdf'), 'demo'))


if __name__ == '__main__':
    unittest.main()
