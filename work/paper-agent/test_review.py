import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import papers
import review


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / 'raw').mkdir()
        (root / 'entity').mkdir()
        self.template = root / '.dsh' / 'skills' / 'paper-review.md'
        self.template.parent.mkdir(parents=True)
        self.template.write_text('# 本地精读模板\n逐项核对实验与局限。', encoding='utf8')
        for slug in ('demo', 'other'):
            (root / 'raw' / f'2026-12-01-{slug}.pdf').write_bytes(b'pdf')
        (root / 'entity/demo.md').write_text(
            '## 实验\n流水线气泡[图](../raw/2026-12-01-demo.pdf#page=2)'
            '[不合法](../raw/../log.pdf#page=2)')
        p = patch.multiple(papers, ROOT=root, CACHE=root/'cache')
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(papers, 'extract', return_value=['abstract', 'evidence'])
        p.start()
        self.addCleanup(p.stop)

    def test_selected_pages_only(self):
        text = review.prepare(['demo'], '1', None, '翻译摘要')
        self.assertTrue(text.startswith('/paper-review '))
        self.assertIn('翻译摘要', text)
        self.assertIn('demo.pdf#page=1', text)
        self.assertNotIn('evidence', text)
        self.assertNotIn('other.pdf', text)

    def test_chinese_search_follows_note_to_source(self):
        text = review.prepare(['demo'], None, '气泡', '说明指标口径')
        self.assertIn('entity/demo.md', text)
        self.assertIn('evidence', text)
        self.assertNotIn('abstract', text)
        self.assertNotIn('other.pdf', text)

    def test_no_match_and_no_paper(self):
        with self.assertRaises(ValueError):
            review.prepare([], None, None, None)
        with self.assertRaises(ValueError):
            review.prepare(['other'], None, '气泡', None)

    def run_cli(self, *args):
        with patch('sys.argv', ['review.py', *args]):
            return review.main()

    @patch.object(review.os, 'environ', {})
    @patch('review.subprocess.run')
    def test_codex_default_checks_status_and_uses_template(self, run):
        run.side_effect = [subprocess.CompletedProcess([], 0, '', 'Logged in using ChatGPT\n'),
                           subprocess.CompletedProcess([], 7)]
        self.assertEqual(self.run_cli('demo', '--pages', '1', '--focus', '翻译摘要'), 7)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0],
                         call(['codex', 'login', 'status'], capture_output=True, text=True, timeout=15))
        self.assertEqual(run.call_args.args[0], [
            'codex', 'exec', '--ephemeral', '--ignore-user-config', '-C', str(papers.ROOT),
            '-s', 'read-only', '--color', 'never', '-'])
        prompt = run.call_args.kwargs['input']
        self.assertIn(self.template.read_text(encoding='utf8'), prompt)
        self.assertIn('翻译摘要', prompt)
        self.assertIn('demo.pdf#page=1', prompt)
        self.assertNotIn('evidence', prompt)
        self.assertNotIn('/paper-review ', prompt)

    @patch('review.subprocess.run')
    def test_preview_and_search_stay_offline(self, run):
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            self.assertEqual(self.run_cli('demo', '--search', '气泡', '--preview'), 0)
        self.assertIn('本地精读模板', output.getvalue())
        self.assertIn('evidence', output.getvalue())
        self.assertNotIn('abstract', output.getvalue())
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            self.assertEqual(self.run_cli('demo', '--engine', 'dsh', '--preview'), 0)
        self.assertTrue(output.getvalue().startswith('/paper-review '))
        run.assert_not_called()

    @patch('review.subprocess.run')
    def test_non_chatgpt_status_never_runs_exec(self, run):
        for code, message in [(0, 'Logged in using an API key'), (1, 'Not logged in'),
                              (1, 'Logged in using ChatGPT'), (0, 'unknown')]:
            with self.subTest(message=message):
                run.reset_mock()
                run.return_value = subprocess.CompletedProcess([], code, message, '')
                with self.assertRaisesRegex(ValueError, '未确认.*ChatGPT'):
                    self.run_cli('demo')
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], ['codex', 'login', 'status'])

    @patch('review.subprocess.run', side_effect=FileNotFoundError)
    def test_missing_cli_is_actionable(self, run):
        with self.assertRaisesRegex(ValueError, '找不到 Codex CLI'):
            self.run_cli('demo')
        run.assert_called_once()

    @patch('review.subprocess.run')
    def test_dsh_is_explicit_and_keeps_the_original_command(self, run):
        run.return_value = subprocess.CompletedProcess([], 0)
        with patch.object(review.os, 'environ', {'OPENAI_API_KEY': 'dummy'}):
            self.assertEqual(self.run_cli('demo', '--engine', 'dsh'), 0)
        run.assert_called_once_with(
            [papers.HERE/'dsh', 'headless', '--patch', papers.HERE/'openai.yml',
             '--permission-mode', 'read-only', '--approval-policy', 'never', '-'],
            input=review.prepare(['demo'], None, None, None), text=True)


if __name__ == '__main__':
    unittest.main()
