import unittest
from datetime import datetime, timezone

import screen


class ScreeningTest(unittest.TestCase):
    def test_first_submission_title_id_and_weekly(self):
        def entry(ref, name, date='2026-12-17'):
            return (f'<entry><id>http://arxiv.org/abs/{ref}</id><title>{name}</title>'
                    f'<published>{date}T02:01:00Z</published><updated>2026-12-20T00:00:00Z</updated></entry>')
        xml = ('<feed xmlns="http://www.w3.org/2005/Atom">'
               + entry('2612.10001v2', 'Renamed')
               + entry('2612.10002v1', 'Old: Title')
               + entry('2612.10003v1', 'Revision', '2026-11-22')
               + entry('2612.10004v1', 'New Paper')
               + entry('2612.10004v2', 'Changed')
               + entry('2612.10005v1', 'New-Paper')
               + entry('2612.10006v1', 'Next week', '2026-12-23') + '</feed>')
        at = datetime(2026, 12, 21, tzinfo=timezone.utc)
        known = 'https://arxiv.org/abs/2612.10001v1\nOld TITLE'
        self.assertEqual(list(screen.screen(xml, known, at)), [('2026-12-17', '2612.10004', 'New Paper')])
