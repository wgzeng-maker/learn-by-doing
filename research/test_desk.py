"""Desk integrity and handoff lifecycle checks, without modifying the current record."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from check import log, markdown, record, root, validate


class DeskTest(unittest.TestCase):
    def setUp(self):
        # Scripted fixtures keep testing the same states when real work progresses.
        self.data = json.loads(record.read_text())
        self.data.update(focus='D90', handoffs=[], updated='2026-12-31')
        self.decision = dict(self.data['decisions'][0], id='D90', status='Proposed')
        self.data['decisions'].append(self.decision)
        self.data['briefing']['decision'] = 'D90'
        self.first = dict(self.data['work'][0], id='W01', state='Planned', needs=[],
                          owner='Codex', execution='Lead', decision='D90')
        self.second = dict(self.first, id='W02', owner='Data specialist',
                           needs=['W01'], execution='Specialist')
        self.data['work'] = [self.first, self.second]
        self.data['routing']['standard']['model'] = 'Sol 6.2'
        self.data['routing']['flagship']['model'] = 'Astra 6.3'

    def assign(self):
        self.second['state'] = 'Active'
        h = dict(id='H90', task='W02', model='Sol 6.2', reason='Routine cross-check',
                 basis='Standard', started='2026-12-31', revision='a'*40, agent='Data',
                 reviewer='Codex', assignedBy='Codex', budget='One read-only check', state='Active')
        self.data['handoffs'].append(h)
        return h

    def approve(self):
        self.first['state'] = 'Running'
        # Stand-in file for testing the digest check only. No jobs are launched.
        path = 'latent-training/handoff.md'
        self.decision.update(status='Approved', reviewer='Peer', approvedBy='Owner',
                             budget='One mock run', protocol=path,
                             protocolSha256=sha256((root / path).read_bytes()).hexdigest())

    def invalid(self, message):
        with self.assertRaisesRegex(ValueError, message):
            validate(self.data)

    def test_current_desk_and_log(self):
        data = json.loads(record.read_text())
        validate(data)
        self.assertEqual(markdown(data), log.read_text())

    def test_cycle_and_dangling_dependencies(self):
        self.first['needs'] = ['W02']
        self.invalid('Circular')
        self.first['needs'] = ['W88']
        self.invalid('Unknown dependency')

    def test_no_record_or_escape(self):
        for name in ['missing.md','../README.md','/tmp/protocol.md']:
            self.first['source'] = name
            self.invalid('source|reference')

    def test_unreviewed_run(self):
        self.first['state'] = 'Running'
        self.invalid('Unapproved')

    def test_checked_protocol_and_mutation(self):
        self.approve()
        validate(self.data)
        self.decision['protocolSha256'] = '0'*64
        self.invalid('Protocol changed')

    def test_independent_reviewer(self):
        self.approve()
        self.decision['reviewer'] = self.first['owner']
        self.invalid('separate reviewer')

    def test_scope_drift(self):
        self.first.update(state='Active', decision='D03')
        self.invalid('outside focus')

    def test_assigned_but_incomplete_dependency(self):
        self.assign()
        self.invalid('Unmet dependency')

    def test_ready_is_not_assigned(self):
        self.first['state'] = 'Reviewed'
        validate(self.data)
        self.second['state'] = 'Active'
        self.invalid('delegation log')

    def test_reviewer_and_input_are_required(self):
        self.first['state'] = 'Reviewed'
        h = self.assign()
        validate(self.data)
        h['revision'] = 'main'
        self.invalid('revision')
        h.update(revision='a'*40, reviewer=' ')
        self.invalid('reviewer')

    def test_change_model_and_explain_substitution(self):
        self.first['state'] = 'Reviewed'
        h = self.assign()
        h['model'] = 'Alternate'
        self.invalid('substitution')
        h['substitution'] = 'Test alternate model'
        validate(self.data)

    def test_cannot_claim_legacy_status(self):
        self.first['state'] = 'Reviewed'
        h = self.assign()
        h['basis'] = 'Retrospective'
        self.invalid('Historical')

    def test_one_open_handoff(self):
        self.first['state'] = 'Reviewed'
        h = self.assign()
        self.data['handoffs'].append(dict(h, id='H91', follows='H90'))
        self.invalid('Close and link')

    def test_close_escalate_and_finish(self):
        self.first['state'] = 'Reviewed'
        h = self.assign()
        h.update(finished='2026-12-31', outcome='Unexpected result', state='Stopped',
                 result='latent-training/evidence.md')
        self.second['state'] = 'Stopped'
        validate(self.data)
        escalated = self.assign()
        escalated.update(id='H91', basis='Flagship', model='Astra 6.3', reason='Pivotal')
        self.invalid('Close and link')
        escalated.update(follows='H90')
        validate(self.data)
        self.second['state'] = 'Reviewed'
        escalated.update(state='Reviewed', result='latent-training/evidence.md', finished='2026-12-31')
        self.invalid('outcome')
        escalated.update(outcome='Mock review only')
        validate(self.data)
        self.assertIn('Astra 6.3', markdown(self.data))
        self.assertIn('Sol 6.2', markdown(self.data))

    def test_past_model_survives_policy_change(self):
        # A completed fixture keeps this history test independent of live assignments.
        self.first['state'] = 'Reviewed'
        handoff = self.assign()
        handoff.update(state='Reviewed', result='latent-training/evidence.md',
                       finished='2026-12-31', outcome='Completed routine check')
        self.second['state'] = 'Reviewed'
        before = self.data
        validate(before)
        after = deepcopy(before)
        after['routing']['standard']['model'] = 'Later model'
        validate(after)
        self.assertEqual(before['handoffs'], after['handoffs'])
        self.assertIn('Sol 6.2', markdown(after))

    def test_owner_focus_mismatch(self):
        self.data['briefing']['decision'] = 'D03'
        self.invalid('out of focus')

    def test_briefing_source(self):
        self.data['briefing']['evidence'] = 'E900'
        self.invalid('Unknown briefing evidence')

    def test_missing_reports(self):
        self.data['reports'] = []
        self.invalid('Missing report pairs')

    def test_repeated_report(self):
        pair = self.data['reports'][0]
        pair['guide'] = pair['review']
        self.invalid('Duplicate or invalid report page')

    def test_mismatched_report(self):
        self.data['reports'][0]['guide'] = 'research/multi-agent.md'
        self.invalid('Missing companion link')

    def test_score(self):
        pilot = next(e for e in self.data['experiments'] if e['id']=='E02')
        pilot['gains'][0] += 0.001
        self.invalid('Pilot value differs')


if __name__ == '__main__':
    unittest.main()
