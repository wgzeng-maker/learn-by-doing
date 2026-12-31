"""Check research records offline. --write also regenerates the Markdown work log."""
import argparse
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
from urllib.parse import urlsplit

root = Path(__file__).resolve().parents[1]
record = root / 'research/desk.json'
log = root / 'research/delegation.md'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(row, *keys):
    for key in keys:
        require(isinstance(row.get(key), str) and row[key].strip(),
                f"{row.get('id', 'record')} needs {key}")


def file_at(name):
    require(isinstance(name, str) and re.fullmatch(r'[a-zA-Z0-9._/-]+', name)
            and not Path(name).is_absolute() and '..' not in Path(name).parts,
            f'Invalid local reference {name}')
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.is_file(), f'Missing source {name}')
    return path


def index(data, key, prefix):
    result = {}
    for r in data[key]:
        fields(r, 'id')
        require(re.fullmatch(prefix + r'[0-9]{2,}', r['id']) and r['id'] not in result,
                f"Invalid or duplicate ID {r['id']}")
        result[r['id']] = r
        if key != 'handoffs':
            fields(r, 'title', 'source')
            file_at(r['source'])
    return result


def check_run(task, decision):
    require(decision['status'] == 'Approved', 'Unapproved training decision')
    fields(decision, 'protocol', 'reviewer', 'approvedBy', 'budget', 'protocolSha256')
    require(decision['reviewer'] != task['owner'], 'Run requires a separate reviewer')
    protocol = file_at(decision['protocol'])
    require(protocol.stat().st_size and sha256(protocol.read_bytes()).hexdigest()
            == decision['protocolSha256'], 'Protocol changed after review')


def check_handoffs(data, work):
    latest = {}
    for h in index(data, 'handoffs', 'H').values():
        fields(h, 'task', 'model', 'agent', 'basis', 'reason', 'budget',
               'assignedBy', 'reviewer', 'state')
        wid = h['task']
        require(wid in work and work[wid]['execution'] == 'Specialist',
                f'Unknown or non-delegated task {wid}')
        require(h['state'] in {'Active', 'Reviewed', 'Stopped'}, 'Bad handoff state')
        require(h['basis'] in {'Standard', 'Flagship', 'Retrospective'}, 'Unknown selection basis')
        prev = latest.get(wid)
        if prev:
            require(prev['state'] != 'Active' and h.get('follows') == prev['id'],
                    'Close and link the previous handoff first')
        else:
            require('follows' not in h, 'Missing previous handoff')
        if h['basis'] == 'Retrospective':
            require(wid in {f'W{n:02}' for n in range(5, 12)} and not prev
                    and h['id'] == 'H' + wid[1:] and h['state'] == 'Reviewed',
                    'Historical exemption only covers the seven original reviews')
        else:
            fields(h, 'revision', 'started')
            require(re.fullmatch('[0-9a-f]{40}', h['revision']), 'Missing input revision')
            start = date.fromisoformat(h['started'])
            require(start <= date.fromisoformat(data['updated']), 'Update date precedes assignment')
            if prev and 'finished' in prev:
                require(start >= date.fromisoformat(prev['finished']), 'Overlapping handoffs')
            if h['state'] == 'Active':
                expected = data['routing'][h['basis'].lower()]['model']
                if expected != h['model']:
                    fields(h, 'substitution')
            else:
                fields(h, 'finished')
                require(start <= date.fromisoformat(h['finished']) <= date.fromisoformat(data['updated']),
                        'Inconsistent completion date')
        if h['state'] != 'Active':
            fields(h, 'outcome', 'result')
            file_at(h['result'])
        else:
            require('finished' not in h, 'Active assignment already finished')
        latest[wid] = h
    for wid, w in work.items():
        if w['execution'] == 'Lead':
            continue
        last = latest.get(wid)
        state = last['state'] if last else None
        allowed = {'Planned': {None, 'Stopped'}, 'Active': {'Active'}, 'Running': {'Active'},
                   'Reviewed': {'Reviewed'}, 'Blocked': {None, 'Stopped'}, 'Stopped': {'Stopped'}}
        require(state in allowed[w['state']], f"{wid} state conflicts with delegation log")


def check_scores(pilot):
    with (root / 'latent-training/scores.csv').open() as f:
        scores = list(csv.DictReader(f))
    require(len(pilot['seeds']) == len(pilot['gains']) == 8 and
            len(set(pilot['seeds'])) == 8 and len(scores) == 8*32, 'Bad seed or row count')
    for seed, gain in zip(pilot['seeds'], pilot['gains']):
        group = [r for r in scores if int(r['seed']) == seed]
        require({int(r['family']) for r in group} == set(range(1, 33)), 'Bad family count')
        expected = mean(float(r['answer_loss']) - float(r['lesson_loss']) for r in group)
        require(abs(expected - gain) < 1e-8, f'Pilot value differs at seed {seed}')


def check_reports(data):
    """Each registered guide and review should lead to its companion page."""
    reports = data.get('reports')
    require(isinstance(reports, list) and reports, 'Missing report pairs')
    seen = set()
    for pair in reports:
        fields(pair, 'title', 'guide', 'review')
        paths = [file_at(pair[k]) for k in ('guide', 'review')]
        for page in paths:
            require(page.suffix == '.md' and page not in seen, 'Duplicate or invalid report page')
            seen.add(page)
        for page, other in (paths, paths[::-1]):
            urls = re.findall(r'\]\(([^)]+)\)', page.read_text())
            links = {(page.parent / u.split('#')[0]).resolve() for u in urls
                     if not u.startswith('#') and '://' not in u}
            require(other in links, f'Missing companion link in {page.name}')


def validate(data):
    fields(data, 'updated', 'mission', 'focus')
    date.fromisoformat(data['updated'])
    require(data['version'] == 1, 'Unsupported schema')
    check_reports(data)
    for tier in ('standard', 'flagship'):
        fields(data['routing'][tier], 'model', 'use')
    decisions = index(data, 'decisions', 'D')
    work = index(data, 'work', 'W')
    require(data['focus'] in decisions, 'Unknown focus')
    for d in decisions.values():
        require(d['status'] in {'Proposed', 'Approved', 'Paused', 'Deferred', 'Closed'}, d['id'])
        fields(d, 'owner', 'reason', 'next', 'revisit')
    for t in work.values():
        fields(t, 'owner', 'area', 'action', 'execution')
        require(t['decision'] in decisions and t['execution'] in {'Lead', 'Specialist'}, t['id'])
        require(t['state'] in {'Planned', 'Active', 'Running', 'Reviewed', 'Blocked', 'Stopped'},
                t['id'])
        require(isinstance(t['needs'], list) and set(t['needs']) <= work.keys(),
                'Unknown dependency')
    done = set()

    def visit(k, chain):
        if k in done:
            return
        require(k not in chain, f'Circular dependency {k}')
        for n in work[k]['needs']:
            visit(n, chain | {k})
        done.add(k)

    for key in work:
        visit(key, set())
    for t in work.values():
        if t['state'] in {'Active', 'Running'}:
            decision = decisions[t['decision']]
            require(t['decision'] == data['focus'] and decision['status'] in {'Proposed', 'Approved'},
                    'Active work outside focus')
            require(all(work[n]['state'] == 'Reviewed' for n in t['needs']), 'Unmet dependency')
            if t['state'] == 'Running':
                check_run(t, decision)
    check_handoffs(data, work)
    for article in data['reading']:
        fields(article, 'area', 'why', 'title', 'url', 'source')
        file_at(article['source'])
        url = urlsplit(article['url'])
        require(url.scheme == 'https' and url.hostname, 'Reading requires HTTPS')
    experiments = index(data, 'experiments', 'E')
    for e in experiments.values():
        require('decision' not in e or e['decision'] in decisions, 'Unknown decision')
        fields(e, 'status', 'scope', 'test', 'interval', 'estimate', 'question', 'result', 'limit', 'cost')
    check_scores(experiments['E02'])
    brief = data['briefing']
    fields(brief, 'change', 'impact', 'recommendation', 'checkpoint', 'ask')
    require(brief['decision'] == data['focus'], 'Owner briefing is out of focus')
    require(brief['attention'] in {'None', 'Optional', 'Needed'}, 'Unknown attention')
    require(isinstance(brief['revision'], int) and brief['revision'] > 0, 'Bad briefing revision')
    require(brief['evidence'] in experiments, 'Unknown briefing evidence')
    require(1 <= len(brief['options']) <= 3, 'Too many or too few directions')
    for option in brief['options']:
        fields(option, 'title', 'text')


def cell(s):
    return ' '.join(s.split()).replace('|', r'\|')


def markdown(data):
    tasks = {w['id']: w for w in data['work']}
    lines = [
        '# Multi-agent work log', '',
        '[Research desk](README.md) · [Source records](desk.json) · '
        '[Handoff checklist](../latent-training/handoff.md) · '
        '[History](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/desk.json)', '',
        'Weiguo sets direction. Codex leads research and engineering and reviews the integrated recommendation.',
        '', '## Model choice', '',
        'Assess difficulty, promise, error cost and compute before delegating. '
        'Reassess if the stakes change. Preserve the earlier model and link any follow-up.', '']
    for tier in ('flagship', 'standard'):
        choice = data['routing'][tier]
        lines.append(f"- **{choice['model']}** · {choice['use']}")
    lines.extend(['', '## Assignments', '',
                  'The retrospective entries reconstruct earlier work. Three Sol agents produced five '
                  'component reports and two reviews before this policy. Their exact starting revisions, '
                  'dates and agent costs were unrecorded. Codex edited the reports.', '',
                  '| Task | Agent and model | Status | Evidence and disposition |',
                  '|---|---|---|---|'])
    for h in reversed(data['handoffs']):
        w = tasks[h['task']]
        ref = f"{w['id']} · {w['decision']}"
        agent = f"{cell(h['agent'])} · {cell(h['model'])}"
        text = cell(h.get('outcome', w['action']))
        source = h.get('result', w['source'])
        lines.append(f"| [{ref}](../{source}) | {agent} | {h['state']} | {text} |")
    lines += ['', '## Assignment details', '',
              'Codex assigned and reviewed the retrospective entries. The team used no training budget for these reviews.', '']
    for h in reversed(data['handoffs']):
        if h['basis'] == 'Retrospective':
            continue
        w = tasks[h['task']]
        url = 'https://github.com/wgzeng-maker/learn-by-doing/tree/' + h['revision']
        lines.extend([f"### {h['id']} · {h['task']} · {w['title']}", '',
                      f"{h['started']} · {h['state']} · [Input revision]({url})", '',
                      f"{h['assignedBy']} assigned {h['model']} ({h['agent']}). {h['reason']}",
                      '', f"**Scope and cost** · {h['budget']}", '',
                      f"**Reviewer** · {h['reviewer']}"])
        for key in ('finished', 'follows', 'substitution'):
            if h.get(key):
                lines[-1] += f" · {key.capitalize()} {h[key]}"
        lines.append('')
    lines += ['[How to update these records](README.md#updating-the-desk)', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Update the generated work log')
    args = parser.parse_args()
    desk = json.loads(record.read_text())
    validate(desk)
    output = markdown(desk)
    if args.write:
        log.write_text(output)
    require(output == log.read_text(), 'Stale work log. Run python research/check.py --write')
    print('Research desk checks passed.')
