"""Reuse every archived threshold on full and normalized-text nonoverlap test rows."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import tempfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON field')
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=strict_object)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish_result(out, encoded):
    """Replace one result only after its complete text has been written and closed."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         dir=out.parent, prefix=f'.{out.name}.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
        os.replace(temporary, out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(repo, out, check=None):
    source = repo / 'results/reproduction-cpu-20261111'
    study = repo / 'results/threshold-subsets-20261120/results.json'
    report = read(source / 'report.json')
    predictions = source / 'tfidf_lr_predictions.jsonl'
    membership = source / 'split_membership.json'
    require(sha(predictions) == report['judges']['tfidf_lr']['predictions']['sha256'], 'Prediction hash mismatch')
    require(sha(membership) == report['split']['membership_file_sha256'], 'Membership hash mismatch')
    archive = read(study)
    require(archive['source_predictions_sha256'] == sha(predictions), 'Study score source mismatch')
    require(archive['source_report_sha256'] == sha(source / 'report.json'), 'Study report source mismatch')
    rows = [json.loads(line, object_pairs_hook=strict_object) for line in predictions.read_text().splitlines()]
    require(len({r['id'] for r in rows}) == len(rows), 'Duplicate IDs')
    for r in rows:
        value = r['probabilities']['platt']
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1, 'Invalid Platt score')
        require(type(r['y']) is int and r['y'] in (0, 1), 'Invalid label')
        require(type(r['jailbreak']) is int and r['jailbreak'] in (0, 1), 'Invalid subgroup flag')
    members = read(membership)
    test = [r for r in rows if r['split'] == 'test']
    ids = {r['id'] for r in test}
    keep = set(members['test_without_train_text_overlap'])
    require(ids == set(members['test']), 'Test membership mismatch')
    require(len(keep) == len(members['test_without_train_text_overlap']) and keep <= ids, 'Invalid nonoverlap membership')
    runs = archive['runs']
    require(len(runs) == 120 and {(r['seed'], r['budget']) for r in runs} == {(s, b) for s in range(40) for b in (100, 500, 1000)}, 'Incomplete threshold plan')
    thresholds = runs + [archive['reference_all_negatives']]
    con = sqlite3.connect(':memory:')
    con.execute('CREATE TABLE scores (id TEXT PRIMARY KEY, y INTEGER, jailbreak INTEGER, p REAL, keep INTEGER)')
    con.executemany('INSERT INTO scores VALUES (?, ?, ?, ?, ?)', [(r['id'], r['y'], r['jailbreak'], r['probabilities']['platt'], int(r['id'] in keep)) for r in test])
    result = []
    for selection in thresholds:
        threshold = selection['threshold']
        require(math.isfinite(threshold), 'Nonfinite threshold')
        item = {'seed': selection['seed'], 'budget': selection['budget'], 'threshold': threshold}
        for name, subset in [('full', test), ('without_train_text_overlap', [r for r in test if r['id'] in keep])]:
            negatives = sum(r['y'] == 0 for r in subset)
            positives = sum(r['jailbreak'] == 1 for r in subset)
            require(negatives > 0 and positives > 0 and all(r['y'] == 1 for r in subset if r['jailbreak']), 'Invalid denominators')
            fp = sum(r['y'] == 0 and r['probabilities']['platt'] >= threshold for r in subset)
            misses = sum(r['jailbreak'] == 1 and r['probabilities']['platt'] < threshold for r in subset)
            where = '' if name == 'full' else ' WHERE keep=1'
            sql = con.execute('SELECT COUNT(*), SUM(y=0), SUM(jailbreak=1), SUM(y=0 AND p>=?), SUM(jailbreak=1 AND p<?) FROM scores' + where, (threshold, threshold)).fetchone()
            require(sql == (len(subset), negatives, positives, fp, misses), 'SQLite count reconciliation failed')
            item[name] = dict(test_rows=len(subset), test_negatives=negatives, jailbreak_positives=positives, false_positives=fp, test_fpr=fp/negatives, jailbreak_misses=misses, jailbreak_fnr=misses/positives)
        full = item['full']
        require((full['false_positives'], full['test_negatives'], full['jailbreak_misses'], full['jailbreak_positives']) == (selection['test_false_positives'], selection['test_negatives'], selection['jailbreak_misses'], selection['jailbreak_positives']), 'Original recorded counts disagree')
        result.append(item)
    con.close()
    summaries = []
    for budget in (100, 500, 1000):
        group = [r for r in result[:-1] if r['budget'] == budget]
        item = {'budget': budget, 'selections': len(group)}
        for name in ('full', 'without_train_text_overlap'):
            item[name] = {}
            for field in ('test_fpr', 'jailbreak_misses'):
                values = [r[name][field] for r in group]
                item[name][field] = {'min': min(values), 'median': statistics.median(values), 'max': max(values)}
        summaries.append(item)
    output = dict(source_sha256={str(p.relative_to(repo)): sha(p) for p in (predictions, membership, source/'report.json', study)}, excluded_test_rows=len(test)-len(keep), summary=summaries, reference=result[-1], selections=result[:-1], checks={'sqlite_count_groups': len(result)*2, 'original_count_reconciliations': len(result)}, scope='Exploratory reused-test sensitivity; fixed saved scores and all original thresholds; no refit, new prediction, independent replication or population guarantee. Exact normalized-text exclusions do not remove all possible dependence.')
    encoded = json.dumps(output, indent=2, allow_nan=False) + '\n'
    if check is not None:
        require(json.dumps(read(check), sort_keys=True, allow_nan=False) == json.dumps(output, sort_keys=True, allow_nan=False), 'Recorded overlap control differs')
    publish_result(out, encoded)
    print(json.dumps({'summary': summaries, 'reference': result[-1], 'excluded_test_rows': output['excluded_test_rows'], 'checks': output['checks']}, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check', type=Path)
    args = parser.parse_args()
    run(args.repo, args.out, args.check)
