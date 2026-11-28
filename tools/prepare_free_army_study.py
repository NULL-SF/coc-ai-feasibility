"""Prepare an ordinary-home, all-TH free-army study without starting training."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from training.layout_selection import exclusion_reason, POLICY
from training.layout_tasks import reinforced_attack_profile


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/attack-model-research-20261119-max/catalog-max.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/free-army-all-townhalls-20261121'))
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    eligible, rejected = [], deepcopy(source.get('rejected', []))
    profiles = {}
    for original in source['eligible']:
        reason = exclusion_reason(original['entry'])
        if reason:
            rejected.append(dict(entry=original['entry'], error=reason, exclusion_type='source-purpose'))
            continue
        item = deepcopy(original)
        th = item['entry']['townhall']
        if th not in profiles:
            profiles[th] = reinforced_attack_profile(th)
        item['profile'] = deepcopy(profiles[th])
        eligible.append(item)
    # Deterministic TH-stratified 85/15 holdout, with whole families assigned.
    target = round(len(eligible) * .15)
    totals = Counter(i['entry']['townhall'] for i in eligible)
    quotas = {th: min(n-1, max(1, int(n*.15))) if n > 1 else 0
              for th, n in totals.items()}
    while sum(quotas.values()) < target:
        th = max((th for th in totals if quotas[th] < totals[th]-1),
                 key=lambda th: (totals[th]*.15-quotas[th], -th))
        quotas[th] += 1
    groups = defaultdict(list)
    for item in eligible:
        groups[item['family']].append(item)
    selected = set()
    counts = Counter()
    while sum(counts.values()) < target:
        candidates = []
        for family, rows in groups.items():
            if family in selected or sum(counts.values())+len(rows) > target:
                continue
            delta = Counter(i['entry']['townhall'] for i in rows)
            if any(counts[th]+n >= totals[th] for th, n in delta.items()):
                continue
            gain = sum((counts[th]-quotas[th])**2 -
                       (counts[th]+n-quotas[th])**2 for th, n in delta.items())
            tie = hashlib.sha256(('free-army-85-15-v1:'+family).encode()).hexdigest()
            candidates.append((-gain, tie, family, delta))
        if not candidates:
            raise ValueError('Cannot meet holdout quota without family leakage')
        _, _, family, delta = min(candidates)
        selected.add(family)
        counts.update(delta)
    changes = []
    for item in eligible:
        old = item['split']
        item['source_split'] = old
        item['split'] = 'validation' if item['family'] in selected else 'train'
        if old != item['split']:
            changes.append(dict(id=item['entry']['id'], family=item['family'],
                                previous=old, current=item['split']))
    assert sum(i['split']=='validation' for i in eligible) == target
    assert set(i['split'] for i in eligible) == {'train', 'validation'}
    families = defaultdict(set)
    for item in eligible:
        families[item['family']].add(item['split'])
    assert all(len(splits) == 1 for splits in families.values()), 'Family leakage'
    assert all(exclusion_reason(i['entry']) is None for i in eligible)
    assert len({i['entry']['id'] for i in eligible}) == len(eligible)
    assert len(eligible) + len(rejected) == source['summary']['raw']
    coverage = {str(th): dict(Counter(i['split'] for i in eligible if i['entry']['townhall'] == th))
                for th in sorted(profiles)}
    catalog = dict(source)
    catalog.update(eligible=eligible, rejected=rejected,
        attack_policy='same-townhall-max-offense-with-castle-free-army-v1',
        account_policy='Model selects army, spells, heroes, equipment, modes and reinforcements from same-TH legal maximum account options.',
        exclusion_policy=POLICY,
        preparation_source=dict(path=str(args.source), sha256=hashlib.sha256(args.source.read_bytes()).hexdigest()),
        summary=dict(raw=source['summary']['raw'], eligible=len(eligible), rejected=len(rejected),
                     townhalls=dict(Counter(i['entry']['townhall'] for i in eligible)),
                     kinds=dict(Counter(i['entry']['kind'] for i in eligible)),
                     splits=dict(Counter(i['split'] for i in eligible)), by_townhall_split=coverage))
    catalog['split_adjustments'] = changes
    catalog['sparse_townhalls'] = [th for th, counts in coverage.items() if not counts.get('validation')]
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/'catalog.json', catalog)
    comparison = {}
    root = Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
    for arm in ('gru', 'transformer'):
        records = []
        path = root/f'typed-memory-{arm}-fresh-20261121-direct/metrics.jsonl'
        for line in path.open():
            row = json.loads(line)
            if row['event'] in ('validation', 'validation-greedy'):
                records.append({k: row[k] for k in ('event', 'version', 'three_star_rate', 'mean_stars', 'mean_damage', 'cases')})
        comparison[arm] = records
    write(args.output/'memory-validation.json', comparison)
    protocol = dict(state='data-prepared-integration-pending', catalog=str(args.output/'catalog.json'),
        catalog_sha256=hashlib.sha256((args.output/'catalog.json').read_bytes()).hexdigest(),
        army_selection='model-autoregressive', fixed_attack=None,
        sampling='Balance townhalls, then sample training layout families; report both TH-macro and pooled results.',
        splits='85/15 training/detection only; validation is the detection split identifier used by existing loaders. Deterministic TH-stratified whole-family assignment. No separate test split. Single-layout THs stay in training.',
        profile_source='Use each catalog record profile, including original recipient-castle limits.',
        baseline=dict(architecture='hybrid', map_channels=32, residual_blocks=2,
                      combat_memory='causal-transformer', memory_context=128, native_positions=True),
        architecture_queue=[
            dict(name='baseline', change='Free-army typed hybrid + combat causal Transformer'),
            dict(name='candidate-map-attention', change='Only enable resource_map_attention'),
            dict(name='position-conditioned-count', change='Only condition combat count on selected location'),
            dict(name='branch-entropy', change='Only separate operation/count/coarse/fine entropy coefficients'),
            dict(name='tbptt32', change='Only increase TBPTT from16 to32'),
            dict(name='local-offset-context', change='Only add local map window and count to offset head')],
        comparison='Start each architecture from fresh matched seed/common weights where shapes permit; same catalog, sampling, budgets and evaluation. Compare promising changes individually before combinations. Retain a GRU reference.',
        required_integration=[
            'Typed draft observations: options, selected counts, remaining capacities, pending gear/mode and finish operation.',
            'Allow typed draft phase in SpatialBackbone and encode draft candidates through same typed encoder.',
            'Remove fixed-only typed training guard only after dynamic compiled plans pass combat observation checks.',
            'task_from_record currently regenerates no-castle profile: explicitly consume prepared record profiles.',
            'Generalize multi-GPU GRPO beyond combat-only episodes to train draft and combat, with balanced phase losses.',
            'Make draft memory architecture explicit: current draft defaults to GRU even when combat uses Transformer.',
            'Add TH-balanced training sampling and per-TH validation summaries.',
            'Preflight sampled legal drafts, native combat, replay log-prob, draft/backbone/combat gradients and checkpoint reload on represented THs.'],
        launch_ready=False)
    write(args.output/'protocol.json', protocol)
    print(json.dumps(dict(output=str(args.output), summary=catalog['summary'], launch_ready=False), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
