"""Compare recorded typed attributes with the JSON actually fed to v3.

This audits the observation/encoder boundary, not the upstream catalog schema.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coc_battle.entity_schema import KINDS, ROLES, type_vocabulary
from training.v3_set_encoder import typed_json


def audit(path, samples):
    with path.open('rb') as stream:
        episodes = pickle.load(stream)
    steps = [s for e in episodes for s in e['steps']]
    indices = sorted({i * (len(steps)-1) // max(1, samples-1)
                      for i in range(min(samples, len(steps)))})
    counts = Counter()
    skipped = Counter()
    identities = {v: k for k, v in type_vocabulary().items()}
    for index in indices:
        observation = steps[index]['observation']
        payload = observation['typed_entities']
        roots = list(payload['entities']) + list(payload['resources']) + [payload['context']]
        roots += [t['node'] for a in observation['legal_actions'] for t in a['choices']]
        converted = typed_json(roots)
        assert len(roots) == len(converted)
        seen = set()

        def compare(node, encoded):
            key = (id(node.graph), node.index) if hasattr(node, 'graph') else id(node)
            if key in seen:
                return
            seen.add(key)
            if isinstance(node, dict):
                attrs = node['attributes']
                children = node['configuration']
                kind, role, ident = node['kind'], node['role'], node['type_index']
            else:
                attrs = pickle.loads(zlib.decompress(node.blob) if node.digest else node.blob)
                children = node.children
                kind, role, ident = KINDS[node.kind], ROLES[node.role], node.type_index
            assert encoded['kind'] == kind and encoded['role'] == role
            assert encoded['type'] == 'catalog:' + str(identities.get(ident, 0))
            expected = []
            for attribute in attrs:
                counts['source_attributes'] += 1
                counts['status_' + attribute['status']] += 1
                if attribute['status'] == 'not_applicable':
                    skipped[attribute['key']] += 1
                    continue
                value = attribute.get('raw_value', attribute['value']) if attribute['status'] == 'known' else None
                if hasattr(value, 'tolist'):
                    value = value.tolist()
                expected.append(dict(name=attribute['key'], branch=attribute['branch'],
                                     status=attribute['status'], value_type=attribute['value_type'], value=value))
            assert list(encoded['attributes'].members) == expected
            counts['encoded_attributes'] += len(expected)
            nested = encoded['configuration'].members
            assert len(children) == len(nested)
            counts['nodes'] += 1
            counts['configuration_edges'] += len(children)
            for child, actual in zip(children, nested):
                compare(child, actual)

        for node, encoded in zip(roots, converted):
            compare(node, encoded)
        counts['root_occurrences'] += len(roots)
    return dict(source=str(path), available_decisions=len(steps), sampled_decisions=len(indices),
                counts=dict(counts), omitted_not_applicable=dict(skipped),
                unexpected_attribute_or_configuration_mismatches=0,
                scope='Recorded typed observation through typed_json; upstream schema is separately filtered.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    result = audit(args.recordings, args.samples)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
