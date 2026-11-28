"""Compare optimized transport with its saved predecessor on a full native replay."""
import importlib.util
import json
from pathlib import Path

import torch

from coc_battle import HeadlessBattle
import coc_battle.environment as environment
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record


def main():
    out = Path('runs/pipeline-bottleneck-20261117')
    spec = importlib.util.spec_from_file_location('reference_decode', out/'packed_battle_observations_before.py')
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    original = environment.PackedObservations
    counters = dict(batches=0, snapshots=0, entities=0)

    class Checked(original):
        def __init__(self, rpc):
            super().__init__(rpc)
            self.reference = reference.PackedObservations(rpc)

        def decode(self, payload, start, expected_count):
            actual = super().decode(payload, start, expected_count)
            assert actual == self.reference.decode(payload, start, expected_count)
            assert self.data_names == self.reference.data_names
            assert self.last_packets == self.reference.last_packets
            counters['batches'] += 1
            counters['snapshots'] += len(actual)
            counters['entities'] += sum(len(f['entities']) for f in actual)
            return actual

    root = Path('runs/layout-exploration-20261116')
    entry = torch.load(root/'feedforward-replay-native-fixture.pt', map_location='cpu', weights_only=False)['outcomes'][0]
    catalog = json.loads((root/'catalog.json').read_text())
    record = next(r for r in catalog['eligible'] if r['entry']['id'] == entry['layout_id'])
    scenario, _ = task_from_record(record, 94000)
    profile = entry['profile']
    environment.PackedObservations = Checked
    try:
        with HostBionicService() as service, HeadlessBattle(backend='host-bionic', host_service=service, policy_observer=True, reuse_runtime=True) as env:
            env.reset(scenario, attack_options=profile, army_plan=entry['plan'])
            for interval in entry['journal']:
                if env.frame['ended']:
                    break
                assert env.frame['step'] == interval['step']
                commands = [{k: v for k, v in c.items() if k in ('kind', 'data', 'x', 'y', 'level', 'offset')} for c in interval['commands']]
                result = env.advance(interval['ticks'], commands, endpoint_only=False)
                assert all(c['result'] == 0 for c in result['commands'])
            outcome = env.stepper.exports_sync.battle_outcome(hex(env.env.level), hex(env.env.mode))
            assert outcome == entry['outcome'] and env.frame['step'] == entry['ticks']
    finally:
        environment.PackedObservations = original
    report = dict(passed=True, **counters, ticks=entry['ticks'], identical_terminal_outcome=True,
                  scope='Every returned tick snapshot, field, data-name cache and packet equals prior decoder over complete original battle. Transport optimization; CPU simulation unchanged.')
    (out/'native-decode-audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
