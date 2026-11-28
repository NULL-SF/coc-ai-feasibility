"""Export actual delivered layers and state tensor shapes without training."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'releases/current'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/model-layer-inventory.json')
    args = parser.parse_args()
    from policy import load_policy
    from coc_battle.entity_schema import KEYS, KINDS, ROLES, STATES, BRANCHES, type_vocabulary, categories, registry_manifest
    from coc_battle.unified_actions import FIELDS, OPERATIONS
    model = load_policy('cpu')
    report = {'parameters': sum(p.numel() for p in model.parameters()),
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'groups': {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()},
              'manifest': model.checkpoint_manifest(),
              'schema': {'keys': len(KEYS), 'kinds': list(KINDS), 'roles': list(ROLES), 'states': list(STATES), 'branches': list(BRANCHES), 'types': len(type_vocabulary()), 'categories': len(categories()), 'registry': registry_manifest()},
              'fields': FIELDS, 'operations': OPERATIONS,
              'layers': [{'path': name, 'class': type(module).__name__, 'repr': str(module), 'own_parameters': sum(p.numel() for p in module.parameters(recurse=False))} for name, module in model.named_modules() if not list(module.children())],
              'state_tensors': [{'name': name, 'shape': list(value.shape), 'dtype': str(value.dtype)} for name, value in model.state_dict().items()]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'parameters': report['parameters'], 'trainable_parameters': report['trainable_parameters'], 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__': main()
