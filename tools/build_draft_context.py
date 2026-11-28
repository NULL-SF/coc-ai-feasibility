"""Build public draft input offline; compiling native truth requires an output."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coc_battle import build_draft_context, attack_options_from_scenario, compile_army_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', type=Path, required=True)
    parser.add_argument('--attack-options', type=Path)
    parser.add_argument('--scouting', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--army-plan', type=Path)
    parser.add_argument('--compiled-output', type=Path)
    args = parser.parse_args()
    if bool(args.army_plan) != bool(args.compiled_output):
        parser.error('--army-plan and --compiled-output must be supplied together')
    inputs = {p.resolve() for p in (args.scenario, args.attack_options, args.scouting, args.army_plan) if p}
    outputs = [p.resolve() for p in (args.output, args.compiled_output) if p]
    if any(p in inputs for p in outputs):
        parser.error('Output must not overwrite any input file')
    if len(outputs) != len(set(outputs)):
        parser.error('Public context and environment truth need separate output files')
    read = lambda p: json.loads(p.read_text()) if p else None
    scenario = read(args.scenario)
    profile = read(args.attack_options)
    context = build_draft_context(scenario, profile, scouting=read(args.scouting))
    if args.compiled_output:
        compiled = compile_army_plan(scenario, profile if profile is not None else attack_options_from_scenario(scenario),
                                    read(args.army_plan))
        args.compiled_output.write_text(json.dumps(compiled, ensure_ascii=False, indent=2)+'\n')
    text = json.dumps(context, ensure_ascii=False, indent=2)+'\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
