"""Lossless chunked episode journal, separate from policy features and pixels."""
import gzip
import hashlib
import json
from pathlib import Path


class EpisodeWriter:
    def __init__(self, directory, environment, *, policy_version='untrained', visibility='omniscient-debug'):
        self.path=Path(directory)/environment.episode_id
        self.path.mkdir(parents=True,exist_ok=False)
        self.env=environment
        scenario=json.dumps(environment.initial_scenario,sort_keys=True,separators=(',',':')).encode()
        (self.path/'scenario.json').write_bytes(scenario)
        self.manifest={'format':'coc-episode-v1','episode_id':environment.episode_id,
            'structured_input_schema':'coc-policy-input-v1',
            'engine_version':'18.647.5','tick_ms':16,'policy_version':policy_version,'visibility':visibility,
            'scenario_sha256':hashlib.sha256(scenario).hexdigest(),'chunks':[],'complete':False,
            'source_sha256':{str(p.relative_to(Path(__file__).resolve().parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__).with_name(name) for name in
                    ('environment.py','structured_input.py','profiles.py','draft_context.py','army_plan.py','scenario_sampler.py')]}}
        if getattr(environment, 'attack_options', None) is not None:
            self.manifest['draft'] = {}
            for name in ('attack_options', 'army_plan'):
                payload = json.dumps(getattr(environment, name), sort_keys=True, separators=(',', ':')).encode()
                filename = name.replace('_', '-')+'.json'
                (self.path/filename).write_bytes(payload)
                self.manifest['draft'][name] = {'file': filename, 'sha256': hashlib.sha256(payload).hexdigest()}
        self.next_step=0
        self.append({'episode_id':environment.episode_id,'frames':[environment.frame],
                     'packed_frames':environment.decoder.last_packets.copy(),'commands':[]},decisions=[])

    def append(self, batch, *, decisions):
        if self.manifest['complete']:
            raise ValueError('Episode already finalized')
        if batch['episode_id']!=self.manifest['episode_id']:
            raise ValueError('Wrong episode')
        frames=batch['frames'];packets=batch['packed_frames']
        if not frames or len(frames)!=len(packets) or [f['step'] for f in frames]!=list(range(self.next_step,self.next_step+len(frames))):
            raise ValueError('Missing, duplicate or reordered observation ticks')
        index=len(self.manifest['chunks']);name=f'{index:06d}.bin.gz';payload=b''.join(packets)
        tmp=self.path/(name+'.tmp')
        with gzip.open(tmp,'wb',compresslevel=1) as stream:stream.write(payload)
        tmp.replace(self.path/name)
        details={'decisions':decisions,'commands':[{k:v for k,v in c.items() if k!='pointer'} for c in batch['commands']]}
        (self.path/f'{index:06d}.actions.json').write_text(json.dumps(details,separators=(',',':')))
        self.manifest['chunks'].append({'file':name,'first_step':frames[0]['step'],'last_step':frames[-1]['step'],
            'frames':len(frames),'raw_sha256':hashlib.sha256(payload).hexdigest()})
        self.next_step=frames[-1]['step']+1
        self._commit()

    def _commit(self):
        # The packed native pointers are transport dictionary keys, never model inputs.
        self.manifest['data_names']={str(k):v for k,v in self.env.decoder.names.items()}
        tmp=self.path/'manifest.json.tmp';tmp.write_text(json.dumps(self.manifest,indent=2)+'\n');tmp.replace(self.path/'manifest.json')

    def finish(self, *, terminated, truncated=False, reason=None):
        if bool(terminated)!=bool(self.env.frame['ended']):
            raise ValueError('Termination must match native state')
        if not terminated and not truncated:
            raise ValueError('An unfinished battle must be explicitly truncated')
        if self.next_step!=self.env.frame['step']+1:
            raise ValueError('Unwritten final observations')
        self.manifest.update(complete=True,terminated=terminated,truncated=truncated,reason=reason)
        self._commit()


def iter_episode_frames(directory, *, allow_incomplete=False):
    """Read original observations without an Android runtime or render process."""
    from ._legacy import NATIVE
    from packed_battle_observations import PackedObservations
    path=Path(directory);manifest=json.loads((path/'manifest.json').read_text())
    if manifest['format']!='coc-episode-v1' or (not manifest['complete'] and not allow_incomplete):
        raise ValueError('Unsupported or incomplete episode')
    decoder=PackedObservations(None)
    decoder.names={int(k):v for k,v in manifest['data_names'].items()}
    start=-1
    for chunk in manifest['chunks']:
        if chunk['first_step']!=start+1 or chunk['last_step']!=start+chunk['frames']:
            raise ValueError('Corrupt episode chunk index')
        name=chunk['file']
        if Path(name).name!=name:
            raise ValueError('Invalid chunk path')
        raw=gzip.decompress((path/name).read_bytes())
        if hashlib.sha256(raw).hexdigest()!=chunk['raw_sha256']:
            raise ValueError('Corrupt observation chunk')
        frames=decoder.decode(raw,start,chunk['frames'])
        if len(frames)!=chunk['frames']:
            raise ValueError('Unexpected truncated chunk')
        yield from frames
        start=frames[-1]['step']
