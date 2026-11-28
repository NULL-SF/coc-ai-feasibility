"""Recover complete gzip members after interrupted workers; fix siege metrics."""
import gzip,hashlib,json,re,zlib
from pathlib import Path


def recover(directory):
    directory=Path(directory);path=directory/'episodes.jsonl.gz';data=path.read_bytes()
    starts=[m.start() for m in re.finditer(b'\x1f\x8b\x08[\x00\x08]',data)]
    if not starts or starts[0]!=0:raise ValueError('Missing gzip header')
    rows=[];unfinished=0
    for first,last in zip(starts,starts[1:]+[len(data)]):
        decoder=zlib.decompressobj(31);body=decoder.decompress(data[first:last]);unfinished+=not decoder.eof
        for line in body.splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:
                if line==body.splitlines()[-1]:continue
                raise
    corrected=0
    for row in rows:
        lookup={r['type_id']:r for r in row['profile']['army']}
        population=sum(r['count']*lookup[r['type_id']]['housing'] for r in row['plan']['army'] if not lookup[r['type_id']]['siege'])
        if population!=row['population']:
            row['population_including_siege_before_fix']=row['population'];row['population']=population;corrected+=1
    archive=directory/'episodes.before-recovery.jsonl.gz'
    if archive.exists():raise ValueError('Recovery already performed')
    tmp=directory/'episodes.recovered.jsonl.gz'
    with gzip.open(tmp,'wt',compresslevel=1) as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'))+'\n')
    # Validate all recovered records through the ordinary gzip reader.
    with gzip.open(tmp,'rt') as stream:assert [json.loads(l) for l in stream]==rows
    events=[json.loads(l) for l in (directory/'metrics.jsonl').read_text().splitlines()]
    for e in events:
        if e['event']!='update':continue
        used=[r for r in rows if r['label']=='train' and r['version']==e['version']-1][-e['episodes']:]
        if len(used)!=e['episodes']:raise ValueError('Cannot identify the completed PPO batch')
        e['population_ratio_including_siege_before_fix']=e['population_ratio']
        e['population_ratio']=sum(r['population']/r['profile']['capacities']['army_housing'] for r in used)/len(used)
    # Caller must stop the writer before replacing these files.
    path.rename(archive);tmp.replace(path)
    (directory/'metrics.before-recovery.jsonl').write_bytes((directory/'metrics.jsonl').read_bytes())
    (directory/'metrics.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    report=dict(complete_records=len(rows),gzip_members=len(starts),unfinished_members=unfinished,
        corrected_population_records=corrected,original_sha256=hashlib.sha256(data).hexdigest(),
        changed_fields='population metrics only; original scores, native commands, profiles and plans preserved')
    (directory/'journal-recovery.json').write_text(json.dumps(report,indent=2));return report
