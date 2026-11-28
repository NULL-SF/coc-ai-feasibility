import json,struct

def queue_raw(b, kind, payload):
    r=b.runtime
    types={'siege':(7885,0xe124b0),'reinforcement':(7853,0xe117a0),'unload':(7183,0xe2bb90)}
    number,loader=types[kind]
    slot=r.alloc(8);r.call(0xe02c60,slot,number);command=r.read64(slot)
    if not command:raise RuntimeError('null factory')
    value={'base':{'t':b.env.integer(b.env.level+0x60)},**payload}
    if kind=='unload':value={'t':b.env.integer(b.env.level+0x60),**payload}
    r.call(loader,command,r.parse_json(value))
    b.env.queued.append({'kind':kind,**payload,'pointer':command,'command_type':number})
    r.call(0xe06550,r.read64(b.env.mode+24),slot)
    return command

def inventory(b):
    r=b.runtime;result=[]
    for offset in (0x1c8,0x1d0,0x1d8):
        a=r.read64(b.env.attacker+offset);items=[]
        for index in range(b.env.integer(a+12)):
            row=r.read64(r.read64(a)+index*8);data=r.read64(row)
            items.append({'data':b.env.integer(data+24),'name':r.string_value(data+8).decode(),'level':b.env.integer(row+8),'count':b.env.integer(row+12)})
        result.append({'offset':hex(offset),'items':items})
    return result

def brief(b):
    return {'step':b.env.step_index,'commands':b.commands,'inventory':inventory(b),
            'units':[x for x in b.observe()['entities'] if x['kind']!=0]}
