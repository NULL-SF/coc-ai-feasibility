"""Owned original Bionic logic-only battle on Android or host Linux.

Every native tick executes; snapshots can be per-tick or at decision endpoints. Returned actions are structural candidates,
not a recovered native legal-action mask. Native commands remain authoritative.
"""
import json
import math
import subprocess
import struct
import sys
import time
import uuid
from ._legacy import ROOT, NATIVE
from android_native_bridge import AndroidNativeRuntime, SCRIPT
from battle_environment import BattleEnvironment
from extended_battle_inputs import make_home, make_avatar, fill_inventory
from extended_scenario import validate_scenario
from input_validation import integer
from native_command_observer import COMMANDS
from native_command_queue import SOURCE as COMMAND_QUEUE
from native_fast_observer import SOURCE as FAST_OBSERVER
from original_deployment_actions import validate_kind
from reinforcement_selection import validate_sequence
from original_data_catalog import record
from original_battle_mode import load_original_attack
from packed_battle_observations import PackedObservations


SOURCE = 'const api=(()=>{' + SCRIPT.replace('rpc.exports={', 'return {').replace('rpc.exports.call(', 'api.call(') + '})();\n'
SOURCE += "const m=Process.getModuleByName('libg.so');\n" + FAST_OBSERVER
SOURCE += 'const commandAPI=(()=>{' + COMMANDS.replace('rpc.exports={', 'return {') + '})();\n'
SOURCE += 'rpc.exports={' + COMMAND_QUEUE + r''',
names(addresses){return snapshotDataNames(addresses);},
snapshot(level,mode,attacker,inventory,step){return join(packedSnapshot(level,mode,attacker,inventory,step));},
advance(mode,level,attacker,inventory,start,count,actions){
 const frames=[];
 for(let i=0;i<count;i++){
  for(const a of actions)if(a.offset===i)rpc.exports.queue(mode,level,a,Math.round((a.x||0)*512),Math.round((a.y||0)*512));
  api.call(0x102eb00,[mode]);
  const parts=packedSnapshot(level,mode,attacker,inventory,start+i+1);
  frames.push(...parts);
  if(new DataView(parts[0]).getUint32(20,true))break;
 }
 return join(frames);
},
advanceEndpoint(mode,level,attacker,inventory,start,count,actions){
 let last=start;const log=ptr(level).add(0x40).readPointer();
 for(let i=0;i<count;i++){
  for(const a of actions)if(a.offset===i)rpc.exports.queue(mode,level,a,Math.round((a.x||0)*512),Math.round((a.y||0)*512));
  api.call(0x102eb00,[mode]);last=start+i+1;
  if(log.add(0x1ba).readU8())break;
 }
 return join(packedSnapshot(level,mode,attacker,inventory,last));
},
advanceIdle(mode,level,attacker,inventory,start,budget){
 const intervals=[],frames=[];let last=start,decisionReady=false;
 const log=ptr(level).add(0x40).readPointer();
 while(last<start+budget&&intervals.length<32&&!log.add(0x1ba).readU8()){
  const controls=rpc.exports.policyControls(level,attacker);
  if(controls.abilities.some(a=>a.ready)||controls.reinforcement_ready){decisionReady=true;break;}
  const mayUnlock=controls.abilities.some(a=>a.may_become_ready)||controls.donation_stock>0;
  const count=Math.min(mayUnlock?8:240,start+budget-last),before=last;
  for(let i=0;i<count;i++){
   api.call(0x102eb00,[mode]);last++;
   if(log.add(0x1ba).readU8())break;
  }
  intervals.push({before,ticks:last-before,revealed:controls.revealed,commands:commandAPI.take()});
  frames.push(...packedSnapshot(level,mode,attacker,inventory,last));
 }
 const text=JSON.stringify({intervals,decision_ready:decisionReady,batch_limit_reached:intervals.length===32&&last<start+budget&&!log.add(0x1ba).readU8()});
 // Metadata contains only ASCII property names, native numeric IDs and kinds.
 const prefix=new Uint8Array(4+text.length);new DataView(prefix.buffer).setUint32(0,text.length,true);
 for(let i=0;i<text.length;i++){const c=text.charCodeAt(i);if(c>127)throw Error('Non-ASCII idle metadata');prefix[4+i]=c;}
 return join([prefix.buffer,...frames]);
},
flushCommands(mode,level,attacker,inventory,step,actions){
 for(const a of actions)rpc.exports.queue(mode,level,a,Math.round((a.x||0)*512),Math.round((a.y||0)*512));
 // Full original manager dispatcher; no unit/timer/RNG update is inserted.
 api.call(0xe066e0,[ptr(mode).add(24).readPointer().toString()]);
 return join(packedSnapshot(level,mode,attacker,inventory,step));
},
commands(){return commandAPI.take();},
resetContext(level){commandAPI.resetCommands(level);packedInventoryKey=null;return true;},
verify(level,mode,attacker,inventory,step){
 const a=api.slowObserve(level,mode,attacker,inventory,step),b=api.observe(level,mode,attacker,inventory,step);
 if(JSON.stringify(a)!==JSON.stringify(b))throw Error('Headless native observer mismatch');return true;
}};
function join(parts){let n=parts.reduce((s,p)=>s+p.byteLength,0),out=new Uint8Array(n),i=0;for(const p of parts){out.set(new Uint8Array(p),i);i+=p.byteLength;}return out.buffer;}
'''

from .native_policy_observer import SOURCE as POLICY_OBSERVER


class HeadlessBattle:
    """One process per environment; reset currently cold-starts an owned process.

    Use one instance in one worker process. Decisions are step-driven, with no
    wall-clock sleeps between battle ticks. The initializer still waits for the
    original RNG startup condition. See docs/ENGINE_API.md for current limits.
    """
    def __init__(self, serial='emulator-5580', *, reuse_runtime=False, max_resident_episodes=32, policy_observer=False, frida_address=None, backend='auto', host_service=None, device='auto'):
        from .compute import select_battle_backend
        self.compute_policy=select_battle_backend(backend,has_host_service=host_service is not None)
        backend=self.compute_policy['actual']
        self.backend=backend;self.host_service=host_service
        if backend=='host-bionic' and host_service is None:raise ValueError('Provide an owned host Bionic service')
        if not serial.startswith('emulator-') or not serial[9:].isdigit():
            raise ValueError('Expected a local Android emulator serial')
        self.serial=serial
        self.frida_address=(host_service.address if backend=='host-bionic' else frida_address) or ('127.0.0.1:27043' if serial=='emulator-5580' else None)
        if self.frida_address is None:raise ValueError('An explicit Frida endpoint is required for a training guest')
        self.adb = [str(ROOT/'android-runtime/sdk/platform-tools/adb'), '-s', serial]
        self.pid = self.runtime = self.env = self.stepper = self.frame = None
        self.episode_id = None
        self.command_log = []
        self.attack_options = self.army_plan = None
        self.reuse_runtime = bool(reuse_runtime)
        self.max_resident_episodes = integer(max_resident_episodes, 1, 1000)
        self.resident_episodes = 0
        self.reset_info = None
        self.policy_observer = bool(policy_observer)
        self.actor_observer = None
        self.actor_previous_ticks = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        # Terminate owned native work before detaching Frida hooks. Detaching
        # first can wait indefinitely on a native interceptor's active callback.
        if self.pid:
            if self.backend=='host-bionic':self.host_service.release_component(self.pid)
            else:subprocess.run(self.adb+['shell', 'kill', '-9', str(self.pid)], capture_output=True, timeout=5)
        if self.runtime:
            try:
                self.runtime.session.detach()
            except Exception:
                pass
        self.pid = self.runtime = self.env = self.stepper = None
        self.frame = self.episode_id = None
        self.attack_options = self.army_plan = None
        self.resident_episodes = 0

    def reset(self, scenario, *, attack_options=None, army_plan=None):
        if (attack_options is None) != (army_plan is None):
            raise ValueError('Provide both attack_options and army_plan to compile a selected army')
        if attack_options is not None:
            from .profiles import validate_attack_options
            from .army_plan import compile_army_plan, validate_army_plan
            attack_options = validate_attack_options(attack_options)
            army_plan = validate_army_plan(army_plan, attack_options)
            scenario = compile_army_plan(scenario, attack_options, army_plan)
        scenario = validate_scenario(scenario)
        started = time.monotonic()
        resident = (self.reuse_runtime and self.env is not None and
                    self.resident_episodes < self.max_resident_episodes)
        old_mode = self.env.mode if resident else None
        if not resident:
            self.close()
        self.episode_id = uuid.uuid4().hex
        artifact = ROOT/'android-runtime/headless'/self.episode_id
        artifact.mkdir(parents=True)
        remote_log = '/data/local/tmp/coc-native/headless-'+self.episode_id+'.log'
        command = ('env LD_LIBRARY_PATH=/data/local/tmp/coc-native/lib '
                   '/data/local/tmp/coc-native/android_native_host '
                   '/data/local/tmp/coc-native/lib/libg.so > '+remote_log+' 2>&1 </dev/null &')
        try:
            if resident:
                # Complete original LogicGameMode destructor, followed below
                # by its complete constructor. No snapshots, RNG patches or
                # edits to combat state; all previous level/command cleanup
                # belongs to the original destructor.
                self.runtime.call(0x102db60, old_mode)
            else:
                if self.backend=='host-bionic':self.pid=self.host_service.component()
                else:
                    subprocess.run(self.adb+['shell', command], check=True, capture_output=True)
                    deadline = time.monotonic()+15
                    while time.monotonic() < deadline:
                        log = subprocess.check_output(self.adb+['shell', 'cat', remote_log], text=True)
                        # Capture the owned PID even if dlopen subsequently fails.
                        if 'HOST_PID=' in log:
                            self.pid = int(log.split('HOST_PID=')[1].splitlines()[0])
                        if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in log:
                            break
                        time.sleep(.1)
                    else:
                        raise RuntimeError('Headless native host failed to initialize: '+log[-1000:])
                init = artifact/'initialization.json'
                with (artifact/'initialization.log').open('w') as stream:
                    subprocess.run([sys.executable, str(NATIVE/'initialize_android_engine.py'), str(self.pid),
                                    '--output', str(init),'--frida-address',self.frida_address], stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=120)
                status = json.loads(init.read_text())
                if status['stage'] != 'ready':
                    raise RuntimeError(status.get('error', 'Native initialization incomplete'))
                self.runtime = AndroidNativeRuntime(self.pid,address=self.frida_address)
            r = self.runtime
            env = self.env = BattleEnvironment.__new__(BattleEnvironment)
            env.runtime, env.scenario = r, scenario
            env.home = make_home(r, scenario['layout'])
            env.attacker = make_avatar(r, scenario.get('attacker'))
            env.defender = make_avatar(r, scenario.get('defender'))
            env.inventory = fill_inventory(r, env.attacker, scenario['army']+scenario['spells']+scenario['heroes'])
            env.mode = old_mode if resident else r.alloc(0x98)
            r.call(0x102da60, env.mode)
            env.mode_info = load_original_attack(r, env.mode, env.home, env.defender, env.attacker, scenario)
            env.level = r.read64(env.mode+16)
            env.step_index = 0
            env.names, env.commands, env.queued = {}, [], []
            if resident:
                self.stepper.exports_sync.reset_context(hex(env.level))
            else:
                self.stepper = r.session.create_script((SOURCE + (POLICY_OBSERVER if self.policy_observer else '')).replace('__LEVEL__', hex(env.level)))
                self.stepper.load()
            if self.policy_observer:
                self.stepper.exports_sync.reset_policy()
            self.decoder = PackedObservations(self.stepper.exports_sync)
            self.command_log = []
            self.stepper.exports_sync.verify(*self._args(), 0)
            raw = self.stepper.exports_sync.snapshot(*self._args(), 0)
            self.frame = self.decoder.decode(raw, -1, 1)[0]
            self.initial_scenario = scenario
            self.attack_options, self.army_plan = attack_options, army_plan
            if self.policy_observer:
                from .spatial import SpatialObserver
                self.actor_observer = SpatialObserver(scenario, attack_options)
                self.actor_previous_ticks = 0
            self.resident_episodes += 1
            self.reset_info = {'backend':self.backend,'compute_policy':self.compute_policy,'mode': 'resident-logic' if resident else 'cold',
                               'seconds': time.monotonic()-started, 'pid': self.pid,
                               'resident_episode': self.resident_episodes}
            return self.observe()
        except BaseException:
            self.close()
            raise

    def _args(self):
        e = self.env
        return hex(e.level), hex(e.mode), hex(e.attacker), e.inventory

    def spatial_observe(self):
        if self.actor_observer is None or self.frame is None:
            raise RuntimeError('Use policy_observer=True and reset first')
        observation = self.actor_observer.build(self.frame, self.policy_state(),
                                                previous_ticks=self.actor_previous_ticks)
        observation['episode_id'] = self.episode_id
        observation['step'] = self.frame['step']
        return observation

    def spatial_advance(self, action, *, episode_id, expected_step, steps=8):
        if episode_id != self.episode_id or expected_step != self.frame['step']:
            raise ValueError('Stale spatial action')
        from .spatial import native_actions
        observation = self.spatial_observe()
        commands = native_actions(observation, action)
        kind = observation['resources'][action['resource']]['kind']
        batch = self.advance(steps, commands, episode_id=episode_id)
        self.actor_observer.record(batch['commands'], dict(kind=kind, **action))
        self.actor_previous_ticks = self.frame['step'] - expected_step
        return batch

    def policy_state(self):
        if not self.policy_observer or self.frame is None:
            raise RuntimeError('Use HeadlessBattle(policy_observer=True) and reset first')
        state = self.stepper.exports_sync.policy_state(hex(self.env.level), hex(self.env.attacker), self.initial_scenario.get("policy_position_subdivisions",1),hex(self.env.mode))
        state['hero_modes'] = self.stepper.exports_sync.hero_modes(hex(self.env.attacker), [h['data'] for h in self.initial_scenario.get('heroes', [])])
        state['observation_step'] = self.frame['step']
        return state

    def policy_controls(self):
        """Read only own ability/reinforcement availability, without map encoding."""
        if not self.policy_observer or self.frame is None:
            raise RuntimeError('Use policy_observer=True and reset first')
        return self.stepper.exports_sync.policy_controls(hex(self.env.level),hex(self.env.attacker))

    def battle_outcome(self):
        if self.frame is None:raise RuntimeError('Call reset before reading the outcome')
        if not self.policy_observer:
            # The compact policy RPC is optional; the public outcome getter
            # must also work for the default CPU/fallback environment.
            r=self.runtime;level=self.env.level
            log=r.read64(level+0x40);timer=r.read64(self.env.mode+0x48)
            remaining=r.call(0x105c410,timer,level+0x60)&0xffffffff if timer else None
            if remaining is not None and remaining&0x80000000:remaining-=1<<32
            return dict(stars=r.call(0xd87540,log)&0xffffffff,
                        destruction=int.from_bytes(r.mem_read(log+0x1d0,4),'little',signed=True),
                        ended=bool(r.mem_read(log+0x1ba,1)[0]),remaining_native=remaining,
                        source='native-stars-d87540-damage-1d0-timer-105c410')
        return self.stepper.exports_sync.battle_outcome(hex(self.env.level),hex(self.env.mode))

    def draft_context(self, attack_options=None, *, scouting=None):
        """Only public pre-battle input; observe() remains a debug envelope."""
        if not self.env:
            raise RuntimeError('Call reset before reading the current target')
        from .draft_context import build_draft_context
        return build_draft_context(self.initial_scenario,
                                   self.attack_options if attack_options is None else attack_options,
                                   scouting=scouting)

    def observe(self):
        if self.frame is None:
            raise RuntimeError('Call reset before observe')
        # Serialization gives callers independent records, not mutable engine state.
        from .structured_input import build_structured_input
        return json.loads(json.dumps({'schema_version':'coc-observation-v1', 'episode_id':self.episode_id,
                    'engine_version':'18.647.5', 'tick_ms':16, 'rendering':False,
                    'mode_info':self.env.mode_info,
                    'state':self.frame, 'action_candidates':self.action_candidates(),
                    'structured_input':build_structured_input(self.initial_scenario,self.frame,episode_id=self.episode_id),
                    'capabilities':{'exact_legal_action_mask':False,'hero_skill_readiness':False,
                        'native_team_field':False,'entity_level_field':False,'official_client_equivalence':False}}))

    def action_candidates(self):
        if self.frame is None:
            return []
        if self.frame['ended']:
            return []
        rows=[{'kind':'wait','minimum_ticks':1,'legality':'host_control'}]
        for item in self.frame['inventory']:
            data = item['data']
            if data//1000000 == 28:
                # Original inventory hero count is not deployment/skill readiness.
                rows.extend({'kind':kind,'data':data,'legality':'unknown_native_validation_required'} for kind in ('hero','ability'))
            elif item['count']>0:
                siege = data//1000000==4 and record('characters',data)['base'].get('ProductionBuilding')=='Siege Workshop'
                rows.append({'kind':'siege' if siege else 'spell' if data//1000000==26 else 'troop',
                             'data':data,'remaining':item['count'],'source':'army','legality':'unknown_native_validation_required'})
        donations=self.initial_scenario.get('attacker',{}).get('alliance_units',[])
        if any(x.get('cnt',0)>0 for x in donations):
            rows.append({'kind':'reinforcement','data':16000000,'legality':'unknown_native_validation_required'})
        siege_ids={x['data'] for x in self.initial_scenario['army'] if record('characters',x['data'])['base'].get('ProductionBuilding')=='Siege Workshop'}
        for item in donations:
            if item.get('cnt',0)>0 and item['id']//1000000==26:
                rows.append({'kind':'spell','data':item['id'],'source':'donated','level':item['lvl']+1,'legality':'unknown_native_validation_required'})
            if item.get('cnt',0)>0 and item['id']//1000000==4 and record('characters',item['id'])['base'].get('ProductionBuilding')=='Siege Workshop':
                siege_ids.add(item['id'])
                rows.append({'kind':'siege','data':item['id'],'source':'donated','slot':0,'slot_verified':False,'legality':'unknown_native_validation_required'})
        rows.extend({'kind':'unload','data':data,'legality':'unknown_native_validation_required'} for data in sorted(siege_ids))
        return rows

    def advance_idle(self,steps=240):
        """Batch only forced waits; check native readiness at every old boundary."""
        if not self.policy_observer or self.frame is None:raise RuntimeError('Policy observer is required')
        integer(steps,1,16000)
        if self.frame['ended']:raise ValueError('Battle ended; reset before advancing')
        e=self.env;start=e.step_index
        raw=self.stepper.exports_sync.advance_idle(hex(e.mode),hex(e.level),hex(e.attacker),e.inventory,start,steps)
        if len(raw)<4:raise RuntimeError('Truncated native idle response')
        length=struct.unpack_from('<I',raw,0)[0]
        if 4+length>len(raw):raise RuntimeError('Truncated native idle metadata')
        metadata=json.loads(raw[4:4+length]);offset=4+length;frames=[];commands=[];previous=self.frame
        for interval in metadata['intervals']:
            if interval['before']!=e.step_index or not 0<interval['ticks']<=start+steps-e.step_index:
                raise RuntimeError('Invalid native idle interval')
            if len(raw)-offset<32:raise RuntimeError('Truncated native idle frame')
            header=struct.unpack_from('<8I',raw,offset)
            size=32+header[6]*48+header[7]*12;last=e.step_index+interval['ticks']
            if offset+size>len(raw) or header[1]!=last:raise RuntimeError('Invalid native idle frame size/step')
            frame=self.decoder.decode(raw[offset:offset+size],last-1,1)[0];offset+=size
            interval['before_frame']=previous;interval['frame']=frame
            frames.append(frame);commands.extend(interval['commands']);previous=frame;e.step_index=last
            if frame['ended'] and interval is not metadata['intervals'][-1]:raise RuntimeError('Native idle frames after termination')
        if offset!=len(raw):raise RuntimeError('Unexpected trailing native idle data')
        if frames:self.frame=frames[-1]
        transport_limit=metadata.get('batch_limit_reached',False)
        if transport_limit and len(metadata['intervals'])!=32:raise RuntimeError('Invalid native idle transport limit')
        if not metadata['decision_ready'] and not self.frame['ended'] and e.step_index!=start+steps and not transport_limit:
            raise RuntimeError('Native idle batch stopped without readiness or termination')
        self.command_log.extend(commands)
        return dict(intervals=metadata['intervals'],decision_ready=metadata['decision_ready'],commands=commands)

    def execute_commands(self, actions, *, episode_id=None):
        """Original sequential commands at the current tick, with actual feedback.

        The original mode tick will subsequently find an empty command queue.
        Combat/timer progression remains exclusively in advance().
        """
        if not self.env or self.frame['ended']:raise ValueError('No active battle')
        if episode_id is not None and episode_id!=self.episode_id:raise ValueError('Stale episode')
        actions=[dict(a) for a in actions]
        if not 1<=len(actions)<=100:raise ValueError('Expected 1..100 commands')
        for a in actions:
            if a.get('offset',0)!=0:raise ValueError('Immediate commands cannot have tick offsets')
            validate_kind(a,self.initial_scenario)
            if a['kind']=='spell' and a.get('source')=='donated':
                a['donated_level']=next(o['lvl'] for o in self.initial_scenario['attacker']['alliance_units'] if o['id']==a['data'])
            if a['kind'] not in ('ability','unload','hero_mode'):
                for axis in ('x','y'):
                    v=a.get(axis)
                    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -64<=v<=128:raise ValueError('Invalid native coordinate')
        validate_sequence(actions,self.initial_scenario,self.command_log)
        e=self.env;clock=e.integer(e.level+0x60)
        raw=self.stepper.exports_sync.flush_commands(hex(e.mode),hex(e.level),hex(e.attacker),e.inventory,e.step_index,actions)
        if e.integer(e.level+0x60)!=clock:raise RuntimeError('Command dispatch advanced native time')
        self.frame=self.decoder.decode(raw,e.step_index-1,1)[0]
        results=self.stepper.exports_sync.commands();self.command_log.extend(results)
        return dict(ticks=0,commands=results,submitted=len(actions),terminated=self.frame['ended'])

    def advance(self, steps=1, actions=(), *, episode_id=None, endpoint_only=False):
        if not self.env:
            raise RuntimeError('Call reset before advance')
        if episode_id is not None and episode_id != self.episode_id:
            raise ValueError('Stale episode_id')
        integer(steps,1,240)
        if self.frame['ended']:
            raise ValueError('Battle ended; reset before advance')
        actions=list(actions)
        if len(actions)>100:
            raise ValueError('At most 100 actions per call')
        checked=[]
        for action in actions:
            a=dict(action)
            integer(a.setdefault('offset',0),0,steps-1)
            validate_kind(a,self.initial_scenario)
            if a['kind']=='spell' and a.get('source')=='donated':
                a['donated_level']=next(o['lvl'] for o in self.initial_scenario['attacker']['alliance_units'] if o['id']==a['data'])
            if a['kind'] not in ('ability','unload','hero_mode'):
                for key in ('x','y'):
                    value=a.get(key)
                    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not -64<=value<=128:
                        raise ValueError('Expected finite bounded world coordinates; native commands determine legality')
            checked.append(a)
        validate_sequence(checked,self.initial_scenario,self.command_log)
        e=self.env
        if endpoint_only:
            raw=self.stepper.exports_sync.advance_endpoint(hex(e.mode),hex(e.level),hex(e.attacker),e.inventory,e.step_index,steps,checked)
            last=struct.unpack_from('<I',raw,4)[0]
            if not e.step_index<last<=e.step_index+steps:raise RuntimeError('Invalid native endpoint step')
            frames=self.decoder.decode(raw,last-1,1)
            if last<e.step_index+steps and not frames[-1]['ended']:raise RuntimeError('Early nonterminal native endpoint')
        else:
            raw=self.stepper.exports_sync.advance(hex(e.mode),hex(e.level),hex(e.attacker),e.inventory,e.step_index,steps,checked)
            frames=self.decoder.decode(raw,e.step_index,steps)
        e.step_index=frames[-1]['step']
        self.frame=frames[-1]
        commands=self.stepper.exports_sync.commands()
        self.command_log.extend(commands)
        return {'episode_id':self.episode_id,'frames':frames,'packed_frames':self.decoder.last_packets.copy(),
                'commands':commands,'terminated':self.frame['ended'],'truncated':False}
