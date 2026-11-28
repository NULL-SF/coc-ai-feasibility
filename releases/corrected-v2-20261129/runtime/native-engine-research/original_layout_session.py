"""Independent editor process and transport; never changes the active battle."""
import atexit
from copy import deepcopy
import math
import threading
import time
import uuid
from battle_environment import BattleEnvironment
from extended_battle_inputs import make_home,make_avatar
from extended_scenario import validate_scenario
from defense_configuration import inspect
from original_layout_scene import (prepare_editor_home_inputs,enter_original_edit_view,
                                   serialize_original_level,serialize_original_avatar,battle_layout_from_native)
from original_layout_hud import SOURCE,WINDOW_SOURCE
from original_combat_input import attach


def make_editor_scene():
    # Delayed import avoids a cycle with the battle server's lazy editor routes.
    import sys
    server=sys.modules.get('serve_original_battle') or sys.modules.get('__main__')
    if not server or not hasattr(server,'Battle'):
        import serve_original_battle as server
    Battle=server.Battle
    class EditorScene(Battle):
        def wants_combat_controls(self):return False
        def load_scene(self,r,game,s):
            e=BattleEnvironment.__new__(BattleEnvironment)
            e.runtime,e.scenario=r,s
            e.home=make_home(r,s['layout'])
            e.defender=make_avatar(r,s.get('defender'))
            e.attacker=e.defender;e.inventory=[]
            e.mode=r.read64(game+0x160)
            fixture=prepare_editor_home_inputs(r,e.defender)
            r.call(0x1030230,e.mode,e.home,e.defender,0,0,0,0,0,r.alloc(16),0)
            e.level=r.read64(e.mode+16)
            if r.call(0x102b470,e.level+0x78)&255!=1:
                raise RuntimeError('Original mission gate still prevents layout editing')
            r.call(0xd3ec20,r.read64(r.base+0x194b648),0,0)
            e.step_index=0;e.commands=[];e.queued=[];e.names={}
            e.mode_info={'mode':'original_layout_editor','slot':0,'kind':0,**fixture,
                         'official_client_equivalence_verified':False}
            return e
        def enter_scene(self,r,game,level):enter_original_edit_view(r,game,level)
    return EditorScene()


class LayoutSession:
    def __init__(self):
        self.scene=make_editor_scene()
        self.lock=self.scene.lock
        self.input=self.hud=self.windows=None
        self.running=False;self.closed=False;self.error=None;self.ready=False
        self.native_state={'editing':False};self.last_delta=time.monotonic()
        self.input_token=None
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()

    def stop(self):
        self.closed=True;self.running=False
        self.scene.stop()

    def create(self,scenario,source_battle_id=None):
        scenario=validate_scenario(scenario)
        audit=inspect(scenario)
        if audit['issues']:raise ValueError('; '.join(i['message'] for i in audit['issues']))
        with self.lock:
            previous_error=self.error or self.scene.error
            self.running=False;self.ready=False;self.error=None
            self.input_token=None
            if self.input:
                if not previous_error:
                    try:self.input.exports_sync.release_input()
                    except Exception as error:self.scene.error=str(error)
                for script in (self.input,self.hud,self.windows):
                    try:script.unload()
                    except Exception:pass
                self.input=self.hud=self.windows=None
            self.scene.create(scenario)
            self.source_battle_id=source_battle_id
            # d3ec20 queues the native e0f650 layout initialization command
            # during load_scene, before the command observer is installed/reset.
            # Its observer count is therefore zero although the native queue is
            # not empty. Execute the first original home tick unconditionally;
            # otherwise draft slots stay null and native walls/scout filters
            # treat every object as unplaced. No combat is advanced here.
            self.scene.advance({'steps':1},render=False)
            r=self.scene.runtime
            self.avatar_baseline=serialize_original_avatar(r,self.scene.env.defender)
            self.input=attach(r);self.input.exports_sync.bind_input(hex(self.scene.game))
            self.hud=r.session.create_script(SOURCE);self.hud.load()
            self.windows=r.session.create_script(WINDOW_SOURCE);self.windows.load()
            # Native widget visibility and animations must update before the
            # first user input; this advances presentation, not combat ticks.
            for _ in range(20):self.tick(.016,render=False)
            self.scene.image(.016)
            self.sync_layout_baseline=battle_layout_from_native(serialize_original_level(r,self.scene.env.level))
            self.ready=True;self.running=True;self.last_delta=time.monotonic()
            return self.state()

    def tick(self,delta,render=True):
        b=self.scene
        self.input.exports_sync.pump_input()
        self.input.exports_sync.tick_world_input(delta)
        self.hud.exports_sync.update_placement(hex(b.game),delta)
        self.native_state=self.hud.exports_sync.update(hex(b.game),delta)
        self.windows.exports_sync.update_layout_windows(delta)
        if b.stepper.exports_sync.pending_command_count():
            b.advance({'steps':1},render=False)
        b.renderer.draw.exports_sync.update_views(delta,delta)
        if render:b.image(delta)

    def run(self):
        while not self.closed:
            started=time.monotonic()
            try:
                if self.running and self.ready:
                    with self.lock:
                        now=time.monotonic();delta=min(.1,max(.001,now-self.last_delta));self.last_delta=now
                        self.tick(delta)
            except Exception as error:
                self.error=self.scene.error=str(error);self.running=False;self.ready=False
            time.sleep(max(.001,1/30-(time.monotonic()-started)))

    def state(self):
        b=self.scene
        # The original X closes LayoutsWindow and returns to the full client's
        # home scene. This isolated editor has no home/account UI. Report the
        # completed native close so the browser can leave the editor route.
        # Do not infer closing from pixels, a browser coordinate, or Cancel.
        editor_closed=False
        if self.ready and not (self.error or b.error) and not self.native_state['editing'] and self.windows:
            with self.lock:
                windows=self.windows.exports_sync.inspect_battle_windows()
                editor_closed=not any(w['vtable']=='0x18493d0' for w in windows)
        return {'editor_closed':editor_closed,'ready':self.ready,'error':self.error or b.error,'loading':b.loading,
                'battle_id':b.battle_id,'camera_revision':b.camera_revision,
                'attacker_townhall':b.env.scenario.get('attacker',{}).get('town_hall_lvl',0)+1 if b.env else None,
                'townhall':next((o['lvl']+1 for o in b.env.scenario['layout']['buildings'] if o['data']==1000001),None) if b.env else None,
                'revision':b.revision,'editing':self.native_state['editing'],
                'hud_mode':self.native_state.get('hud_mode'),
                'commands_executed':len(b.commands),'width':1280,'height':720,
                'official_client_equivalence_verified':False}

    def _release_pointer(self):
        try:
            self.input.exports_sync.release_input()
            self.input.exports_sync.bind_input(hex(self.scene.game))
        except Exception as error:
            if 'access violation' in str(error) or 'script has been destroyed' in str(error):
                self.error=self.scene.error=str(error);self.running=False;self.ready=False
            raise

    def bind_pointer(self,value):
        with self.lock:
            if not self.ready or self.error:raise ValueError(self.error or 'Editor not ready')
            if value.get('battle_id')!=self.scene.battle_id:raise ValueError('Editor session changed')
            self._release_pointer()
            self.input_token=uuid.uuid4().hex
            return {'input_token':self.input_token,'battle_id':self.scene.battle_id}

    def reset_pointer(self,value):
        with self.lock:
            if not self.ready or self.error or self.scene.error:
                self.input_token=None
                return {'released':False}
            if value.get('battle_id')!=self.scene.battle_id or not self.input_token or value.get('input_token')!=self.input_token:
                return {'released':False}
            self._release_pointer()
            if value.get('revoke'):self.input_token=None
            return {'released':True}

    def touch(self,value):
        events=value.get('events',[value])
        if not isinstance(events,list) or not 1<=len(events)<=128:raise ValueError('Invalid event packet')
        with self.lock:
            if not self.ready or self.error:raise ValueError(self.error or 'Editor not ready')
            b=self.scene;result=[]
            if not self.input_token or value.get('input_token')!=self.input_token:
                raise ValueError('布阵输入已由其他页面接管；重新连接后请再操作')
            # Validate the whole packet before executing even its first down.
            # An invalid tail must not leave a native pointer held forever.
            active=set(self.input.exports_sync.active_pointer_ids())
            for event in events:
                if event.get('battle_id')!=b.battle_id or event.get('camera_revision')!=b.camera_revision:
                    raise ValueError('Wait for the current editor camera frame')
                x,y=event.get('x'),event.get('y')
                if any(type(v) not in (int,float) or not math.isfinite(v) for v in (x,y)) or not 0<=x<=1280 or not 0<=y<=720:
                    raise ValueError('Pointer outside native surface')
                if event.get('kind') not in ('down','move','up','cancel') or type(event.get('id',0)) is not int or not 0<=event.get('id',0)<=9:
                    raise ValueError('Invalid editor pointer event')
                ident=event.get('id',0)
                if event['kind']=='down':
                    unsupported=self.hud.exports_sync.offline_input_error(x,y)
                    if unsupported:raise ValueError(unsupported)
                    if ident in active:raise ValueError('Duplicate editor pointer down')
                    active.add(ident)
                else:
                    if ident not in active:raise ValueError('Editor pointer is not pressed')
                    if event['kind'] in ('up','cancel'):active.remove(ident)
            for event in events:
                x,y=event['x'],event['y']
                # Deliver native moves. Battle UI's browser-pan cancellation
                # policy must not cancel a native building drag here.
                try:
                    result.append(self.input.exports_sync.touch(hex(b.game),event['kind'],x,y,event.get('id',0)))
                except Exception as error:
                    if 'access violation' in str(error) or 'script has been destroyed' in str(error):
                        self.error=b.error=str(error);self.running=False;self.ready=False
                    raise
                if b.stepper.exports_sync.pending_command_count():b.advance({'steps':1},render=False)
            self.hud.exports_sync.update_placement(hex(b.game),.001)
            self.native_state=self.hud.exports_sync.update(hex(b.game),.001)
            return dict(self.state(),inputs=result)

    def export(self, expected_battle_id=None):
        with self.lock:
            b=self.scene
            if expected_battle_id is not None and expected_battle_id != b.battle_id:raise ValueError('Editor session changed; reload the intended layout')
            if not self.ready or self.error:raise ValueError(self.error or 'Editor not ready')
            if b.runtime.mem_read(b.game+0x1f3,1)[0]:raise ValueError('请先使用原版 Save/Cancel 并完成确认，再导出已提交阵型')
            native_flags=b.runtime.call(0xd3db70,b.runtime.read64(b.runtime.base+0x194b648),0,0)
            if native_flags:raise ValueError(f'Original layout checker rejected committed layout: {native_flags}')
            village=serialize_original_level(b.runtime,b.env.level)
            avatar=serialize_original_avatar(b.runtime,b.env.defender)
            scenario=deepcopy(b.env.scenario)
            changed=[]
            for key in ('hero_modes','hero_states','hero_health','hero_upgrade','home_village_hero_line_up',
                        'alliance_units','friendly_alliance_units','unit_upgrades','spell_upgrades',
                        'character_items_claimed','character_item_upgrades',
                        'character_item_equipped_characters','character_item_equipped_slots'):
                if avatar.get(key)!=self.avatar_baseline.get(key):
                    scenario.setdefault('defender',{})[key]=deepcopy(avatar[key]);changed.append(key)
            for key in ('current_skins','pets','pet_upgrades','sieges_upgrades'):
                if avatar.get(key)!=self.avatar_baseline.get(key):
                    raise ValueError('Native '+key+' changed; battle input schema is not yet reviewed')
            scenario['layout']=battle_layout_from_native(village);scenario['actions']=[]
            if scenario.get('configuration_policy') not in ('full-attack-defense-v1','input-levels-v1'):
                scenario['configuration_policy']='defense-bounds-v1'
            scenario=validate_scenario(scenario)
            return {'scenario':scenario,'native_village':village,'native_avatar':avatar,
                    'changed_defender_fields':changed,'constraints':inspect(scenario),
                    'native_layout_flags':native_flags,'commands':deepcopy(b.commands)}


_session=None
_creation_lock=threading.Lock()
def get_session():
    global _session
    with _creation_lock:
        if _session is None:
            _session=LayoutSession();atexit.register(_session.stop)
    return _session
