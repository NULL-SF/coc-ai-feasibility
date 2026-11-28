"""Read-only native execution evidence for the comprehensive battle.

The observer never replaces calls, results, instructions, or game object fields.
Castle birth provenance is the original insert caller at f43093; hero ability
success comes from e2b410's actual return, not just the queued command.
"""
SOURCE = r'''
const base=Process.getModuleByName('libg.so').base;let events=[];
function item(obj){let data=obj.add(0x18).readPointer(),str=data.add(8),n=str.add(4).readS32();return {data:data.add(0x18).readS32(),name:(n<8?str.add(8):str.add(8).readPointer()).readUtf8String(n),clock:obj.add(8).readPointer().add(0x60).readS32()};}
Interceptor.attach(base.add(0xf75af0),{onEnter(a){this.component=a[0];this.was=!!a[0].add(0x28).readU8();},onLeave(){if(this.was||!this.component.add(0x28).readU8())return;let obj=this.component.add(8).readPointer(),info=item(obj);if(info.data>=12000000&&info.data<13000000)events.push({...info,event:'trap_triggered',id:obj.add(0x30).readS32(),entry:'0xf75af0'});}});
for(const off of [0xf3c0d0,0xf3c580,0xf3be10])Interceptor.attach(base.add(off),{onEnter(a){if(events.length<10000)events.push({...item(a[0]),event:'trap_native_path',entry:'0x'+off.toString(16)});}});
Interceptor.attach(base.add(0xe2b410),{onEnter(a){this.obj=a[0];},onLeave(v){events.push({...item(this.obj),event:'hero_ability',succeeded:!!v.toInt32(),entry:'0xe2b410'});}});
Interceptor.attach(base.add(0xf13220),{onEnter(a){this.obj=a[1];this.caller=this.returnAddress.sub(base).toString();},onLeave(v){if(events.length>=10000)return;let info=item(this.obj);if(info.data>=4000000&&info.data<5000000||info.data>=28000000&&info.data<29000000)events.push({...info,event:'character_inserted',id:this.obj.add(0x30).readS32(),caller:this.caller,castle_birth:this.caller==='0xf43098'});}});
let defenses=new Set();
Interceptor.attach(base.add(0xf4cbb0),{onEnter(a){this.component=a[0];this.obj=a[0].add(8).readPointer();this.before=a[0].add(0x94).readS32();},onLeave(v){let info=item(this.obj);if(info.data<1000000||info.data>=2000000)return;let id=this.obj.add(0x30).readS32(),consumed=this.component.add(0x94).readS32()<this.before,key=id+':'+consumed;if(defenses.has(key))return;defenses.add(key);events.push({...info,event:'defense_attack_path',id,entry:'0xf4cbb0',ammo_before:this.before,ammo_after:this.component.add(0x94).readS32(),ammo_consumed:consumed});}});
rpc.exports={events(){return events;},inputs(level){
 let manager=ptr(level).add(0x68).readPointer(),result=[];
 for(const kind of [0,1,4,10]){let array=manager.add(kind*8).readPointer(),count=array.add(12).readS32();if(count<0||count>2000)throw Error('Invalid input object count');let objects=array.readPointer();
 for(let i=0;i<count;i++){let obj=objects.add(i*8).readPointer(),info={...item(obj),id:obj.add(0x30).readS32(),kind,x_raw:obj.add(0x20).readS32(),y_raw:obj.add(0x24).readS32()};
 if(kind===0){info.level0=obj.add(0x150).readS32();let attack=obj.add(0x40).readPointer();if(!attack.isNull())info.ammo=attack.add(0x94).readS32();let store=obj.add(0x70).readPointer();if(!store.isNull()&&store.readPointer().equals(base.add(0x1862838)))info.castle_mode=store.add(0x3c).readS32();}
 if(kind===1||kind===4)info.level0=obj.add(0x138).readS32();
 if(kind===1){info.native_flag_17f=!!obj.add(0x17f).readU8();let hp=obj.add(0x48).readPointer();if(!hp.isNull()&&hp.readPointer().equals(base.add(0x1862e50)))info.native_hp_team=hp.add(0x14).readS32();}
 result.push(info);}}
 return result;
}};
'''


def attach(runtime):
    script = runtime.session.create_script(SOURCE)
    script.load()
    return script
