"""Original isolated village-editor component lifecycle (fixed-version research).

Account/SDK windows are outside this component. Native gameplay permissions,
editor handler, world views and serializers remain whole original functions.
"""
from original_data_catalog import catalog, level_value
from original_scene_resources import preload_swf,preload_resource


def prepare_editor_home_inputs(r, avatar):
    for path in ('sc/content.sc','sc/chr_goblin_builder.sc','sc/shop.sc'):
        preload_swf(r,path)
    # Original range mesh constructor d1bbb0 selects these images before
    # d1c570 reads the image dimensions. Cache-only lookup cannot load them.
    for path in ('image/range.png','image/rangeSolid.png','image/flare.png'):
        preload_resource(r,path)
    # Original account owner constructor. No SDK login, JNI backend or account
    # state is invented; the component supplies only an offline village avatar.
    if not r.read64(r.base+0x194b4e8):
        owner=r.alloc(0x2f8)
        r.call(0xc5a6f0,owner)
    completed=[]
    for meta in catalog('missions').values():
        if level_value(meta,0,'MissionCategory')=='START':
            data=r.call(0xe875b0,meta['id'],20,20)
            r.call(0xd56c20,avatar,data,1)
            completed.append(meta['id'])
    return {'completed_start_missions':completed,'account_sdk_initialized':False}


def enter_original_edit_view(r, game, level):
    """Scene wiring copied from bf3270; excludes account/tutorial window loop.

    Camera factory/assignment: bf32c5..bf331c, native viewport setup bf3326,
    world attachment bf3665, HUD handler selection bf36bd. The two camera
    constants are read from the original data addresses used by that factory.
    """
    script=r.session.create_script(r'''
    const b=Process.getModuleByName('libg.so').base;
    const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
    const alloc=new NativeFunction(b.add(0x17ce6f0),'pointer',['size_t']);
    const cameraCtor=new NativeFunction(b.add(0x8f04e0),'void',['pointer','float','float']);
    rpc.exports={enter(address,level){
      attach();const game=ptr(address),stage=b.add(0x195c078).readPointer();
      if(!game.add(0x1a8).readPointer().isNull())throw Error('Editor camera already exists');
      const camera=alloc(0x230),half=b.add(0x2a4194).readFloat();
      cameraCtor(camera,b.add(0x2a46b8).readFloat()-stage.add(0x2bc).readS32()*half,
                        b.add(0x2a4488).readFloat()-stage.add(0x2c0).readS32()*half);
      game.add(0x1a8).writePointer(camera);
      new NativeFunction(b.add(0xbf1b60),'void',['pointer'])(game);
      new NativeFunction(b.add(0xbf1760),'void',['pointer','int'])(game,0);
      const image=Memory.alloc(16);image.writeByteArray(new Uint8Array(16));
      new NativeFunction(b.add(0x10a1560),'void',['pointer','pointer','int'])(image,Memory.allocUtf8String('image/flare.png'),0);
      if(image.readPointer().isNull())throw Error('Original flare image missing');
      new NativeFunction(b.add(0x8f3060),'void',['pointer','pointer','pointer'])(game.add(0x20),ptr(level),image);
      const owner=image.add(8).readPointer();
      if(!owner.isNull())new NativeFunction(Process.getModuleByName('libc++_shared.so').getExportByName('_ZNSt6__ndk119__shared_weak_count16__release_sharedEv'),'void',['pointer'])(owner);
      new NativeFunction(b.add(0x8937f0),'void',['pointer'])(b.add(0x194b618).readPointer());
      return camera.toString();
    }};
    ''')
    script.load()
    result=script.exports_sync.enter(hex(game),hex(level))
    script.unload()
    return result


def _serialize_original(r, entry, owner):
    import json
    value=r.parse_json({})
    builder=r.alloc(16)
    r.call(0x12ca1d0,builder)
    try:
        r.call(entry,owner,value)
        r.call(0x1138f00,value,builder)
        size=int.from_bytes(r.mem_read(builder,4),'little')-1
        if not 0<=size<=16*1024*1024:
            raise RuntimeError('Invalid original JSON size')
        return json.loads(bytes(r.mem_read(r.read64(builder+8),size)))
    finally:
        r.call(0x12ca240,builder)
        # JSONObject deleting destructor (virtual +8 for this pinned class).
        r.call(0x11398d0,value)


def serialize_original_level(r, level):
    """Full original village serializer, retaining migration and draft fields."""
    return _serialize_original(r,0xfa7590,level)


def serialize_original_avatar(r, avatar):
    """Original client-avatar serializer, including native hero modes/states."""
    return _serialize_original(r,0xd6a730,avatar)


def battle_layout_from_native(village):
    """Project original committed village fields into a battle-only snapshot.

    Account events, production queues and layout-management slots are not an
    attack's army. The caller retains the full native village separately.
    """
    from copy import deepcopy
    if village.get('exp_ver')!=2:
        raise ValueError('Original serializer expansion version not reviewed')
    from original_data_catalog import record,level_value
    guardian={}
    if any(level_value(record('buildings',b['data']),b.get('lvl',0),'HousesGuardians','FALSE')=='TRUE' for b in village.get('buildings',[])):
        guardian={'guardian_manager':deepcopy(village['guardian_manager'])}
    return {'exp_ver':2,**guardian,**{key:deepcopy(village.get(key,[]))
            for key in ('buildings','traps','heroFlags','obstacles','decos')},
            'units':[]}
