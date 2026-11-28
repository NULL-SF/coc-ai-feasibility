"""Original library calls from a real ART component, attaching the RPC thread."""
import frida
from android_native_bridge import AndroidNativeRuntime, SCRIPT


class ArtNativeRuntime(AndroidNativeRuntime):
    def __init__(self, pid):
        self.device = frida.get_device_manager().add_remote_device('127.0.0.1:27043')
        self.session = self.device.attach(pid)
        source = SCRIPT.replace(
            'const functions=new Map();',
            "const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);const functions=new Map();")
        source = source.replace('call(offset,args){',
                                "call(offset,args){if(attach()!==0)throw Error('ART thread attachment failed');")
        self.script = self.session.create_script(source)
        self.script.load()
        self.rpc = self.script.exports_sync
        self.info = self.rpc.info()
        self.base = int(self.info['base'], 16)
        self.uc = self
        self.events = []
