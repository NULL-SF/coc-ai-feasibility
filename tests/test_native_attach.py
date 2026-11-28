"""Only observed initializer-detachment races get bounded attach retries."""
import unittest
from unittest.mock import Mock,patch
from coc_battle._legacy import NATIVE
import android_native_bridge as bridge

class NativeAttachTests(unittest.TestCase):
    def test_unloading_agent_is_retried_without_replaying_game_calls(self):
        device=Mock();session=object();device.attach.side_effect=[bridge.frida.ProtocolError('agent is unloading'),session]
        with patch.object(bridge.time,'sleep') as sleep:
            self.assertIs(bridge.attach_when_ready(device,51),session)
            self.assertEqual(device.attach.call_count,2);sleep.assert_called_once_with(.05)
    def test_closed_connection_retry_is_bounded(self):
        device=Mock();device.attach.side_effect=bridge.frida.ProtocolError('the connection is closed')
        with patch.object(bridge.time,'sleep') as sleep:
            with self.assertRaises(bridge.frida.ProtocolError):bridge.attach_when_ready(device,51)
            self.assertEqual(device.attach.call_count,6);self.assertEqual(sleep.call_count,5)
    def test_other_protocol_errors_propagate_immediately(self):
        device=Mock();device.attach.side_effect=bridge.frida.ProtocolError('unexpected native state')
        with patch.object(bridge.time,'sleep') as sleep:
            with self.assertRaises(bridge.frida.ProtocolError):bridge.attach_when_ready(device,51)
            self.assertEqual(device.attach.call_count,1);sleep.assert_not_called()
