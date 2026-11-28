import unittest

from tools.native_control_flow import recover


class NativeControlFlowTests(unittest.TestCase):
    def test_conditional_path_after_early_return_is_retained(self):
        # test edi,edi; je second; mov eax,1; ret; second: xor eax,eax; ret
        code = bytes.fromhex('85ff7406b801000000c331c0c3')
        report = recover(code, 0x1000, 0x1000+len(code))
        self.assertEqual([e['address'] for e in report['exits'] if e['kind'] == 'return'], ['0x1009', '0x100c'])
        self.assertIn('0x100a', [i['address'] for i in report['instructions']])

    def test_tail_calls_and_unreachable_padding_are_explicit(self):
        report = recover(bytes.fromhex('ffe0cc'), 0x1000, 0x1003)
        self.assertEqual(len(report['instructions']), 1)
        self.assertEqual(report['exits'][0]['kind'], 'unresolved_indirect_branch')
        report = recover(bytes.fromhex('eb7fcc'), 0x1000, 0x1003)
        self.assertEqual(report['exits'][0]['kind'], 'outgoing_branch')

    def test_explicit_indirect_targets_recover_all_cases(self):
        code=bytes.fromhex('ffe0c331c0c3')
        report=recover(code,0x1000,0x1006,indirect_targets={0x1000:[0x1002,0x1003]})
        self.assertEqual(len(report['instructions']),4)
        self.assertEqual(report['instructions'][0]['resolved_branch_targets'],['0x1002','0x1003'])
        self.assertFalse(any(e['kind']=='unresolved_indirect_branch' for e in report['exits']))
        with self.assertRaises(ValueError):recover(code,0x1000,0x1006,indirect_targets={0x1000:[0x1006]})
        with self.assertRaises(ValueError):recover(code,0x1000,0x1006,indirect_targets={0x1002:[0x1003]})
