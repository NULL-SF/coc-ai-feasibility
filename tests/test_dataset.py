import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from coc_battle.dataset import EpisodeWriter

class DatasetTests(unittest.TestCase):
    def env(self):
        return SimpleNamespace(episode_id='test-episode',initial_scenario={'army':[]},frame={'step':0,'ended':False},
            decoder=SimpleNamespace(last_packets=[b'initial'],names={42:'Barbarian'}))
    def test_all_chunks_and_names_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            env=self.env();writer=EpisodeWriter(directory,env)
            env.frame={'step':2,'ended':True};env.decoder.names[43]='Archer'
            batch={'episode_id':env.episode_id,'frames':[{'step':1},{'step':2}],
                'packed_frames':[b'one',b'two'],'commands':[{'result':0,'pointer':'native-private'}]}
            writer.append(batch,decisions=[{'kind':'wait','ticks':2}]);writer.finish(terminated=True)
            manifest=json.loads((writer.path/'manifest.json').read_text())
            self.assertTrue(manifest['complete']);self.assertEqual(manifest['data_names']['43'],'Archer')
            raw=gzip.decompress((writer.path/manifest['chunks'][1]['file']).read_bytes())
            self.assertEqual(raw,b'onetwo');self.assertEqual(manifest['chunks'][1]['raw_sha256'],hashlib.sha256(raw).hexdigest())
            self.assertNotIn('pointer',(writer.path/'000001.actions.json').read_text())
    def test_rejects_episode_gaps_and_false_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            env=self.env();writer=EpisodeWriter(directory,env)
            for episode,step in [('other',1),(env.episode_id,2),(env.episode_id,0)]:
                with self.assertRaises(ValueError):writer.append({'episode_id':episode,'frames':[{'step':step}],
                    'packed_frames':[b'x'],'commands':[]},decisions=[])
            with self.assertRaises(ValueError):writer.finish(terminated=True)
            with self.assertRaises(ValueError):writer.finish(terminated=False)
            env.frame={'step':1,'ended':False}
            with self.assertRaises(ValueError):writer.finish(terminated=False,truncated=True)
            self.assertFalse(json.loads((writer.path/'manifest.json').read_text())['complete'])

if __name__=='__main__':unittest.main()
