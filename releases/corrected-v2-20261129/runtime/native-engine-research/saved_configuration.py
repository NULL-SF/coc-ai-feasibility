"""Durable user configuration, independent of a running battle episode."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import threading
import time


class SavedConfiguration:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()

    def read(self, fallback=None):
        with self.lock:
            if not self.path.exists():
                return {'scenario':deepcopy(fallback), 'revision':0, 'saved_at':None}
            return json.loads(self.path.read_text())

    def check_revision(self, expected):
        revision = self.read()['revision']
        if type(expected) is not int or expected != revision:
            raise ValueError('配置已在其他页面保存，请重新读取后再修改。')

    def save(self, scenario, expected):
        from extended_scenario import validate_scenario
        from defense_configuration import inspect
        scenario = validate_scenario(scenario)
        issues = inspect(scenario)['issues']
        if issues:
            raise ValueError('; '.join(i['message'] for i in issues))
        with self.lock:
            self.check_revision(expected)
            previous = self.read()
            if previous['scenario'] == scenario:
                return previous
            value = {'scenario':scenario, 'revision':expected+1, 'saved_at':time.time()}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', dir=self.path.parent, delete=False) as output:
                    temporary = output.name
                    json.dump(value, output, ensure_ascii=False)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, self.path)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
            return deepcopy(value)
