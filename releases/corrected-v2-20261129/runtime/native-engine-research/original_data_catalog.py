"""Input metadata from the pinned APK CSVs; never replacement combat rules."""
import csv
import json
from functools import lru_cache
from engine_runtime import OUT


@lru_cache(None)
def catalog(table):
    records = {}
    current = None
    order = json.loads((OUT / 'resource-table-order.json').read_text())
    type_id = next(x['type_id'] for x in order if x['path'] == f'logic/{table}.csv')
    with (OUT / 'decoded-assets/logic' / (table + '.csv')).open() as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if index == 0:  # CSV column type declarations
                continue
            if row['Name']:
                ident = int(row.get('GlobalID') or (type_id + 1) * 1000000 + len(records))
                current = {'id': ident, 'name': row['Name'], 'rows': [], 'base': dict(row)}
                records[ident] = current
            if current is not None:
                current['rows'].append(dict(row))
    return records


def record(table, ident):
    try:
        return catalog(table)[ident]
    except KeyError:
        raise ValueError(f'Unknown pinned {table} data ID {ident}') from None


def level_value(item, level, key, default=''):
    """Read last explicitly supplied metadata up to this CSV level."""
    value = default
    for row in item['rows'][:level + 1]:
        if row.get(key, '') != '':
            value = row[key]
    return value
