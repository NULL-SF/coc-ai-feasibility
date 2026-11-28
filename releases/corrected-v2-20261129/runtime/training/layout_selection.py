"""Source-purpose filtering; raw layouts and their levels remain untouched."""
import re

POLICY='ordinary-home-layouts-v1'
ORDINARY=re.compile(r'(?:townhall\d+(?:v\d+)?|TH\d+_\d+(?:_[BLH])?|TH\d+_WCQ_\d+|TH\d+_iTzu_\d+|TH_\d+_\d+|highlevel\d+)\.json',re.I)

def exclusion_reason(entry):
 name=entry['filename'].lower()
 if entry['kind']=='npc' or name.startswith(('npc','tutorial','goblin')):
  return 'npc/tutorial/goblin campaign'
 if entry['kind']=='challenge' or name.startswith(('challenge','anniversary')):
  return 'scripted challenge/event'
 if 'hero' in name or name.startswith('direct'):
  return 'hero/control development test'
 if ORDINARY.fullmatch(entry['filename']):return None
 return 'special-purpose or unclassified source; excluded pending review'
