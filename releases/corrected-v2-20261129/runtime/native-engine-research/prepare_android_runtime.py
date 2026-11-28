"""Fetch exact Google emulator/system image archives with repository checksums."""
import concurrent.futures
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
RUNTIME=ROOT/'android-runtime'
DOWNLOADS=RUNTIME/'downloads'
SDK=RUNTIME/'sdk'


def package(xml, path, base, destination):
    matches=[]
    for node in ET.parse(xml).getroot():
        if not node.tag.endswith('remotePackage') or node.attrib.get('path')!=path:continue
        channel=node.find('channelRef')
        if channel is not None and channel.attrib.get('ref')!='channel-0':continue
        for archive in node.findall('./archives/archive'):
            if archive.findtext('host-os') not in (None,'linux'):continue
            if archive.findtext('host-arch') not in (None,'x64'):continue
            complete=archive.find('complete')
            matches.append({'package':path,'url':base+complete.findtext('url'),'sha1':complete.findtext('checksum'),
                            'bytes':int(complete.findtext('size')),'destination':str(destination)})
    if len(matches)!=1:raise ValueError((path,matches))
    return matches[0]


def install(item):
    archive=DOWNLOADS/item['url'].rsplit('/',1)[1]
    if not archive.exists() or archive.stat().st_size!=item['bytes']:
        print('Downloading',item['package'],item['bytes'],flush=True)
        subprocess.run(['curl','--fail','--location','--retry','3','--continue-at','-',
                        '--proxy','http://127.0.0.1:10808',item['url'],'-o',str(archive)],check=True)
    sha1=hashlib.sha1();sha256=hashlib.sha256()
    with archive.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):sha1.update(chunk);sha256.update(chunk)
    if archive.stat().st_size!=item['bytes'] or sha1.hexdigest()!=item['sha1']:
        raise ValueError(('Archive integrity mismatch',item['package']))
    destination=Path(item['destination']);destination.mkdir(parents=True,exist_ok=True)
    subprocess.run(['unzip','-q','-o',str(archive),'-d',str(destination)],check=True)
    print('Verified and extracted',item['package'],flush=True)
    return dict(item,sha256=sha256.hexdigest(),checksum_verified=True)


def main():
    DOWNLOADS.mkdir(parents=True,exist_ok=True)
    packages=[package(ROOT/'native-engine-research/android-repository.xml','emulator','https://dl.google.com/android/repository/',SDK),
              package(ROOT/'native-engine-research/android-repository.xml','platform-tools','https://dl.google.com/android/repository/',SDK),
              package(DOWNLOADS/'system-images.xml','system-images;android-30;default;x86_64','https://dl.google.com/android/repository/sys-img/android/',SDK/'system-images/android-30/default')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(install,packages))
    (RUNTIME/'packages.json').write_text(json.dumps({'packages':records,'source':'Google official SDK repository XML, archive size and SHA1 verified; SHA256 recorded'},indent=2))

if __name__=='__main__':main()
