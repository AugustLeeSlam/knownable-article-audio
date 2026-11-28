"""Record only assigned articles, reusing the previously verified passages for each."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

repo = 'AugustLeeSlam/knownable-article-audio'
plan = json.loads(Path('retry-edition.json').read_text())
batch = plan['batches'][int(sys.argv[1])]
os.environ['EMIRATI_TAKE'] = ':'+plan.get('purpose','retry')+'-'+str(int(plan['attempt']))
review=Path(os.environ['RUNNER_TEMP'])/'numeric-evidence'
os.environ['EMIRATI_REVIEW_FIGURES']=str(review)
if plan.get('purpose')=='word-timing':os.environ['EMIRATI_STRICT_WORDS']='1'
manuscripts = json.loads(Path('manuscripts.json').read_text())
assigned = {slug: manuscripts[slug] for slug in batch}
assert assigned and len(assigned) == len(batch)
sources = {origin for origins in batch.values() for origin in origins}
restored = 0
for artifact in sorted(sources):
    assert isinstance(artifact, int) and artifact > 0
    archive = Path(os.environ['RUNNER_TEMP']) / f'retry-{artifact}.zip'
    with archive.open('wb') as file:
        status = subprocess.run(['gh','api',f'repos/{repo}/actions/artifacts/{artifact}/zip'], stdout=file)
    if status.returncode:
        print(f'Could not restore artifact {artifact}. Its passages will be recorded again.',flush=True)
        continue
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = item.filename.split('/')
            if len(parts)<3 or parts[-3]!='unfinished':continue
            slug, name = parts[-2:]
            if slug not in batch or artifact not in batch[slug] or not re.fullmatch(r'[a-f0-9]{64}\.npz',name):continue
            path=Path('recordings/unfinished') / slug / name
            if path.exists():continue
            path.parent.mkdir(exist_ok=True,parents=True)
            with z.open(item) as r,path.open('wb') as w:shutil.copyfileobj(r,w)
            restored+=1
    archive.unlink()
Path('manuscripts.json').write_text(json.dumps(assigned,ensure_ascii=False),encoding='utf-8')
print(f'{len(batch)} articles, {restored} previously verified speech passages restored.',flush=True)
result=subprocess.run([sys.executable,'publish-emirati.py','all','0','1'])
if result.returncode and review.is_dir():
    for path in sorted(review.glob('*.json'),key=lambda p:p.stat().st_mtime)[-20:]:
        print('Speech review:',path.read_text(encoding='utf8'),flush=True)
raise SystemExit(result.returncode)
