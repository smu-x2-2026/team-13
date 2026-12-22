from pathlib import Path
import zipfile,xml.etree.ElementTree as E
def read(f):
 z=zipfile.ZipFile(f)
 b=E.fromstring(z.read('word/document.xml')).find('{*}body')
 def txt(e):return ''.join(x.text or '' for x in e.iter() if x.tag.endswith('}t'))
 for e in b:
  if e.tag.endswith('}tbl'):
   yield 'table',[[txt(c) for c in r.findall('{*}tc')] for r in e.findall('{*}tr')]
  elif txt(e):
   s=e.find('.//{*}pStyle')
   yield next(iter(s.attrib.values())) if s is not None else 'p',txt(e)
folder = Path(__file__).resolve().parents[1] / 'docs' / '1-plan'
docs = [list(read(folder / f'FabCheck_{kind}기획안.docx')) for kind in ('요약', '상세')]
