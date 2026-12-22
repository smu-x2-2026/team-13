from read import docs,Path
from html import escape
def table(t):
 return '<div class="scroll"><table>'+''.join('<tr>'+''.join(f'<td>{escape(c)}</td>' for c in row)+'</tr>' for row in t)+'</table></div>'
def article(d,k):
 out='<article id="doc%d"><h2>%s</h2>'%(k,d[0][1])
 for i,(s,t) in enumerate(d[1:],1):
  if k and i==11:continue
  tag={'Heading1':'h2','Heading2':'h3'}.get(s,'p')
  out+=table(t) if s=='table' else f'<{tag}>{escape(t)}</{tag}>'
 return out+'</article>'
src=Path('scripts/page.txt').read_text(encoding='utf-8-sig').replace('DOCUMENTS',''.join(article(d,k) for k,d in enumerate(docs))).replace('ACTIONS',table(docs[1][43][1]))
Path('prototype/FabCheck.html').write_bytes(('\n'.join(l.rstrip() for l in src.splitlines()).strip()+'\n').encode())
