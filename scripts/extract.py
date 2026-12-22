from pathlib import Path
import re
src=Path('prototype/FabCheck.html').read_text('utf8')
articles=re.findall(r'<article.*?</article>',src,re.S)
assert len(articles)==2
logo=re.search('<svg.*?</svg>',src).group()
html="""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FabCheck | 요약·상세 기획안</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f5fa;color:#1b2339;font:16px/1.85 "Segoe UI","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:anywhere;letter-spacing:-.025em}
header{background:white;border-bottom:1px solid #dee2ee}
nav,main{max-width:960px;margin:auto;width:94%}
nav,h1{display:flex;align-items:center;gap:10px}
nav{padding:16px 0;flex-wrap:wrap}
h1{margin:0 auto 0 0;font-size:22px;letter-spacing:-.04em}
button{background:white;color:#47506b;border:1px solid #dce0ec;border-radius:9px;font:600 14px/1.5 inherit;font-family:inherit;font-weight:600;padding:10px 16px;cursor:pointer}
button:hover{border-color:#594bea}
button[aria-pressed=true]{background:#594bea;color:white;border-color:#594bea}
article{background:white;border:1px solid #e2e5ef;border-radius:18px;margin:28px 0;padding:clamp(20px,5vw,64px)}
h2{font-size:26px;line-height:1.4;margin:52px 0 18px;padding-top:36px;border-top:1px solid #dde2ed;letter-spacing:-.05em}
h2:first-child{margin-top:0;padding:0;border:0;font-size:clamp(25px,4vw,35px)}
h2:first-child+p{color:#424e6b;font-size:18px}
h3{color:#5144cb;margin:32px 0 8px;font-size:19px}
p{margin:10px 0}
.scroll{overflow:auto;margin:16px 0}
table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.65}
td{padding:13px;border-bottom:1px solid #e1e5ee}
td:first-child{min-width:110px;font-weight:600}
tr:first-child{background:#eeeffd;color:#383581;font-weight:700}
@media(max-width:620px){h1{width:100%;margin-bottom:5px}button{flex:auto;padding:10px 5px}article{margin:15px 0}table{min-width:475px}}
@media print{@page{margin:17mm}header{display:none}body,article{background:white;font-size:11pt}main,article{width:100%;margin:0;padding:0;border:0}h2,h3{break-after:avoid}tr{break-inside:avoid}table{min-width:0;font-size:10pt}.scroll{overflow:visible}td{padding:7px}}
</style>
</head>
<body>
<header><nav aria-label="기획안 선택"><h1>LOGO FabCheck 기획안</h1>
<button aria-pressed="true" onclick="showDoc(0)">요약 기획안</button>
<button aria-pressed="false" onclick="showDoc(1)">상세 기획안</button>
<button onclick="window.print()">인쇄</button>
</nav></header>
<main>
SUMMARY
DETAIL
</main>
<script>
function showDoc(index){
 document.querySelectorAll('article').forEach((a,i)=>a.hidden=index!==i)
 document.querySelectorAll('[aria-pressed]').forEach((b,i)=>b.setAttribute('aria-pressed',String(index===i)))
 window.scrollTo(0,0)
}
</script>
</body>
</html>
""".replace('LOGO',logo).replace('SUMMARY',articles[0]).replace('DETAIL',articles[1].replace('<article ','<article hidden ')).replace('font:600 14px/1.5 inherit','font-size:14px;line-height:1.5')
Path('prototype/FabCheck_기획안.html').write_bytes(html.encode())
