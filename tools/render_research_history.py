"""Render the local research record for the existing static 8766 service."""
from pathlib import Path
from html import escape
import re

def inline(text):
    text=escape(text)
    text=re.sub(r'`([^`]+)`',r'<code>\1</code>',text)
    text=re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',text)
    def link(m):
        label,url=m.groups()
        if url.endswith('.md'):
            if url=='TRAINING_PLAN.md':url='attack-model-training-plan.html'
            else:url='research-docs/'+url
        return f'<a href="{url}">{label}</a>'
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',link,text)

def render(source,target):
    lines=source.read_text().splitlines();out=[];paragraph=[];table=False;listing=False;code=False
    def flush():
        if paragraph:out.append('<p>'+inline(' '.join(paragraph))+'</p>');paragraph.clear()
    for line in lines+['']:
        if line.startswith('```'):
            flush();out.append('</code></pre>' if code else '<pre><code>');code=not code;continue
        if code:out.append(escape(line)+'\n');continue
        if line.startswith('|'):
            flush()
            cells=[x.strip() for x in line.strip('|').split('|')]
            if all(re.fullmatch(r'[:\- ]+',x) for x in cells):continue
            if not table:out.append('<div class="table"><table>');table=True
            out.append('<tr>'+''.join('<td>'+inline(x)+'</td>' for x in cells)+'</tr>');continue
        if table:out.append('</table></div>');table=False
        if line.startswith('- '):
            flush()
            if not listing:out.append('<ul>');listing=True
            out.append('<li>'+inline(line[2:])+'</li>');continue
        if listing:out.append('</ul>');listing=False
        m=re.match(r'^(#{1,6}) (.*)',line)
        if m:flush();n=len(m[1]);out.append(f'<h{n}>'+inline(m[2])+f'</h{n}>')
        elif line.strip():paragraph.append(line.strip())
        else:flush()
    title=escape(source.stem)
    target.write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>攻击模型研究文档</title><style>body{font:16px system-ui;background:#f5f8fb;color:#172c40;margin:0}main{max-width:1100px;margin:auto;padding:28px 22px}p,li{line-height:1.85}h2{margin-top:36px}a{color:#0865b4}code{background:#e8eef3;padding:2px 4px;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:white;padding:16px}table{border-collapse:collapse;background:white;width:100%}td{padding:11px;border:1px solid #dce3e9;line-height:1.7}tr:first-child{font-weight:bold;background:#e7eff7}.table{overflow-x:auto}</style><main><p><a href="attack-model-research.html">返回实时监控</a> · <a href="attack-model-research-history.html">探索全过程</a> · <a href="attack-model-training-plan.html">当前计划</a></p>'''+''.join(out)+'</main></html>')

if __name__=='__main__':
    render(Path('docs/ATTACK_RESEARCH_HISTORY.md'),Path('visualization/attack-model-research-history.html'))
    render(Path('docs/TRAINING_PLAN.md'),Path('visualization/attack-model-training-plan.html'))
