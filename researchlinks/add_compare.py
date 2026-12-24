from pathlib import Path
p = Path("index_v2.html")
s = p.read_text(encoding="utf-8")
def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)
css = """dialog{box-sizing:border-box;width:min(900px,92vw);max-height:85vh;overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:14px;color:inherit;padding:24px}dialog::backdrop{background:#000b}.compare-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}.compare-panel{min-width:0;padding:16px;border:1px solid var(--line);border-radius:10px}.compare-panel p{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:700px){.compare-grid{grid-template-columns:1fr}}"""
replace("</style>", css + "</style>")
dialog = """<dialog id="compareDialog" aria-labelledby="compareTitle"><h2 id="compareTitle">Compare abstracts</h2><p class="muted">Inspect the original text and its context. Similarity does not establish a shared mechanism.</p><div id="compareGrid" class="compare-grid"></div><button type="button" id="closeCompare">Close comparison</button></dialog>"""
replace("</main>\n<script>", "</main>" + dialog + "\n<script>")
helper = """function compareColumn(label,p){const col=el('article',undefined,'compare-panel');col.append(el('p',label,'eyebrow'),el('h3',p.title||'Untitled'));if(p.field)col.append(el('p',p.field,'badge'));if(p.snapshot_may_be_truncated)col.append(el('p','Snapshot abstract may be clipped; check the original.','muted'));if(p.vector_truncated)col.append(el('p','Similarity uses only the first '+p.token_limit+' tokens.','muted'));col.append(el('p',p.abstract||'Abstract unavailable'));if(p.id&&/^W\\d+$/.test(p.id)){const a=el('a','Open in OpenAlex ↗');a.href='https://openalex.org/'+p.id;a.target='_blank';a.rel='noopener noreferrer';col.append(a)}return col}
function comparePapers(source,candidate){$('compareGrid').replaceChildren(compareColumn('Source',source),compareColumn('Candidate',candidate));$('compareDialog').showModal()}
$('closeCompare').onclick=()=>$('compareDialog').close();
"""
replace("function showResults(data,sourceId){", helper + "function showResults(data,sourceId,sourcePaper){")
replace("if(sourceId){const actions=", "if(sourcePaper){const b=el('button','Compare abstracts');b.type='button';b.onclick=()=>comparePapers(sourcePaper,p);c.append(b)}if(sourceId){const actions=")
replace("showResults(data,selected.id)", "showResults(data,selected.id,selected)")
replace("showResults(data,null)", "showResults(data,null,{title:'Your abstract',abstract:text,field:scope==='cross'?$('field').value:null})")
p.write_text(s, encoding="utf-8")
