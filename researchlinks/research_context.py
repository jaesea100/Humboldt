"""Select compact, topic-anchored excerpts for downstream reasoning."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GENERIC = ENGLISH_STOP_WORDS | frozenset('find construct give determine possible problem solution answer return list integers integer values value distinct using used use at least most exactly each every first last order numbered given such must set computation compute solve method technique approach research paper study result'.split())
BROAD_PHRASES={('undirected','graph'),('directed','graph'),('graph','algorithm'),('input','data'),('mathematical','model'),('computer','science'),('research','problem'),('machine','learning')}
WORD = re.compile(r'[A-Za-z][A-Za-z0-9-]+')


def normalize(word):
    word=word.lower()
    if word.endswith('ies') and len(word)>5:return word[:-3]+'y'
    if word.endswith('s') and not word.endswith(('ss','us','is')) and len(word)>4:return word[:-1]
    return word


def tokens(text):return [normalize(w.group()) for w in WORD.finditer(text)]


def topic_terms(text):return {w for w in tokens(text) if w not in GENERIC and len(w)>2}


def topic_phrases(text):
    words=tokens(text)
    # Keep literal neighboring words; one generic word is allowed only when it
    # is the technical noun (difference set, linear code, etc.).
    return {(a,b) for a,b in zip(words,words[1:]) if a not in GENERIC and len(a)>2 and (b not in GENERIC or b in {'set','method'}) and len(b)>2 and (a,b) not in BROAD_PHRASES}


METHOD = re.compile(
    r'\b(?:using|via|apply|applied|combine|derive|derived|reduce|transform|'
    r'construct|compute|calculate|estimate|select|branch|iterate|initialize|'
    r'heuristic|recurrence|recursively|algorithm|procedure|criterion|conditions?)\b', re.I)
ACTION = re.compile(
    r'\b(?:by|using|via|based on|first|then|next|until|instead of|'
    r'consists of|in terms of|main idea|key step|if and only if)\b', re.I)


def excerpt(text, anchors, limit=480):
    """Prefer complete, method-bearing sentences while retaining exact source offsets."""
    if len(text) <= limit:
        return text, 0, len(text)
    boundaries = [0]
    boundaries.extend(m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z\\$])|\n{2,}', text))
    boundaries.append(len(text))
    best = None
    for i, start in enumerate(boundaries[:-1]):
        for end in boundaries[i+1:]:
            if end-start > limit:
                break
            passage = text[start:end].strip()
            if not passage:
                continue
            score = (len(topic_terms(passage) & anchors)
                     + 2*bool(METHOD.search(passage)) + 2*bool(ACTION.search(passage)))
            rank = (score, len(passage), -start)
            if best is None or rank > best[0]:
                left = start + len(text[start:end])-len(text[start:end].lstrip())
                best = (rank, passage, left, left+len(passage))
    if best is not None:
        return best[1:]
    # Long mathematical statements can exceed the entire excerpt budget.
    # Choose word boundaries and keep the strongest concentration of anchors.
    words = list(re.finditer(r'\S+', text))
    best = (0, 0, 0)
    end = 0
    for i, first in enumerate(words):
        while end < len(words) and words[end].end()-first.start() <= limit:
            end += 1
        if end > i:
            stop = words[end-1].end()
            score = len(topic_terms(text[first.start():stop]) & anchors)
            if (score, stop-first.start()) > best[:2]:
                best = (score, stop-first.start(), first.start())
    _, length, start = best
    return text[start:start+length], start, start+length


def select_solver_context(problem,donors,passages,limit=2):
    qterms=topic_terms(problem);qphrases=topic_phrases(problem);candidates=[]
    for kind,rows in [('paper',donors),('passage',passages)]:
        for row in rows:
            title=row.get('title') if kind=='paper' else row.get('document_title')
            text=row.get('abstract') if kind=='paper' else row.get('text')
            if not title or not text:continue
            title_phrases=qphrases & topic_phrases(title);body_phrases=qphrases & topic_phrases(text)
            title_terms=qterms & topic_terms(title);body_terms=qterms & topic_terms(text)
            # A single general word (e.g., graph, network, coding) does not
            # qualify a source. A strong title phrase or body phrase plus a
            # title anchor is required for the solver-facing shortlist.
            if not title_phrases and not (body_phrases and title_terms and len(body_terms)>=3):continue
            matched=title_terms|body_terms;phrases=title_phrases|body_phrases
            score=6*len(title_phrases)+2*len(body_phrases)+len(title_terms)+.25*len(body_terms)
            # Abstract-derived technical records are explicitly labeled.
            source_id=row['id'] if kind=='paper' else row['passage_id'];document=source_id if kind=='paper' else row['document_id']
            provenance=row.get('provenance') or {};source_hash=provenance.get('source_sha256') if kind=='paper' else row.get('source_sha256')
            source_url=provenance.get('source_url') if kind=='paper' else row.get('source_url')
            if not source_hash or not source_url:continue
            snippet,start,end=excerpt(text,matched)
            if not snippet:continue
            score += 2*bool(METHOD.search(snippet)) + 2*bool(ACTION.search(snippet))
            offset=0 if kind=='paper' else row.get('source_char_start',0)
            candidates.append((score,kind,document,source_id,{'source_kind':kind,'source_id':source_id,'document_id':document,'title':title,'text':snippet,
                'source_url':source_url,'source_sha256':source_hash,'source_char_start':offset+start,'source_char_end':offset+end,
                'matched_phrases':[' '.join(p) for p in sorted(phrases)],'matched_terms':sorted(matched),
                'source_format':'abstract' if kind=='paper' or document.startswith('openalex:') else 'full_text_passage'}))
    candidates.sort(key=lambda x:(-x[0],x[1]!='passage',x[3]))
    selected=[];seen=set()
    for _,kind,document,source_id,item in candidates:
        if document in seen:continue
        seen.add(document);selected.append(item)
        if len(selected)>=limit:break
    return {'strategy':'method_sentence_v2','status':'selected' if selected else 'no_supported_context','results':selected,
            'candidate_count':len(donors)+len(passages),'qualified_count':len(candidates),'max_sources':limit,'max_excerpt_chars':480}
