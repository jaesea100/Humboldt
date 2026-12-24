import hashlib
from research_context import select_solver_context


def row(pid,title,text):
    return {'passage_id':pid,'document_id':'openalex:'+pid,'document_title':title,'text':text,'source_url':'https://example.org/'+pid,
            'source_sha256':hashlib.sha256(text.encode()).hexdigest(),'source_char_start':0}


def test_selects_compact_source_with_exact_offsets_and_discards_weak_matches():
    query='Construct a cyclic difference set where each nonzero difference occurs exactly once.'
    text='Intro. '*90+'A cyclic difference set in a finite group has this property. '*5
    strong=row('a','Cyclic difference sets and finite groups',text)
    weak=row('b','Global optimization and neural networks','Scientific work which describes a model.')
    duplicate=dict(strong,passage_id='duplicate')
    result=select_solver_context(query,[],[weak,strong,duplicate])
    assert result['status']=='selected' and len(result['results'])==1
    selected=result['results'][0]
    assert selected['source_format']=='abstract'
    assert text[selected['source_char_start']:selected['source_char_end']]==selected['text']
    assert len(selected['text'])<=480
    assert 'cyclic difference' in selected['matched_phrases']


def test_abstains_on_generic_graph_match():
    query='Find the graph bandwidth of this undirected graph.'
    weak=row('weak','An undirected graph of social connections','An undirected graph representing a community.')
    assert select_solver_context(query,[],[weak])['status']=='no_supported_context'


def test_method_excerpt_preserves_sentence_and_exact_source():
    from research_context import excerpt
    text='An introductory statement. '*24+'The algorithm combines two queues using a bidirectional search. '+'An unrelated observation. '*24
    selected,start,end=excerpt(text,{'queue','search'},limit=110)
    assert selected==text[start:end]
    assert 'bidirectional search.' in selected and len(selected)<=110
    assert start==0 or text[start-1].isspace()
    assert end==len(text) or text[end].isspace()


def test_long_statement_fallback_uses_word_boundaries():
    from research_context import excerpt
    text='word '*100+'search procedure'
    selected,start,end=excerpt(text,{'search'},limit=64)
    assert selected==text[start:end] and 'search' in selected
    assert start==0 or text[start-1].isspace()
    assert end==len(text) or text[end].isspace()
