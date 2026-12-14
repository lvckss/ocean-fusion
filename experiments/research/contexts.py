"""Deterministic label-free packing with both post and full prompt limits."""
from experiments.research.generation import questionnaire_messages,evidence_messages,_prompt_block
from experiments.research.protocol import DependencyBlocked,ProtocolViolation


def pack(selector,author,rows,tokenizer,*,inventories=None,kind=None):
    """The three questionnaire inventories share the exact same fragments."""
    retry=_prompt_block('## Reintentos y controles',0)
    total_cap=4096 if inventories is not None else 2400
    def build(cap):
        fragments=selector.fragments(author,rows,tokenizer,post_token_cap=cap)
        if inventories is not None:
            messages=[questionnaire_messages(i,fragments) for i in inventories]
        else:
            ident=fragments[0].author_id if fragments else 'empty-author-'+str(author)
            messages=[evidence_messages(ident,fragments,kind)]
        lengths=[]
        for value in messages:
            for attempt in (value,value+[{'role':'user','content':retry}]):
                # Transformers 5 can default to BatchEncoding: len(mapping) is
                # the number of fields, not input tokens. Request token IDs.
                encoded=tokenizer.apply_chat_template(attempt,tokenize=True,add_generation_prompt=True,
                                                      enable_thinking=False,return_dict=False)
                if not isinstance(encoded,(list,tuple)) or any(type(token) is not int for token in encoded):
                    raise ProtocolViolation('Prompt packing requires a flat sequence of token IDs')
                lengths.append(len(encoded))
        return fragments,max(lengths)
    low,high=0,2048;best=None
    while low<=high:
        cap=(low+high)//2;fragments,length=build(cap)
        if length<=total_cap:best=(fragments,cap,length);low=cap+1
        else:high=cap-1
    if best is None:raise DependencyBlocked('Questionnaire/instructions alone exceed the frozen total context cap')
    return best
