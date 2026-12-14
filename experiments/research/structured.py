"""Finite token grammar for questionnaire JSON; never repairs a model's past output.

Only syntax/known IDs are forced. Responses and primary support choices remain
model decisions. Semantic support still needs the preregistered double LLM audit (optional posthoc human review).
"""
from experiments.research.protocol import ProtocolViolation


class QuestionnaireGrammar:
    def __init__(self,tokenizer,count,lower,upper,post_ids):
        self.tokenizer=tokenizer;self.count=int(count);self.callback_invocations=0
        self.post_ids=tuple(sorted(set(post_ids)))
        if count not in (50,60) or any(type(x) is not int or x<1 for x in self.post_ids):
            raise ProtocolViolation('Invalid questionnaire grammar IDs/count')
        self.values=[None] if not self.post_ids else [*range(lower,upper+1),None]
        self.prefix=self.encode('{"item_ids":['+','.join(map(str,range(1,count+1)))+'],"responses":[')
        self.bridge=self.encode(',"support_ids":[')
        self.finish=self.encode(']}')
        self.eos=tokenizer.eos_token_id
        if type(self.eos) is not int:raise ProtocolViolation('A fixed EOS token is required')
        self.response_options=[]
        for i in range(count):
            delimiter=',' if i<count-1 else ']'
            self.response_options.append([(self.encode(('null' if v is None else str(v))+delimiter),v) for v in self.values])
        self.support_options=[(self.encode('['+str(p)+']'),p) for p in self.post_ids]
        max_response=sum(max(len(ids) for ids,_ in options) for options in self.response_options)
        max_support=max([len(self.encode('[]'))]+[len(ids) for ids,_ in self.support_options])
        self.maximum_tokens=len(self.prefix)+max_response+len(self.bridge)+count*max_support+(count-1)*len(self.encode(','))+len(self.finish)+1

    def encode(self,text):
        ids=tuple(self.tokenizer.encode(text,add_special_tokens=False))
        if not ids:raise ProtocolViolation('Empty literal encoding')
        # For this ASCII output grammar, literal encoding must round-trip exactly.
        if self.tokenizer.decode(list(ids),skip_special_tokens=True)!=text:
            raise ProtocolViolation('Tokenizer does not preserve the JSON grammar literals')
        return ids

    def allowed(self,tokens):
        tokens=tuple(int(x) for x in tokens);cursor=0
        def literal(expected):
            nonlocal cursor
            for token in expected:
                if cursor==len(tokens):return [token]
                if tokens[cursor]!=token:raise ProtocolViolation('Generated token outside the registered JSON grammar')
                cursor+=1
            return None
        def choice(options):
            nonlocal cursor
            candidates=[(tuple(ids),value) for ids,value in options];position=0
            while True:
                completed=[value for ids,value in candidates if len(ids)==position]
                if completed:
                    if len(completed)!=1 or len(candidates)!=1:
                        raise ProtocolViolation('Ambiguous grammar choices; include a delimiter')
                    return None,completed[0]
                if cursor==len(tokens):return sorted({ids[position] for ids,_ in candidates}),None
                token=tokens[cursor];cursor+=1
                candidates=[(ids,value) for ids,value in candidates if ids[position]==token]
                if not candidates:raise ProtocolViolation('Generated decision outside the registered choices')
                position+=1
        needed=literal(self.prefix)
        if needed is not None:return needed
        responses=[]
        for options in self.response_options:
            needed,value=choice(options)
            if needed is not None:return needed
            responses.append(value)
        needed=literal(self.bridge)
        if needed is not None:return needed
        for i,value in enumerate(responses):
            if i:
                needed=literal(self.encode(','))
                if needed is not None:return needed
            if value is None:
                needed=literal(self.encode('[]'))
                if needed is not None:return needed
            else:
                needed,_=choice(self.support_options)
                if needed is not None:return needed
        needed=literal(self.finish)
        if needed is not None:return needed
        if cursor!=len(tokens):
            if tuple(tokens[cursor:])!=(self.eos,):raise ProtocolViolation('Trailing output outside JSON grammar')
        return [self.eos]

    def callback(self,prompt_length):
        def allowed(batch_id,input_ids):
            self.callback_invocations+=1
            if batch_id!=0:raise ProtocolViolation('Only registered single-author inference is supported')
            return self.allowed(input_ids[prompt_length:].tolist())
        return allowed
