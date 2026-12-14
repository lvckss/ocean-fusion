"""Incremental execution of the unchanged questionnaire token grammar.

Each unit uses the original literal encodings and choices. Consuming a leaf
advances to the next unit; only a null response changes its support to [].
No token or response is invented and no model score is changed.
"""
from experiments.research.structured import QuestionnaireGrammar
from experiments.research.protocol import ProtocolViolation


def trie(options):
    root={}
    for tokens,value in options:
        node=root
        for token in tokens:node=node.setdefault(token,{})
        if node:raise ProtocolViolation('Ambiguous grammar terminal')
        node['value']=value
    return root


class IncrementalGrammar(QuestionnaireGrammar):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.response_tries=[trie(options) for options in self.response_options]
        self.support_trie=trie(self.support_options)
        self.units=[('literal',self.prefix)]+[('response',i) for i in range(self.count)]+[('literal',self.bridge)]
        for i in range(self.count):
            if i:self.units.append(('literal',self.encode(',')))
            self.units.append(('support',i))
        self.units.append(('literal',self.finish));self.literal_tries={};self.reset()

    def root(self):
        if self.unit==len(self.units):return None
        kind,value=self.units[self.unit]
        if kind=='response':return self.response_tries[value]
        if kind=='support':
            if self.responses[value] is not None:return self.support_trie
            value=self.encode('[]')
        if value not in self.literal_tries:self.literal_tries[value]=trie([(value,None)])
        return self.literal_tries[value]

    def reset(self):
        self.unit=0;self.responses=[];self.seen=();self.eos_seen=False;self.node=self.root()

    def allowed(self,tokens):
        tokens=tuple(int(x) for x in tokens)
        if len(tokens)<len(self.seen) or tokens[:len(self.seen)]!=self.seen:self.reset()
        for token in tokens[len(self.seen):]:
            if self.unit==len(self.units):
                if token==self.eos and not self.eos_seen:self.eos_seen=True;continue
                raise ProtocolViolation('Trailing output outside JSON grammar')
            if token not in self.node:raise ProtocolViolation('Generated token outside registered grammar')
            self.node=self.node[token]
            if 'value' in self.node:
                if len(self.node)!=1:raise ProtocolViolation('Ambiguous grammar choice')
                if self.units[self.unit][0]=='response':self.responses.append(self.node['value'])
                self.unit+=1;self.node=self.root()
        self.seen=tokens
        return [self.eos] if self.node is None else sorted(self.node)
