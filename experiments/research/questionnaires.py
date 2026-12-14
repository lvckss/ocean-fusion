"""Official inventory materialization and label-free answer features; no MoE code."""
import csv
from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import numpy as np

from experiments.autonomy.run import atomic
from experiments.research.protocol import ProtocolViolation, file_hash, digest
from experiments.research.tabular import Candidate


@dataclass(frozen=True)
class Inventory:
    name: str
    items: tuple
    lower: int
    upper: int
    domains: tuple = ()
    facets: tuple = ()
    reverse: tuple = ()
    source: str = ''
    source_sha256: str = ''

    def __post_init__(self):
        expected = {'rome-mbti60':60,'ipip50':50,'bfi2-60':60}
        if self.name not in expected or len(self.items) != expected[self.name] or any(not t.strip() for t in self.items):
            raise ProtocolViolation('Questionnaire name/count/text mismatch')
        if self.domains and len(self.domains) != len(self.items):
            raise ProtocolViolation('Invalid questionnaire domain key')
        if self.reverse and len(self.reverse) != len(self.items):
            raise ProtocolViolation('Invalid questionnaire reverse key')
        if self.name == 'bfi2-60':
            if sorted(np.bincount(self.domains).tolist()) != [12]*5 or sorted(np.bincount(self.facets).tolist()) != [4]*15:
                raise ProtocolViolation('BFI-2 must contain five 12-item domains and fifteen 4-item facets')

    def as_dict(self):
        from dataclasses import asdict
        return asdict(self)

    @property
    def identity(self):
        return digest(self.as_dict())


class _TableRows(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows=[]; self.cells=None; self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='tr':self.cells=[]
        if tag=='td' and self.cells is not None:self.cell=[]
    def handle_data(self,data):
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag=='td' and self.cell is not None:
            self.cells.append(' '.join(' '.join(self.cell).split()));self.cell=None
        if tag=='tr' and self.cells is not None:
            self.rows.append(self.cells);self.cells=None


def parse_ipip(path):
    raw=Path(path).read_bytes()
    text=raw.decode('utf-16') if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else raw.decode('utf-8-sig')
    parser=_TableRows();parser.feed(text)
    rows={}
    for cells in parser.rows:
        if len(cells)<3 or not re.fullmatch(r'\d+\.',cells[0]):continue
        key=re.fullmatch(r'\(([1-5])([+\-])\)',cells[-1])
        if not key:raise ProtocolViolation('IPIP row has no official scoring key')
        number=int(cells[0][:-1]);domain=int(key[1])
        # Official factor IV is emotional stability; orient once to neuroticism.
        trait={1:3,2:0,3:2,4:4,5:1}[domain]
        reverse=(key[2]=='-') != (domain==4)
        if number in rows:raise ProtocolViolation('Duplicate IPIP item')
        rows[number]=(cells[1],trait,reverse)
    if set(rows)!=set(range(1,51)):raise ProtocolViolation('IPIP-50 parsing incomplete')
    return Inventory('ipip50',tuple(rows[i][0] for i in range(1,51)),1,5,
        domains=tuple(rows[i][1] for i in range(1,51)),reverse=tuple(rows[i][2] for i in range(1,51)),
        source='https://ipip.ori.org/New_IPIP-50-item-scale.htm',source_sha256=file_hash(path))


def parse_bfi2(text_path,pdf_path):
    text=Path(text_path).read_text();items={};keys={}
    for line in text.splitlines():
        m=re.match(r'^\s*(\d+)\.\s+(.*?)\s{3,}(\d+)\.\s+(.*?)\s*$',line)
        if m:
            for i,t in ((m[1],m[2]),(m[3],m[4])):
                if int(i) in items:raise ProtocolViolation('Duplicate BFI-2 item')
                items[int(i)]=t
        key=re.match(r'^([A-Za-z -]+):\s*([\dR, ]+)\s*$',line)
        if key:keys[key[1]]=re.findall(r'(\d+)(R?)',key[2])
    if set(items)!=set(range(1,61)):raise ProtocolViolation('BFI-2 form parsing incomplete')
    domain_names=['Agreeableness','Open-Mindedness','Conscientiousness','Extraversion','Negative Emotionality']
    facet_names=['Compassion','Respectfulness','Trust','Intellectual Curiosity','Aesthetic Sensitivity','Creative Imagination',
                 'Organization','Productiveness','Responsibility','Sociability','Assertiveness','Energy Level',
                 'Anxiety','Depression','Emotional Volatility']
    domains=[None]*60;facets=[None]*60;reverse=[None]*60
    for d,name in enumerate(domain_names):
        if len(keys.get(name,[]))!=12:raise ProtocolViolation('Incomplete official BFI-2 domain key')
        for number,sign in keys[name]:
            i=int(number)-1
            if domains[i] is not None:raise ProtocolViolation('BFI-2 domain overlap')
            domains[i]=d;reverse[i]=bool(sign)
    for f,name in enumerate(facet_names):
        if len(keys.get(name,[]))!=4:raise ProtocolViolation('Incomplete official BFI-2 facet key')
        for number,sign in keys[name]:
            i=int(number)-1
            if facets[i] is not None or reverse[i]!=bool(sign):raise ProtocolViolation('BFI-2 facet/domain key conflict')
            facets[i]=f
    return Inventory('bfi2-60',tuple(items[i] for i in range(1,61)),1,5,
        domains=tuple(domains),facets=tuple(facets),reverse=tuple(reverse),
        source='https://www.colby.edu/wp-content/uploads/2013/08/bfi2-form.pdf',source_sha256=file_hash(pdf_path))


def parse_rome(path,expected_sha256):
    if file_hash(path)!=expected_sha256:raise ProtocolViolation('ROME questionnaire differs from the audited source')
    rows={}
    for line in Path(path).read_text().splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'Q(\d+):\s+(.+)',line)
        if not m or int(m[1]) in rows:raise ProtocolViolation('Invalid ROME item')
        rows[int(m[1])]=m[2]
    if set(rows)!=set(range(1,61)):raise ProtocolViolation('ROME 60-item form incomplete')
    return Inventory('rome-mbti60',tuple(rows[i] for i in range(1,61)),-3,3,
        source='https://github.com/JasmineLyf/ROME/blob/0827cf13c722a940a58b44fd0054b32bb5ced979/data/questionnaire/mbti_questions.txt',
        source_sha256=file_hash(path))


def materialize(inputs,rome_path,rome_sha256):
    inputs=Path(inputs)
    inventories=[parse_rome(rome_path,rome_sha256),parse_ipip(inputs/'ipip50.html'),
                 parse_bfi2(inputs/'bfi2-form.txt',inputs/'bfi2-form.pdf')]
    for inventory in inventories:atomic(inputs/(inventory.name+'.json'),inventory.as_dict())
    atomic(inputs/'questionnaires_manifest.json',{'complete':True,'normalization_fitted':False,
        'inventories':{i.name:{'items':len(i.items),'identity':i.identity,'source_sha256':i.source_sha256,
                              'json_sha256':file_hash(inputs/(i.name+'.json'))} for i in inventories}})
    return inventories


def parse_response(raw,inventory,fragment_ids):
    try:value=json.loads(raw)
    except (TypeError,json.JSONDecodeError) as error:raise ProtocolViolation('Invalid answer JSON') from error
    if set(value)!= {'item_ids','responses','support_ids'}:
        raise ProtocolViolation('Unexpected response fields')
    count=len(inventory.items)
    if any(not isinstance(value[k],list) for k in ('item_ids','responses','support_ids')):
        raise ProtocolViolation('Answer fields must be arrays')
    if any(type(x) is not int for x in value['item_ids']) or value['item_ids']!=list(range(1,count+1)) or len(value['responses'])!=count or len(value['support_ids'])!=count:
        raise ProtocolViolation('Answer item order/count mismatch')
    answers=np.full(count,np.nan)
    for i,(response,support) in enumerate(zip(value['responses'],value['support_ids'])):
        if not isinstance(support,list) or any(type(x) is not int or x not in fragment_ids for x in support):
            raise ProtocolViolation('Answer cites an unknown/excluded fragment')
        if response is None:
            if support:raise ProtocolViolation('Abstention must not invent support')
        else:
            if type(response) is not int or not inventory.lower<=response<=inventory.upper or not support:
                raise ProtocolViolation('Answer scale/support invalid')
            answers[i]=response
    return answers


def answer_features(answers,inventory,aggregate=False):
    answers=np.asarray(answers,dtype=np.float64)
    if answers.ndim!=2 or answers.shape[1]!=len(inventory.items) or np.isinf(answers).any():
        raise ProtocolViolation('Incompatible answer matrix')
    finite=answers[np.isfinite(answers)]
    if np.any((finite<inventory.lower)|(finite>inventory.upper)|(finite!=np.floor(finite))):
        raise ProtocolViolation('Answers violate inventory scale')
    mask=np.isfinite(answers)
    output=[answers.copy(),mask.astype(float),mask.mean(1,keepdims=True)]
    if aggregate:
        if not inventory.domains or not inventory.reverse:raise ProtocolViolation('No official aggregate key for this inventory')
        oriented=answers.copy();rev=np.asarray(inventory.reverse,bool)
        oriented[:,rev]=inventory.lower+inventory.upper-oriented[:,rev]
        for kind,assignment in [('domain',inventory.domains),('facet',inventory.facets)]:
            if not assignment:continue
            groups=np.asarray(assignment)
            for group in sorted(set(groups)):
                ids=np.flatnonzero(groups==group);observed=mask[:,ids].sum(1)
                minimum=(8 if kind=='domain' else 3) if inventory.name=='bfi2-60' else 7
                sums=np.where(mask[:,ids],oriented[:,ids],0).sum(1)
                mean=np.divide(sums,np.maximum(observed,1));mean[observed<minimum]=np.nan
                output.extend([mean[:,None],(observed/len(ids))[:,None]])
    return np.concatenate(output,axis=1)


def response_candidates(blocks,spec):
    """The preregistered 55 direct + 22 matched-LUAR configurations, no pruning."""
    candidates=[]
    for name in ('rome-mbti60','ipip50','bfi2-60'):
        forms=('raw',) if name=='rome-mbti60' else ('raw','aggregate')
        for form in forms:
            key=name+'__'+form
            inputs=[(key,)]
            if name=='bfi2-60':inputs.append((key,'luar_mean'))
            for selection in inputs:
                suffix='+U' if len(selection)>1 else ''
                for alpha in spec['ridge_alphas']:
                    candidates.append(Candidate(f'{name}-{form}{suffix}-ridge-{alpha}',selection,alpha=alpha))
                for j,config in enumerate(spec['catboost']):
                    candidates.append(Candidate(f'{name}-{form}{suffix}-catboost-{j}',selection,algorithm='catboost',catboost=tuple(sorted(config.items()))))
    if len(candidates)!=77 or any(b not in blocks for c in candidates for b in c.blocks):
        raise ProtocolViolation('Incomplete preregistered Q1 feature/configuration set')
    return candidates
