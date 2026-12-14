import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.autonomy.run import atomic
from experiments.research.contexts import pack
from experiments.research.generation import Fragment
from experiments.research.inference.evidence import PackingMemo,obtain_response
from experiments.research.protocol import DependencyBlocked,ProtocolViolation,digest
from experiments.research.selection import PostSelector


class Tokenizer:
    def encode(self,text,**kwargs):
        return [ord(c) for c in text[::8]]

    def apply_chat_template(self,messages,**kwargs):
        return self.encode(json.dumps(messages),add_special_tokens=False)


class Corpus:
    def __init__(self):
        self.bodies=['I enjoy reading. '*2500,'I help my friends.','A different author café 😃']
        self.calls=0

    def texts(self,rows):
        self.calls+=1
        return [self.bodies[int(i)] for i in rows]


def selector():
    bags=SimpleNamespace(index=np.asarray([(0,7),(0,9),(1,12)],
        dtype=[('author_index','i8'),('source_post_id','i8')]),
        authors=[{'username':'synthetic-a'},{'username':'synthetic-b'}])
    obj=SimpleNamespace(bags=bags,corpus=Corpus())
    obj.fragments=lambda a,r,t,**kw:PostSelector.fragments(obj,a,r,t,**kw)
    return obj


class DummyGenerator:
    def __init__(self,cache,raw):
        self.cache=cache;self.raw=raw;self.calls=[]

    def generate(self,messages,**kwargs):
        self.calls.append(kwargs)
        return self.raw,dict(input_tokens=100,output_tokens=30)

    def evidence(self,*args):
        raise AssertionError('A cached failed attempt must consume only its remaining retry')


class EvidenceTests(unittest.TestCase):
    def test_exact_packing_both_kinds_and_authors_with_bounded_pure_caches(self):
        obj=selector();tokenizer=Tokenizer();memo=PackingMemo(obj,tokenizer);rows=np.asarray([0,1])
        expected={kind:pack(obj,0,rows,tokenizer,kind=kind) for kind in ('E1','E2')}
        before=obj.corpus.calls;actual=memo.author(0,rows)
        self.assertEqual(expected,actual)
        self.assertEqual(obj.corpus.calls-before,1)
        self.assertLess(memo.body_reads,memo.requested_body_reads)
        self.assertLess(memo.encode_calls,memo.requested_encode_calls)
        # A caller cannot mutate token IDs retained by the memoizer.
        tokens=memo.encode('repeat text',add_special_tokens=False);tokens.append(-1)
        self.assertNotIn(-1,memo.encode('repeat text',add_special_tokens=False))
        other=memo.author(1,np.asarray([2]))
        for value in other.values():
            self.assertTrue(all(f.author_id!='author-'+hashlib.sha256(b'synthetic-a').hexdigest()[:16] for f in value[0]))
        with self.assertRaises(ProtocolViolation):memo.author(0,np.asarray([2]))

    def test_interrupted_format_retry_is_resumed_once_and_exhaustion_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            f=Fragment.from_body('synthetic',7,'I enjoy reading.')
            context=dict(author_id='synthetic',kind='E1',fragments=[f.payload()],
                expected_generator_signature=dict(source={'synthetic':True},messages=[],kind='E1'))
            sig=context['expected_generator_signature'];failed=root/(digest(sig)+'.failed.json')
            attempt=dict(raw='not JSON',input_tokens=100,output_tokens=30)
            atomic(failed,dict(signature=sig,attempts=[attempt],error='first malformed JSON'))
            raw=json.dumps(dict(author_id='synthetic',observations=[],abstain_reason='insufficient evidence'))
            generator=DummyGenerator(root,raw)
            result=obtain_response(generator,context)
            self.assertEqual(len(result['attempts']),2)
            self.assertEqual(generator.calls,[dict(limit=2400,retry=True)])
            self.assertTrue(failed.exists())
            (root/(digest(sig)+'.json')).unlink()
            atomic(failed,dict(signature=sig,attempts=[attempt,attempt],error='both malformed'))
            with self.assertRaises(DependencyBlocked):obtain_response(generator,context)
            self.assertEqual(len(generator.calls),1)


if __name__=='__main__':unittest.main()
