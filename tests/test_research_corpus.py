import csv,json,tempfile,unittest
from pathlib import Path
from experiments.research.corpus_variant import corpus_review_gate
from experiments.research.features import safe_pattern_source
from experiments.research.protocol import DependencyBlocked,ProtocolViolation,file_hash
from experiments.research.auxiliary import DocumentView
import numpy as np
from unittest.mock import patch

class CorpusTests(unittest.TestCase):
 def test_no_corpus_acceptance_without_signed_automatic_audit(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)
   samples=[{'sample_id':'a','body_sha256':'hash','group':'broad_exclusion'},
            {'sample_id':'b','body_sha256':'other','group':'suspected_result'}]
   with (p/'samples.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
   (p/'manifest.json').write_text(json.dumps({'sample_sha256':file_hash(p/'samples.csv')}))
   with self.assertRaises(DependencyBlocked):corpus_review_gate(p)
   audit=p/'audit';audit.mkdir();(audit/'audit.json').write_text('{}')
   rows=[{'reviewer':reviewer,'reviewer_kind':'llm','model_identity':reviewer,'prompt_sha256':reviewer,'response_sha256':reviewer,
           'uncertain':'no','confidence':'high','sample_id':r['sample_id'],'body_sha256':r['body_sha256'],
           'supported':'yes','explicit_bigfive':'yes' if r['group']=='suspected_result' else 'no'}
          for reviewer in ['one','two'] for r in samples]
   def write():
    with (audit/'annotations.csv').open('w',newline='') as f:
     w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
   write()
   with patch('experiments.research.audits.verify',return_value={}):
    self.assertEqual(corpus_review_gate(p,audit)['all_sample_size'],2)
    rows[2]['explicit_bigfive']='yes';write()
    quality=corpus_review_gate(p,audit)
    self.assertFalse(quality['c1_allowed']);self.assertEqual(quality['disagreement_ids'],['a'])

 def test_document_vocabulary_and_idf_are_fit_local(self):
  documents=['apples common text']*8+['oranges common text']*8+['secret heldout tokens']*4
  fit=np.arange(16);valid=np.arange(16,20)
  A,B,proof=DocumentView(documents,'words').fold_features(fit,valid)
  documents[16]='changed external vocabulary'
  C,D,other=DocumentView(documents,'words').fold_features(fit,valid)
  np.testing.assert_array_equal(A.toarray(),C.toarray());self.assertEqual(proof,other)

 def test_pattern_source_parser_never_executes_module(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'unsafe.py'
   p.write_text("I_AM = r'i am'\nPATRONES = {"+','.join(repr(str(i))+": I_AM + ' x'" for i in range(15))+"}\nraise RuntimeError('must not run')")
   self.assertEqual(len(safe_pattern_source(p)),15)
   p.write_text("I_AM = __import__('os').getcwd()\nPATRONES = {}")
   with self.assertRaises(ProtocolViolation):safe_pattern_source(p)

if __name__=='__main__':unittest.main()
