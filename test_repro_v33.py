import unittest, tempfile, json
from pathlib import Path
import pandas as pd
from repro_evidencia_v33 import load, EXPECTED, sha
class TestRepro(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);self.w=self.base/'reproduccion_desde_cero';self.w.mkdir()
        self.rows=[{'etapa':k,'tabla':t,'estado':'EXACTO' if i%4==0 else 'TOLERANCIA','max_diferencia_numerica':0 if i%4==0 else 1e-8} for k,ts in EXPECTED.items() for i,t in enumerate(ts)]
        self.meta={'expediente':r'C:\test\original','etapas':{k:'replica' for k in EXPECTED},'versiones_actuales':{'python':'3.11'}}
    def tearDown(self):self.tmp.cleanup()
    def write(self):
        pd.DataFrame(self.rows).to_csv(self.w/'comparacion_reproducibilidad.csv',index=False);(self.w/'reproduccion.json').write_text(json.dumps(self.meta))
    def test_full(self):
        self.write();d,s,_,_=load(self.w);self.assertEqual(s['total'],34);self.assertEqual(s['estado'],'SATISFACTORIO');self.assertEqual(s['porcentaje'],100)
    def test_missing(self):
        self.rows.pop();self.write();self.assertEqual(load(self.w)[1]['estado'],'INCOMPLETO')
    def test_duplicate(self):
        self.rows.append(self.rows[0]);self.write();self.assertRaises(ValueError,load,self.w)
    def test_invalid_tolerance(self):
        self.rows[1]['max_diferencia_numerica']=0.01;self.write();self.assertRaises(ValueError,load,self.w)
    def test_failed(self):
        self.rows[1]['estado']='DIFERENTE';self.rows[1]['max_diferencia_numerica']=0.01;self.write();self.assertEqual(load(self.w)[1]['estado'],'CON_DIFERENCIAS')
    def test_closure(self):
        a=self.base/'benchmark_v32_paso7_resultados'/'original';b=self.w/'benchmark_v32_paso7_resultados'/'replica';a.mkdir(parents=True);b.mkdir(parents=True)
        m={'elegibles':0,'bloqueados':5,'referencia':'RF base','promocion_autorizada':False};raw=json.dumps(m).encode();(a/'manifiesto.json').write_bytes(raw);(b/'manifiesto.json').write_bytes(raw);self.meta['hash_expediente']=sha(raw);self.write();self.assertTrue(load(self.w)[1]['cierre']['coincide']);m['elegibles']=1;(b/'manifiesto.json').write_text(json.dumps(m));self.assertEqual(load(self.w)[1]['estado'],'INCONSISTENTE')
if __name__=='__main__':unittest.main()
