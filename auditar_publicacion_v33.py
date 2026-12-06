"""Auditoria local de solo lectura. No publica, no entrena y no altera evidencias."""
from pathlib import Path
import csv, hashlib, json, re, subprocess, sys, zipfile
ROOT = Path(__file__).resolve().parent
SELECTED = {
 'benchmark_resultados': '20261204_225736_9e9aee',
 'benchmark_v31_resultados': '20261204_232712_7791cb',
 'benchmark_v32_paso1_resultados': '20261204_234028_cadc24',
 'benchmark_v32_paso2_resultados': '20261204_234335_dfe103',
 'benchmark_v32_paso3_resultados': '20261204_234746_f2328e',
 'benchmark_v32_paso4_resultados': '20261205_000233_c824e2',
 'benchmark_v32_paso5_resultados': '20261205_001158_2bc811',
 'benchmark_v32_paso6_resultados': '20261205_001643_b2bd8f',
 'benchmark_v32_paso7_resultados': '20261205_003137_48b381',
}
TEXT = {'.json','.csv','.md','.txt','.py','.toml','.bat','.yaml','.yml','.html','.ini','.log'}
PATTERNS = {
 'ruta_usuario_windows': re.compile(r'(?i)[A-Z]:[\\/]+Users[\\/]+'),
 'ruta_usuario_unix': re.compile(r'/(?:home|Users)/[^/\s]+/'),
 'posible_token': re.compile(r'(?i)\b(?:ghp_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|hf_[a-z0-9]{20,}|sk-[a-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b'),
 'posible_clave_privada': re.compile(r'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----'),
 'posible_credencial_url': re.compile(r'https?://[^\s/:]+:[^\s/@]+@'),
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rel(p): return p.relative_to(ROOT).as_posix()
def report():
 print('=== AUDITORIA V3.3: SOLO LECTURA ===')
 print('Python:',sys.version.split()[0])
 paths=[]; issues=[]; total=0
 for folder,run in SELECTED.items():
  d=ROOT/folder/run
  if not d.is_dir(): issues.append('Falta: '+rel(d)); continue
  fs=[p for p in d.rglob('*') if p.is_file()]; paths.extend(fs)
  size=sum(p.stat().st_size for p in fs); total+=size
  print(f'{folder}/{run}: {len(fs)} archivos, {size/1024**2:.2f} MiB')
 print(f'Total seleccionado (sin replica): {total/1024**2:.2f} MiB')
 exp=ROOT/'benchmark_v32_paso7_resultados'/SELECTED['benchmark_v32_paso7_resultados']
 try:
  m=read(exp/'manifiesto.json'); expected=list(SELECTED.values())[1:8]
  if [v['id'] for v in m['origenes']]!=expected: raise ValueError('IDs de origen diferentes')
  with (exp/'inventario_sha256.csv').open(encoding='utf-8-sig',newline='') as f: inv=list(csv.DictReader(f))
  names=[r['archivo'] for r in inv]
  if not names or len(set(names))!=len(names): raise ValueError('Inventario vacio o duplicado')
  for r in inv:
   p=(exp/r['archivo']).resolve()
   if not p.is_relative_to(exp.resolve()) or not p.is_file() or sha(p)!=r['sha256'] or p.stat().st_size!=int(r['bytes']): raise ValueError('Archivo inventariado alterado o ausente')
  with zipfile.ZipFile(exp/'expediente_v32.zip') as z:
   entries=z.namelist()
   if len(entries)!=len(set(entries)) or set(entries)!=set(names)|{'inventario_sha256.csv'}: raise ValueError('Contenido ZIP no coincide')
   for n in entries:
    if hashlib.sha256(z.read(n)).hexdigest()!=sha(exp/n): raise ValueError('Hash ZIP no coincide')
  for o,(folder,run) in zip(m['origenes'],list(SELECTED.items())[1:8]):
   orig=ROOT/folder/run/'manifiesto.json'; copy=exp/'evidencias'/f"{o['etapa']:02d}_{run}"/'manifiesto.json'
   if sha(orig)!=o['sha256_manifiesto'] or sha(copy)!=o['sha256_manifiesto']: raise ValueError('Linaje no coincide')
  print('Expediente: OK,',len(inv),'archivos inventariados; ZIP y 7 manifiestos de origen coinciden.')
 except Exception as e: issues.append('Expediente no verificado: '+type(e).__name__+' (revisar localmente)')
 w=ROOT/'reproduccion_desde_cero'
 for name in ['comparacion_reproducibilidad.csv','reproduccion.json','requirements_entorno_actual.txt']:
  p=w/name
  if p.is_file(): paths.append(p)
  else: issues.append('Falta: '+rel(p))
 try:
  c=read(w/'reproduccion.json'); new=c['etapas']['7']
  if not isinstance(new,str) or not re.fullmatch(r'[0-9]{8}_[0-9]{6}_[a-f0-9]{6}',new): raise ValueError('ID replica invalido')
  p=w/'benchmark_v32_paso7_resultados'/new/'manifiesto.json'; paths.append(p)
  if c['hash_expediente']!=sha(exp/'manifiesto.json'): raise ValueError('Hash original no coincide')
  print('Replica: origen confirmado; cierre',new)
 except Exception as e: issues.append('Replica no verificada: '+type(e).__name__)
 # Escanear archivos de texto seleccionados sin imprimir sus valores.
 print('\n=== HALLAZGOS DE RUTAS Y POSIBLES SECRETOS (sin valores) ===')
 count=0
 for p in sorted(set(paths)):
  if not p.is_file(): continue
  if p.stat().st_size>=50*1024**2: print('ARCHIVO >=50 MiB:',rel(p)); count+=1
  if p.suffix.lower() not in TEXT: continue
  try: s=p.read_text(encoding='utf-8-sig')
  except UnicodeError: issues.append('Texto no inspeccionado: '+rel(p)); continue
  flags=[name for name,pattern in PATTERNS.items() if pattern.search(s)]
  if flags: print(rel(p),':',', '.join(flags)); count+=1
 print('Archivos con hallazgos:',count)
 print('\n=== ARCHIVOS MAS GRANDES ===')
 for p in sorted(set(paths),key=lambda p:p.stat().st_size if p.is_file() else 0,reverse=True)[:10]:
  if p.is_file(): print(f'{p.stat().st_size/1024**2:.2f} MiB  {rel(p)}')
 print('\n=== INCIDENCIAS DE INTEGRIDAD O DISPONIBILIDAD ===')
 for i in issues: print(i)
 if not issues: print('Ninguna detectada.')
 print('Auditoria parcial: no garantiza ausencia de secretos ni inspecciona imagenes, metadatos binarios o todo el repositorio.')
 print('No se modificaron archivos ni se hizo git add/push.')
 return 1 if issues else 0
if __name__=='__main__': raise SystemExit(report())
