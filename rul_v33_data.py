"""Lectura documental de RUL Lab V3.3. No entrena ni escribe evidencias."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = 'benchmark_v32_paso7_resultados'
REQUIRED = ['manifiesto.json', 'inventario_sha256.csv', 'informe_consolidado.md', 'decisiones.csv']

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def runs(base, folder, files):
    return sorted((p for p in (Path(base)/folder).glob('*') if p.is_dir() and all((p/f).is_file() for f in files)), reverse=True)

def load_expediente(path):
    path = Path(path).resolve()
    inv = pd.read_csv(path/'inventario_sha256.csv', dtype={'archivo':str, 'sha256':str})
    if not inv.archivo.is_unique:
        raise ValueError('Inventario con rutas duplicadas.')
    lookup = inv.set_index('archivo')
    def checked(rel):
        rel = Path(rel).as_posix()
        p = (path/rel).resolve()
        if not p.is_relative_to(path) or rel not in lookup.index or not p.is_file():
            raise ValueError(f'Falta evidencia inventariada: {rel}')
        row = lookup.loc[rel]
        if sha(p) != row.sha256 or p.stat().st_size != int(row.bytes):
            raise ValueError(f'Evidencia alterada: {rel}')
        return p
    meta = readj(checked('manifiesto.json'))
    if meta['id'] != path.name or meta['test_oficial_utilizado'] is not False or meta['promocion_autorizada'] is not False:
        raise ValueError('Protocolo de expediente incompatible.')
    origin = {int(o['etapa']): o for o in meta['origenes']}
    if len(meta['origenes']) != 7 or set(origin) != set(range(7)):
        raise ValueError('Cadena de etapas incompleta.')
    def stage(i, filename):
        o = origin[i]; name = o['id']
        if Path(name).name != name or name in ('.','..'):
            raise ValueError('Identificador de origen inválido.')
        folder = f'evidencias/{i:02d}_{name}'
        mp = checked(f'{folder}/manifiesto.json')
        if sha(mp) != o['sha256_manifiesto']:
            raise ValueError(f'Linaje alterado en etapa {i}.')
        return checked(f'{folder}/{filename}')
    tables = {
        'cv': pd.read_csv(stage(0,'ranking.csv')),
        'pairs': pd.read_csv(stage(1,'comparaciones.csv')),
        'sensitivity': pd.read_csv(stage(2,'frecuencias.csv')),
        'optimization': pd.read_csv(stage(3,'comparacion_base_optimizado.csv')),
        'multisensor': pd.read_csv(stage(4,'ranking.csv')),
        'pareto': pd.DataFrame(readj(stage(5,'manifiesto.json'))['resumen']),
        'decisions': pd.read_csv(checked('decisiones.csv')),
    }
    stage(6,'manifiesto.json')
    decisions = tables['decisions']
    if (decisions.decision.eq('ELEGIBLE_PARA_REVISION').sum() != meta['elegibles'] or decisions.decision.eq('BLOQUEADO_POR_REGLAS').sum() != meta['bloqueados'] or not decisions.promocion_autorizada.astype(str).str.lower().eq('false').all()):
        raise ValueError('Decisiones incompatibles con el manifiesto.')
    return meta, tables, len(inv)

def load_benchmark(path):
    path = Path(path)
    m = readj(path/'manifiesto.json')
    if m['id'] != path.name:
        raise ValueError('Identificador del benchmark inconsistente.')
    d = pd.read_csv(path/'metricas.csv')
    q = d[d.conjunto.eq('test_oficial')].copy()
    if q.empty or not q.n.eq(100).all():
        raise ValueError('No hay métricas del test oficial de 100 motores.')
    return m, q.sort_values('rmse')
