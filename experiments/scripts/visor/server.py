#!/usr/bin/env python3
"""Visor local del corpus. Solo requiere Python 3 con SQLite FTS5."""
import argparse
import csv
from contextlib import closing
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / 'pyproject.toml').is_file()) / 'data'
DB = HERE / 'data' / 'corpus.sqlite'
TRAITS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
STATUS = {'ready': False, 'posts': 0, 'phase': 'Preparando el corpus…', 'error': None}
SCHEMA = 1


def sources():
    full = ROOT / 'posts_v2.csv'
    posts = [full] if full.exists() else sorted(ROOT.glob('posts_v2_parte_*.csv'))
    if not posts:
        raise ValueError(f'No se encuentra posts_v2.csv ni sus partes en {ROOT}. Usa --data-dir para indicar la carpeta de los CSV.')
    return posts + [ROOT / 'authors_train.csv', ROOT / 'authors_test.csv']


def fingerprint():
    return json.dumps([SCHEMA, [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sources()]])


def connect():
    c = sqlite3.connect(f'file:{DB}?mode=ro', uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c


def build():
    """Build atomically; changes to source files invalidate the previous index."""
    try:
        signature = fingerprint()
        if DB.exists():
            try:
                with closing(connect()) as c:
                    old = c.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
                    if old and old[0] == signature:
                        STATUS.update(ready=True, phase='Listo', posts=c.execute('SELECT count(*) FROM posts').fetchone()[0])
                        return
            except sqlite3.Error:
                pass
        DB.parent.mkdir(exist_ok=True)
        tmp = DB.with_suffix('.building.sqlite')
        tmp.unlink(missing_ok=True)
        c = sqlite3.connect(tmp)
        c.executescript('''
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE authors(username TEXT PRIMARY KEY, split TEXT, agreeableness REAL, openness REAL,
          conscientiousness REAL, extraversion REAL, neuroticism REAL, posts INTEGER DEFAULT 0,
          words INTEGER DEFAULT 0, chars INTEGER DEFAULT 0);
        CREATE TABLE posts(id INTEGER PRIMARY KEY, username TEXT, body TEXT, words INTEGER, chars INTEGER);
        CREATE VIRTUAL TABLE search USING fts5(body, content='posts', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
        ''')
        for split in ['train', 'test']:
            with open(ROOT / f'authors_{split}.csv', newline='', encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    c.execute('INSERT INTO authors(username,split,agreeableness,openness,conscientiousness,extraversion,neuroticism) VALUES(?,?,?,?,?,?,?)',
                              [r['username'], split] + [float(r[k]) if r[k] else None for k in TRAITS])
        totals = {}
        lengths = [0] * 6
        batch = []
        n = 0
        for path in sources()[:-2]:
            with open(path, newline='', encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    user, body = r['username'], r['body']
                    words, chars = len(body.split()), len(body)
                    n += 1
                    batch.append((n, user, body, words, chars))
                    agg = totals.setdefault(user, [0, 0, 0])
                    agg[0] += 1; agg[1] += words; agg[2] += chars
                    bucket = next((i for i, limit in enumerate([25, 50, 100, 250, 500]) if words < limit), 5)
                    lengths[bucket] += 1
                    if len(batch) == 5000:
                        c.executemany('INSERT INTO posts VALUES(?,?,?,?,?)', batch)
                        batch.clear()
                        STATUS.update(posts=n, phase=f'Leyendo posts: {n:,}…')
        c.executemany('INSERT INTO posts VALUES(?,?,?,?,?)', batch)
        for user, (count, words, chars) in totals.items():
            c.execute("INSERT OR IGNORE INTO authors(username,split) VALUES(?,'unlisted')", (user,))
            c.execute('UPDATE authors SET posts=?, words=?, chars=? WHERE username=?', (count, words, chars, user))
        STATUS.update(posts=n, phase='Creando el índice de búsqueda…')
        c.executescript('CREATE INDEX posts_author ON posts(username); CREATE INDEX posts_words ON posts(words);')
        c.execute("INSERT INTO search(search) VALUES('rebuild')")
        c.execute('INSERT INTO metadata VALUES(?,?)', ('signature', signature))
        c.execute('INSERT INTO metadata VALUES(?,?)', ('lengths', json.dumps(lengths)))
        c.commit()
        c.execute('ANALYZE')
        c.close()
        os.replace(tmp, DB)
        STATUS.update(ready=True, phase='Listo', posts=n)
    except Exception as e:
        STATUS.update(error=str(e), phase='No se pudo preparar el corpus')
        print(f'Error al indexar: {e}', flush=True)


def bounds(p, name, default, low, high):
    try:
        return max(low, min(high, int(p.get(name, default))))
    except (ValueError, TypeError):
        return default


def where(p):
    clauses, args = [], []
    if p.get('saved') == '1':
        ids = [int(v) for v in p.get('ids','').split(',') if v.isdigit()][:500]
        clauses.append('p.id IN ('+','.join('?' for _ in ids)+')' if ids else '0')
        args.extend(ids)
    if p.get('q', '').strip():
        tokens = re.findall(r'\w+', p['q'], re.UNICODE)[:20]
        if tokens:
            clauses.append('p.id IN (SELECT rowid FROM search WHERE search MATCH ?)')
            args.append(' AND '.join('"' + t + '"' for t in tokens))
        else:
            clauses.append('0')
    if p.get('author'):
        clauses.append('p.username=?'); args.append(p['author'])
    if p.get('split') in ['train', 'test', 'unlisted']:
        clauses.append('a.split=?'); args.append(p['split'])
    minimum = bounds(p, 'min_words', 0, 0, 1000000)
    maximum = bounds(p, 'max_words', 1000000, 0, 1000000)
    if minimum:
        clauses.append('p.words>=?'); args.append(minimum)
    if maximum < 1000000:
        clauses.append('p.words<=?'); args.append(maximum)
    trait = p.get('trait')
    if trait in TRAITS:
        clauses.extend([f'a.{trait}>=?', f'a.{trait}<=?'])
        args.extend([bounds(p, 'trait_min', 0, 0, 100), bounds(p, 'trait_max', 100, 0, 100)])
    return (' WHERE ' + ' AND '.join(clauses) if clauses else ''), args


def stats(c):
    a = dict(c.execute('SELECT count(*) authors, sum(posts) posts, sum(words) words, sum(chars) chars FROM authors').fetchone())
    a['splits'] = [dict(r) for r in c.execute('SELECT split, count(*) authors, sum(posts) posts FROM authors GROUP BY split')]
    a['traits'] = {t: dict(c.execute(f'SELECT avg({t}) mean, min({t}) min, max({t}) max, count({t}) count FROM authors').fetchone()) for t in TRAITS}
    a['lengths'] = json.loads(c.execute("SELECT value FROM metadata WHERE key='lengths'").fetchone()[0])
    a['sources'] = [dict(name=p.name, bytes=p.stat().st_size) for p in sources()]
    a['top_authors'] = [dict(r) for r in c.execute('SELECT username,posts,words,split FROM authors ORDER BY posts DESC, username LIMIT 10')]
    return a


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE / 'static'), **kwargs)

    def log_message(self, fmt, *args):
        if args and str(args[0]).startswith('GET /api/status'):
            return
        super().log_message(fmt, *args)

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith('/api/'):
            return super().do_GET()
        p = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == '/api/status':
            return self.send_json(STATUS.copy())
        if not STATUS['ready']:
            return self.send_json(STATUS.copy(), 503)
        try:
            with closing(connect()) as c:
                if url.path == '/api/stats':
                    return self.send_json(stats(c))
                if url.path == '/api/authors':
                    conditions, args = [], []
                    if p.get('q'):
                        conditions.append('instr(lower(username),lower(?))>0'); args.append(p['q'])
                    if p.get('split') in ['train', 'test', 'unlisted']:
                        conditions.append('split=?'); args.append(p['split'])
                    if p.get('trait') in TRAITS:
                        conditions.append(f'{p["trait"]} BETWEEN ? AND ?')
                        args.extend([bounds(p,'trait_min',0,0,100),bounds(p,'trait_max',100,0,100)])
                    w = ' WHERE '+' AND '.join(conditions) if conditions else ''
                    sort = {'posts':'posts DESC, username', 'name':'username COLLATE NOCASE', 'words':'words DESC, username', **{t: f'{t} DESC, username' for t in TRAITS}}.get(p.get('sort'), 'posts DESC, username')
                    limit = bounds(p,'limit',40,1,2000); offset = bounds(p,'offset',0,0,10000000)
                    return self.send_json(dict(total=c.execute('SELECT count(*) FROM authors'+w,args).fetchone()[0],items=[dict(r) for r in c.execute('SELECT * FROM authors'+w+' ORDER BY '+sort+' LIMIT ? OFFSET ?',args+[limit,offset])]))
                if url.path == '/api/author':
                    row = c.execute('SELECT * FROM authors WHERE username=?',(p.get('username',''),)).fetchone()
                    if row is None:
                        return self.send_json({'error':'Autor no encontrado'},404)
                    return self.send_json(dict(row))
                if url.path == '/api/post':
                    row=c.execute('SELECT p.*,a.split FROM posts p JOIN authors a ON a.username=p.username WHERE p.id=?',(bounds(p,'id',0,0,10000000),)).fetchone()
                    return self.send_json(dict(row)) if row else self.send_json({'error':'Post no encontrado'},404)
                if url.path in ['/api/posts','/api/export']:
                    w,args=where(p)
                    sort={'longest':'p.words DESC, p.id', 'shortest':'p.words ASC, p.id', 'original':'p.id'}.get(p.get('sort'),'p.id')
                    base=' FROM posts p JOIN authors a ON a.username=p.username'+w
                    if url.path == '/api/export':
                        # Stream the entire filtered selection, rather than only the visible page.
                        self.send_response(200)
                        self.send_header('Content-Type','text/csv; charset=utf-8')
                        self.send_header('Content-Disposition','attachment; filename="posts_filtrados.csv"')
                        self.end_headers()
                        self.wfile.write(b'\xef\xbb\xbf')
                        buffer=io.StringIO(); writer=csv.writer(buffer)
                        writer.writerow(['id','username','body','words','split']+TRAITS)
                        self.wfile.write(buffer.getvalue().encode('utf-8')); buffer.seek(0); buffer.truncate(0)
                        for row in c.execute('SELECT p.id,p.username,p.body,p.words,a.split,'+','.join('a.'+t for t in TRAITS)+base+' ORDER BY '+sort,args):
                            writer.writerow(list(row))
                            if buffer.tell()>65536:
                                self.wfile.write(buffer.getvalue().encode('utf-8')); buffer.seek(0); buffer.truncate(0)
                        self.wfile.write(buffer.getvalue().encode('utf-8'))
                        return
                    limit=bounds(p,'limit',20,1,100); offset=bounds(p,'offset',0,0,10000000)
                    total=c.execute('SELECT count(*)'+base,args).fetchone()[0]
                    rows=c.execute('SELECT p.*,a.split'+base+' ORDER BY '+sort+' LIMIT ? OFFSET ?',args+[limit,offset])
                    return self.send_json({'total':total,'items':[dict(r) for r in rows]})
                return self.send_json({'error':'Ruta no encontrada'},404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self.send_json({'error':str(e)},500)


def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--index-only',action='store_true')
    parser.add_argument('--data-dir',type=Path,default=ROOT,help='Carpeta de los CSV (por defecto: P5/data).')
    args=parser.parse_args()
    ROOT = args.data_dir.expanduser().resolve()
    if args.index_only:
        build()
        print(json.dumps(STATUS,ensure_ascii=False))
        raise SystemExit(1 if STATUS['error'] else 0)
    try:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    except OSError as e:
        parser.exit(1, f'No se pudo abrir el puerto local {args.port}: {e}\nPrueba otro puerto con --port 8766. Si el entorno está restringido, ejecuta el lanzador desde tu terminal.\n')
    threading.Thread(target=build,daemon=True).start()
    print(f'Visor disponible en http://127.0.0.1:{args.port}',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == '__main__':
    main()
