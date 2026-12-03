"""Execute a percent-format notebook script (cells separated by '# %%') and save it as .ipynb with outputs.

Works like a Jupyter / Colab kernel: all cells run in one shared Python namespace, in order. For each cell the
printed text, objects passed to display(), the value of the last expression and every matplotlib figure
(plt.show() or left open at the end of the cell) are stored as the cell's outputs. Execution stops at the
first error, which is stored in the notebook like in Colab.

Usage: python nbrunner.py appendix_notebook.py ../Appendix_Code_and_Outputs.ipynb
"""
import ast, base64, contextlib, io, json, sys, time, traceback, uuid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC, DST = sys.argv[1], sys.argv[2]


def lines(s):
    L = s.split('\n'); return [l + '\n' for l in L[:-1]] + ([L[-1]] if L[-1] else [])


# ------------------------------------------------------------------ parse '# %%' cells
cells_src = []
cur_type, cur = None, []
for line in open(SRC, encoding='utf8').read().replace('\r\n', '\n').split('\n'):
    if line.startswith('# %%'):
        if cur_type is not None:
            cells_src.append((cur_type, cur))
        cur_type, cur = ('markdown' if '[markdown]' in line else 'code'), []
    elif cur_type is not None:
        cur.append(line[2:] if cur_type == 'markdown' and line.startswith('# ') else ('' if cur_type == 'markdown' and line == '#' else line))
if cur_type is not None:
    cells_src.append((cur_type, cur))


def clean(L):
    while L and not L[0].strip(): L = L[1:]
    while L and not L[-1].strip(): L = L[:-1]
    return '\n'.join(L)


# ------------------------------------------------------------------ output capture
class Capture:
    def __init__(self): self.outputs, self.buf, self.ebuf = [], io.StringIO(), io.StringIO()

    def flush(self):
        for name, b in [('stdout', self.buf), ('stderr', self.ebuf)]:
            t = b.getvalue()
            if t:
                self.outputs.append(dict(output_type='stream', name=name, text=lines(t)))
                b.seek(0); b.truncate()

    def figures(self):
        for num in plt.get_fignums():
            fig = plt.figure(num); bio = io.BytesIO()
            fig.savefig(bio, format='png', dpi=90, bbox_inches='tight')
            self.flush()
            self.outputs.append(dict(output_type='display_data', metadata={},
                                     data={'image/png': base64.b64encode(bio.getvalue()).decode(),
                                           'text/plain': [f'<Figure size {int(fig.get_figwidth()*100)}x{int(fig.get_figheight()*100)} with {len(fig.axes)} Axes>']}))
        plt.close('all')

    def rich(self, obj, kind='display_data', count=None):
        self.flush()
        data = {'text/plain': lines(repr(obj))}
        if hasattr(obj, 'to_html'):                       # pandas DataFrame / Series
            try:
                data['text/html'] = lines(obj.to_html() if hasattr(obj, 'columns') else obj.to_frame().to_html())
                data['text/plain'] = lines(obj.to_string())
            except Exception:
                pass
        out = dict(output_type=kind, metadata={}, data=data)
        if kind == 'execute_result':
            out['execution_count'] = count
        self.outputs.append(out)


cap = None
def display(*objs):
    for o in objs:
        cap.rich(o)


plt.show = lambda *a, **k: cap.figures()
ns = {'__name__': '__main__', 'display': display}
nb_cells = []


def save():
    nb = dict(nbformat=4, nbformat_minor=5, cells=nb_cells,
              metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                            language_info=dict(name='python', version=sys.version.split()[0]), colab=dict(provenance=[])))
    json.dump(nb, open(DST, 'w', encoding='utf8'), ensure_ascii=False, indent=1)


count = 0; t_all = time.time()
for ctype, L in cells_src:
    text = clean(L)
    if not text:
        continue
    if ctype == 'markdown':
        nb_cells.append(dict(cell_type='markdown', id=uuid.uuid4().hex[:8], metadata={}, source=lines(text))); continue
    count += 1; cap = Capture(); t = time.time(); err = None
    cell = dict(cell_type='code', id=uuid.uuid4().hex[:8], metadata={}, execution_count=count, outputs=cap.outputs, source=lines(text))
    nb_cells.append(cell)
    try:
        tree = ast.parse(text)
        last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        body = ast.Module(body=tree.body[:-1] if last else tree.body, type_ignores=[])
        with contextlib.redirect_stdout(cap.buf), contextlib.redirect_stderr(cap.ebuf):
            exec(compile(body, f'<cell {count}>', 'exec'), ns)
            val = eval(compile(ast.Expression(last.value), f'<cell {count}>', 'eval'), ns) if last else None
        if val is not None and not (hasattr(val, '__module__') and 'matplotlib' in str(type(val))):
            cap.rich(val, 'execute_result', count)
        cap.figures(); cap.flush()
    except Exception as e:
        cap.flush()
        tb = traceback.format_exception(type(e), e, e.__traceback__)
        cap.outputs.append(dict(output_type='error', ename=type(e).__name__, evalue=str(e), traceback=[l.rstrip('\n') for l in tb]))
        err = e
    cell['metadata']['execution_time_s'] = round(time.time() - t, 1)
    save()
    print(f'cell {count:3d}  {time.time() - t:7.1f}s  {text.splitlines()[0][:70]}', flush=True)
    if err:
        print('STOPPED at cell', count, '->', repr(err)); sys.exit(1)
print(f'notebook written: {DST}  ({count} code cells, {time.time() - t_all:.0f}s)')
