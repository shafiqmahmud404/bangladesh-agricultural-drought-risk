"""Step 12 - Convert the executed notebook into a Word appendix (code, outputs and figures).

Usage: python 12_notebook_to_docx.py ../Appendix_Code_and_Outputs.ipynb ../Appendix_Code_and_Outputs.docx
"""
import base64, io, json, re, sys
import docx
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC, DST = sys.argv[1], sys.argv[2]
nb = json.load(open(SRC, encoding='utf8'))
doc = docx.Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.0); sec.top_margin = sec.bottom_margin = Cm(2.0)
doc.styles['Normal'].font.name = 'Times New Roman'; doc.styles['Normal'].font.size = Pt(11)


def shade(par, color):
    pPr = par._p.get_or_add_pPr(); shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear'); shd.set(qn('w:color'), 'auto'); shd.set(qn('w:fill'), color); pPr.append(shd)


def mono(text, size, color=None, fill=None, label=None):
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(2); par.paragraph_format.space_after = Pt(4); par.paragraph_format.line_spacing = 1.0
    if label:
        r = par.add_run(label + '\n'); r.font.size = Pt(7); r.font.color.rgb = RGBColor(0x80, 0x80, 0x80); r.font.name = 'Consolas'
    r = par.add_run(text.rstrip('\n'))
    r.font.name = 'Consolas'; r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Consolas'); r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    if fill:
        shade(par, fill)
    return par


def inline(par, text):
    """Very small markdown: **bold**, *italic*, `code`."""
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)', text):
        if part.startswith('**'):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith('`'):
            r = par.add_run(part[1:-1]); r.font.name = 'Consolas'; r.font.size = Pt(10)
        elif part.startswith('*') and part.endswith('*') and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        elif part:
            par.add_run(part)


def html_table(html):
    """Render a pandas HTML table as a Word table (small font). Returns False if it is too wide."""
    import pandas as pd
    try:
        df = pd.read_html(io.StringIO(html))[0]
    except Exception:
        return False
    if df.shape[1] > 12 or df.shape[0] > 60:
        return False
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [' '.join(str(x) for x in c if 'Unnamed' not in str(x)).strip() for c in df.columns]
    df.columns = ['' if 'Unnamed' in str(c) else str(c) for c in df.columns]
    t = doc.add_table(rows=df.shape[0] + 1, cols=df.shape[1]); t.style = 'Table Grid'
    for j, c in enumerate(df.columns):
        t.cell(0, j).text = c
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.iat[i, j]
            t.cell(i + 1, j).text = '' if (isinstance(v, float) and v != v) else (f'{v:.3f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v))
    for row in t.rows:
        for cell in row.cells:
            for p_ in cell.paragraphs:
                p_.paragraph_format.space_after = Pt(0)
                for r in p_.runs:
                    r.font.size = Pt(7.5)
    for c in t.rows[0].cells:
        for r in c.paragraphs[0].runs:
            r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return True


def markdown(src):
    lines = src.split('\n'); i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('#'):
            level = len(l) - len(l.lstrip('#'))
            doc.add_heading(l.lstrip('#').strip(), level=min(level, 3))
        elif l.startswith('|'):                                   # markdown table
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                cells = [c.strip() for c in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', c) for c in cells):
                    rows.append(cells)
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'
            for r_, row in enumerate(rows):
                for c_, val in enumerate(row):
                    cell = t.cell(r_, c_); cell.text = ''
                    inline(cell.paragraphs[0], val)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(9); run.bold = run.bold or r_ == 0
            continue
        elif l.strip() == '---':
            pass
        elif l.strip():                                            # join the lines of one paragraph
            para = [l.strip()]
            while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith(('#', '|', '---')):
                i += 1; para.append(lines[i].strip())
            par = doc.add_paragraph(); inline(par, ' '.join(para))
        i += 1


title = doc.add_heading('Appendix: Python code and outputs', 0)
n = 0
for cell in nb['cells']:
    src = ''.join(cell['source'])
    if cell['cell_type'] == 'markdown':
        if src.startswith('# Appendix'):                          # title cell: skip its heading line
            src = src.split('\n', 1)[1] if '\n' in src else ''
        markdown(src); continue
    n += 1
    mono(src, 8, fill='F2F2F2', label=f'In [{cell.get("execution_count") or " "}]:')
    for out in cell.get('outputs', []):
        if out['output_type'] == 'stream':
            text = ''.join(out['text'])
            L = text.split('\n')
            if len(L) > 80:                                      # keep long logs readable
                text = '\n'.join(L[:40] + [f'... ({len(L) - 70} lines omitted) ...'] + L[-30:])
            mono(text, 7.5, color=RGBColor(0xA0, 0x10, 0x10) if out['name'] == 'stderr' else None)
        elif out['output_type'] in ('display_data', 'execute_result'):
            data = out['data']
            if 'image/png' in data:
                par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.add_run().add_picture(io.BytesIO(base64.b64decode(data['image/png'])), width=Cm(16))
            elif 'text/html' in data and html_table(''.join(data['text/html'])):
                pass
            elif 'text/plain' in data:
                mono(''.join(data['text/plain']), 7.5)
        elif out['output_type'] == 'error':
            mono('\n'.join(out['traceback']), 7.5, color=RGBColor(0xC0, 0, 0))
doc.save(DST)
print('written', DST, '|', n, 'code cells')
