"""Step 8a - Drought-vulnerable upazilas (Annexure A, Table A-1) from
CDMP II (2013) Vulnerability to Climate Induced Drought: Scenario and Impacts. Comprehensive Disaster
Management Programme, Ministry of Disaster Management and Relief, Dhaka (study by CEGIS); downloaded from UNDP Bangladesh.
Seasonal drought-prone upazilas were identified from BARC drought maps and ranked by severity for Rabi,
Kharif-I and Kharif-II (rank 1 = most severe).

The PDF uses a re-encoded font; characters are mapped back to plain text and table cells are assigned to
columns by their x position. Output: outputs_v3/validation/cdmp_drought_hotspots.csv
"""
import re
import pandas as pd, pymupdf
from common import *

PDF = p('outputs_v3', 'validation', 'undp_2013_drought_report.pdf')
pairs = [("ĞŶƚĞƌĨŽƌŶǀŝƌŽŶŵĞŶƚĂůĂŶĚ'ĞŽŐƌĂƉŚŝĐ/ŶĨŽƌŵĂƟŽŶ^ĞƌǀŝĐĞƐ", "enterfornvironmentalandGeographicInformaŧonServices"),
         ("DŝŶŝƐƚƌǇŽĨŝƐĂƐƚĞƌDĂŶĂŐĞŵĞŶƚĂŶĚZĞůŝĞĨ", "MinistryofisasterManagementandRelief"),
         ("ϬϭϮϯϰϱϲϳϴϵ", "0123456789")]
MP = {}
for a, b in pairs:
    MP.update(dict(zip(a, b)))
MP.update({'Ŭ': 'k', 'ǆ': 'x', 'ǌ': 'z', 'Ƌ': 'q', 'ũ': 'j', 'Ͳ': '-', 'ī': 'ff', 'Į': 'fi', 'Ō': 'ft', 'Ɵ': 'ti', 'Ƶ': 'u'})
dec = lambda s: ''.join(MP.get(c, c) for c in s).replace('W', 't') if re.search(r'[A-Za-z]W', s) else ''.join(MP.get(c, c) for c in s)

doc = pymupdf.open(PDF)
start = next(i for i, pg in enumerate(doc) if 'Table A-1' in pg.get_text())
rows = []
for i in range(start, len(doc)):
    pg = doc[i]; txt = pg.get_text()
    if i > start and 'ANNEXURE' in txt.replace(' ', '').upper() and 'Table A' not in txt:
        break
    words = pg.get_text('words')                 # x0, y0, x1, y1, word, block, line, wordno
    hdr = {w[4]: (w[0] + w[2]) / 2 for w in words if w[4] in ('Rabi', 'Kharif-I', 'Kharif-II', 'Combined')}
    if i == start:
        H = hdr
        cls_x = min((w[0] + w[2]) / 2 for w in words if w[4] in ('SeveriWy', 'Severity') and (w[0] + w[2]) / 2 > H['Combined'])
        sev_x = max((w[0] + w[2]) / 2 for w in words if w[4] in ('SeveriWy', 'Severity'))
    centers = dict(rabi=H['Rabi'], k1=H['Kharif-I'], k2=H['Kharif-II'], comb=H['Combined'], sevrank=sev_x)
    lines = {}
    for w in words:
        lines.setdefault(round(w[1] / 3), []).append(w)
    for _, ws in sorted(lines.items()):
        ws = sorted(ws, key=lambda w: w[0])
        nums = [(float((w[0] + w[2]) / 2), w[4]) for w in ws if re.fullmatch(r'\d+', w[4])]
        text = [w for w in ws if not re.fullmatch(r'\d+', w[4])]
        if len(nums) < 2 or not text:
            continue
        # district = first word, upazila = words before the first number, class = words after numbers
        first_num_x = nums[0][0]
        name_words = [dec(w[4]) for w in text if (w[0] + w[2]) / 2 < H['Rabi'] - 25]
        cls_words = [dec(w[4]) for w in text if (w[0] + w[2]) / 2 > H['Combined'] + 15]
        if len(name_words) < 2:
            continue
        rec = dict(district=name_words[0], upazila=' '.join(name_words[1:]), severity_class=' '.join(cls_words))
        for x, v in nums:
            key = min(centers, key=lambda k: abs(centers[k] - x))
            rec[key] = int(v)
        rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(p('outputs_v3', 'validation', 'cdmp_drought_hotspots.csv'), index=False)
print(len(df), 'upazilas'); print(df.head(25).to_string()); print(df.severity_class.value_counts())
print(df[['rabi', 'k1', 'k2']].notna().sum())
