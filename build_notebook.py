import json
from pathlib import Path

code = Path('audit.py').read_text(encoding='utf-8').split("if __name__")[0]
cells = [
    ('markdown', '# Project 12 · Veri kontrolü\nDrive’ım altında DIP_Dataset kısayolu oluşturun. Kişisel veriler içeren çıktıları GitHub’a göndermeyin.'),
    ('code', 'from google.colab import drive\ndrive.mount("/content/drive")\n!ffprobe -version | head -1'),
    ('code', code),
    ('code', 'root = Path("/content/drive/MyDrive/DIP_Dataset")\nprobe.cache_clear()\ncount = audit(root, Path("reports"))'),
    ('code', 'import pandas as pd\ndisplay(pd.read_csv("reports/pairs.csv"))'),
    ('code', 'from google.colab import files\nfor name in ["pairs","inventory"]:\n    files.download(f"reports/{name}.csv")')
]
nb = dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':dict(name='python3',display_name='Python 3')},cells=[])
for i,(kind,src) in enumerate(cells):
    c = dict(cell_type=kind,id=f'audit-{i}',source=src.splitlines(True),metadata={})
    if kind=='code':
        c.update(outputs=[],execution_count=None)
    nb['cells'].append(c)
Path('01_audit.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf-8')
