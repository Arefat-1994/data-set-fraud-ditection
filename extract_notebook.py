import json

# Load notebook
with open('fraud-detection-lightgbm-xgboost.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Extract code cells
code_cells = []
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        if source.strip():
            code_cells.append((i, source))

print(f"Total code cells: {len(code_cells)}")
print("\nFirst 10 code cells:")
for idx, (i, code) in enumerate(code_cells[:10]):
    print(f"\n--- Cell {i} ---")
    print(code[:400] + "..." if len(code) > 400 else code)
