"""Execute training notebook, log to file."""
import sys
import traceback

LOG = "notebook_train_run.log"

with open(LOG, 'w', encoding='utf-8') as log:
    def p(msg):
        log.write(msg + "\n")
        log.flush()
    
    p("=" * 60)
    p("TRAINING NOTEBOOK RUNNER")
    p("=" * 60)
    
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor
    p("Imports OK")

    nb_path = "03_train.ipynb"
    p(f"\nExecuting: {nb_path}")
    
    try:
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)
        
        p(f"  Loaded {len(nb.cells)} cells")
        
        # Allow long timeout for training (4 hours max)
        ep = ExecutePreprocessor(timeout=14400, kernel_name='python3')
        ep.preprocess(nb, {'metadata': {'path': '.'}})
        
        with open(nb_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        
        # Print outputs
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == 'code' and cell.outputs:
                for output in cell.outputs:
                    text = ""
                    if hasattr(output, 'text'):
                        text = output.text
                    elif 'data' in output and 'text/plain' in output.get('data', {}):
                        text = output['data']['text/plain']
                    elif 'ename' in output:
                        text = f"ERROR: {output['ename']}: {output.get('evalue', '')}"
                    if text:
                        for line in text.strip().split('\n')[:10]:
                            p(f"  [Cell {i}] {line[:300]}")
        
        p(f"SUCCESS: {nb_path}")
        
    except Exception as e:
        p(f"FAILED: {nb_path}")
        p(traceback.format_exc()[:3000])

    p("\nDONE!")
