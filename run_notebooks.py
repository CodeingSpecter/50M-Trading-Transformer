"""Execute notebooks sequentially, log to file."""
import sys
import traceback

LOG = "notebook_run.log"

with open(LOG, 'w', encoding='utf-8') as log:
    def p(msg):
        log.write(msg + "\n")
        log.flush()
    
    p("=" * 60)
    p("NOTEBOOK RUNNER")
    p("=" * 60)
    
    try:
        import nbformat
        from nbconvert.preprocessors import ExecutePreprocessor
        p("Imports OK")
    except ImportError as e:
        p(f"Import error: {e}")
        sys.exit(1)

    notebooks = [
        "01_model.ipynb",
        "02_dataset.ipynb",
    ]

    for nb_path in notebooks:
        p(f"\n--- Executing: {nb_path} ---")
        
        try:
            with open(nb_path, 'r', encoding='utf-8') as f:
                nb = nbformat.read(f, as_version=4)
            
            p(f"  Loaded {len(nb.cells)} cells")
            
            ep = ExecutePreprocessor(timeout=300, kernel_name='python3')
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
                            for line in text.strip().split('\n')[:5]:
                                p(f"  [Cell {i}] {line[:200]}")
            
            p(f"  SUCCESS: {nb_path}")
            
        except Exception as e:
            p(f"  FAILED: {nb_path}")
            p(traceback.format_exc()[:2000])

    p("\nALL DONE!")
