import ast
import nbformat
from types import ModuleType


def load_notebook_functions(path: str) -> ModuleType:
    """Load only imports and function/class definitions from a Jupyter notebook.

    Uses the AST to extract only `import`, `from ... import`, `def`, and `class`
    statements from each code cell. All imperative code (dataset downloads,
    training loops, plots, print statements) is ignored - so tests run in
    milliseconds regardless of how heavy the notebook is.

    Why ModuleType?
    - It creates a clean namespace so we can access student's functions as attributes,
      e.g. `hw.create_model`.
    """

    with open(path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    mod = ModuleType("lab")

    _KEEP = (
        ast.Import,
        ast.ImportFrom,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
    )

    for cell in nb.cells:
        if cell.cell_type != 'code' or not cell.source.strip():
            continue
        try:
            tree = ast.parse(cell.source)
        except SyntaxError:
            continue
        tree.body = [node for node in tree.body if isinstance(node, _KEEP)]
        if not tree.body:
            continue
        ast.fix_missing_locations(tree)
        try:
            exec(compile(tree, path, 'exec'), mod.__dict__)
        except Exception:
            continue

    return mod
