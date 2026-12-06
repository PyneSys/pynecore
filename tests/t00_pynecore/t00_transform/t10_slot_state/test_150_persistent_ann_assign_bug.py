"""Regression: Persistent references in annotated assignments and attribute/subscript targets"""

import ast

from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.slot_layout import ModuleLayout


def _find_main(tree: ast.Module) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    raise AssertionError("main function not found")


def _is_state_ref(node: ast.expr | None, slot: int) -> bool:
    """Check that a node is a ``__state__[slot]`` reference."""
    return (isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name) and node.value.id == "__state__"
            and isinstance(node.slice, ast.Constant) and node.slice.value == slot)


def __test_persistent_variable_in_annotated_assignment__():
    """Test that persistent variables are transformed in type-annotated assignments"""
    test_code = '''
from pynecore.types import Persistent

def main():
    length_2: Persistent[int] = 10
    alpha: float = length_2  # This should transform length_2
    beta = length_2  # This should also transform
    gamma: int = length_2 + 5  # Complex expression should also work
    return alpha + beta + gamma
'''
    main_func = _find_main(PersistentTransformer(ModuleLayout()).visit(ast.parse(test_code)))

    # Find alpha assignment
    alpha_assign = None
    for stmt in main_func.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "alpha":
            alpha_assign = stmt
            break

    assert alpha_assign is not None, "alpha assignment not found"
    assert _is_state_ref(alpha_assign.value, 0), "alpha value should be a __state__[0] reference"

    # Find beta assignment
    beta_assign = None
    for stmt in main_func.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and \
                stmt.targets[0].id == "beta":  # noqa
            beta_assign = stmt
            break

    assert beta_assign is not None, "beta assignment not found"
    assert _is_state_ref(beta_assign.value, 0), "beta value should be a __state__[0] reference"

    # Find gamma assignment (complex expression)
    gamma_assign = None
    for stmt in main_func.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "gamma":
            gamma_assign = stmt
            break

    assert gamma_assign is not None, "gamma assignment not found"
    assert isinstance(gamma_assign.value, ast.BinOp), "gamma value should be a BinOp node"
    assert _is_state_ref(gamma_assign.value.left, 0), \
        "gamma left operand should be a __state__[0] reference"


def __test_non_persistent_annotated_assignment__():
    """Test that non-persistent variables in annotated assignments are not transformed"""
    test_code = '''
def main():
    normal_var = 10
    alpha: float = normal_var  # This should NOT be transformed
    return alpha
'''
    main_func = _find_main(PersistentTransformer(ModuleLayout()).visit(ast.parse(test_code)))

    # Find alpha assignment
    alpha_assign = None
    for stmt in main_func.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "alpha":
            alpha_assign = stmt
            break

    assert alpha_assign is not None, "alpha assignment not found"
    assert isinstance(alpha_assign.value, ast.Name), "alpha value should be a Name node"
    assert alpha_assign.value.id == "normal_var", f"alpha value should be 'normal_var', got {alpha_assign.value.id}"


def __test_persistent_attribute_assignment_target__():
    """Persistent base in an attribute assignment target is rewritten to its state slot.

    ``persistent_udt.field = ...`` previously had only its value visited, leaving the base
    name un-transformed in the target. At runtime the bare name was no longer defined (the
    declaration had been removed) and raised ``NameError``. The transformer must visit
    the assignment targets too, so the base of an attribute or subscript target is rewritten.
    """
    test_code = '''
from pynecore.types import Persistent

def main():
    state: Persistent[Foo] = Foo()
    state.value = 5
    state.items[0] = 7
'''
    main_func = _find_main(PersistentTransformer(ModuleLayout()).visit(ast.parse(test_code)))

    # Non-literal initializer -> lazy pattern: slot 0 holds the value, slot 1 the init flag
    attr_base: ast.expr | None = None
    subscript_base: ast.expr | None = None
    for stmt in ast.walk(main_func):
        if not isinstance(stmt, ast.Assign):
            continue
        target = stmt.targets[0]
        if isinstance(target, ast.Attribute) and target.attr == "value":
            attr_base = target.value  # base of `state.value = 5`
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute):
            subscript_base = target.value.value  # base of `state.items[0] = 7`

    assert _is_state_ref(attr_base, 0), "attribute target base should be a __state__[0] reference"
    assert _is_state_ref(subscript_base, 0), \
        "subscript target base should be a __state__[0] reference"


def __test_non_persistent_attribute_target_unchanged__():
    """A non-persistent attribute assignment target keeps its original base name."""
    test_code = '''
def main():
    state = Foo()
    state.value = 5
'''
    main_func = _find_main(PersistentTransformer(ModuleLayout()).visit(ast.parse(test_code)))

    attr_base: ast.expr | None = None
    for stmt in ast.walk(main_func):
        if not isinstance(stmt, ast.Assign):
            continue
        target = stmt.targets[0]
        if isinstance(target, ast.Attribute):
            attr_base = target.value

    assert isinstance(attr_base, ast.Name), "attribute target base is not a plain name"
    assert attr_base.id == "state", \
        f"non-persistent target base should stay 'state', got {attr_base.id}"
