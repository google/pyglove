# Copyright 2025 The PyGlove Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Python code parser with permission control."""

import ast
import sys
from typing import Optional
import unicodedata

from pyglove.core.coding import errors
from pyglove.core.coding import permissions

# Frame, code, traceback, and generator/coroutine introspection attributes that
# allow escaping restricted builtins without dunder attribute access (e.g.
# `g.gi_frame.f_back.f_builtins['__import__']`).
_DISALLOWED_INTROSPECTION_ATTRS = frozenset({
    'ag_await',
    'ag_code',
    'ag_frame',
    'ag_running',
    'cr_await',
    'cr_code',
    'cr_frame',
    'cr_origin',
    'cr_running',
    'f_back',
    'f_builtins',
    'f_code',
    'f_globals',
    'f_locals',
    'gi_code',
    'gi_frame',
    'gi_running',
    'gi_suspended',
    'gi_yieldfrom',
    'tb_frame',
    'tb_next',
})


class _CodeValidator(ast.NodeVisitor):
  """Python AST node visitor for ensuring code are permitted."""

  def __init__(
      self,
      code: str,
      permission: permissions.CodePermission
  ):
    super().__init__()
    self.code = code
    self.permission = permission

  def _raise_syntax_error(self, node, error_message: str) -> None:
    """Raises a SyntaxError anchored at `node`."""
    if sys.version_info >= (3, 10):
      error = SyntaxError(
          error_message,
          (
              '<generated-code>',
              node.lineno,
              node.col_offset,
              self._code_line(node.lineno),
              node.end_lineno,
              node.end_col_offset,
          ),
      )
    else:
      error = SyntaxError(
          error_message,
          (
              '<generated-code>',
              node.lineno,
              node.col_offset,
              self._code_line(node.lineno),
          ),
      )
      setattr(error, 'end_lineno', node.lineno)
      setattr(error, 'end_col_offset', node.col_offset)
    raise error

  def verify(
      self,
      node,
      flag: permissions.CodePermission,
      node_type,
      error_message: str,
  ) -> None:
    """Verifies if the node type is permitted based on flag."""
    if isinstance(node_type, (tuple, list)):
      node_type = tuple(t for t in node_type if t is not None)
    if isinstance(node, node_type) and not (self.permission & flag):
      self._raise_syntax_error(node, error_message)

  def _code_line(self, lineno):
    return self.code.split('\n')[lineno - 1]

  def _check_name(self, node, name: str) -> None:
    norm_name = unicodedata.normalize('NFKC', name)
    if (
        norm_name.startswith('__')
        or norm_name in _DISALLOWED_INTROSPECTION_ATTRS
    ):
      self._raise_syntax_error(node, f'Name {name!r} is not allowed.')

  def _check_attribute(self, node, attr: str) -> None:
    norm_attr = unicodedata.normalize('NFKC', attr)
    if norm_attr.startswith('__'):
      self._raise_syntax_error(
          node,
          f"Accessing attributes starting with '__' ({attr!r}) is not allowed.",
      )
    if norm_attr in _DISALLOWED_INTROSPECTION_ATTRS:
      self._raise_syntax_error(
          node,
          f'Accessing attribute {attr!r} is not allowed.',
      )

  def generic_visit(self, node):
    self.verify(
        node,
        permissions.CodePermission.ASSIGN,
        (
            ast.Assign,
            ast.AugAssign,
            ast.AnnAssign,
            ast.Delete,
            ast.Global,
            ast.Nonlocal,
            getattr(ast, 'NamedExpr', None),
            getattr(ast, 'TypeAlias', None),
        ),
        'Assignment is not allowed.',
    )

    # Note: `ast.IfExp` (ternary expression) and comprehensions (`ListComp`,
    # `SetComp`, `DictComp`, `GeneratorExp`) are intentionally not gated by
    # `CONDITION` / `LOOP` so pure value-building expressions remain allowed
    # under `CodePermission.BASIC` (relied on by callers such as Langfun's
    # AST value evaluator).
    self.verify(
        node,
        permissions.CodePermission.CONDITION,
        # Match is not supported until Python 3.10.
        (ast.If, getattr(ast, 'Match', None)),
        'Condition is not allowed.',
    )

    self.verify(
        node,
        permissions.CodePermission.LOOP,
        (ast.For, ast.While, ast.AsyncFor, ast.AsyncWith),
        'Loop is not allowed.',
    )

    self.verify(
        node,
        permissions.CodePermission.LOOP,
        ast.With,
        'With is not allowed.',
    )

    self.verify(
        node,
        permissions.CodePermission.EXCEPTION,
        (ast.Try, getattr(ast, 'TryStar', None), ast.Raise, ast.Assert),
        'Exception is not allowed.',
    )

    self.verify(
        node,
        permissions.CodePermission.CALL,
        ast.Call,
        'Call is not allowed.',
    )
    self.verify(
        node,
        permissions.CodePermission.CLASS_DEFINITION,
        ast.ClassDef,
        'Class definition is not allowed.',
    )

    self.verify(
        node,
        permissions.CodePermission.FUNCTION_DEFINITION,
        (
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.Lambda,
            ast.Return,
            ast.Yield,
            ast.YieldFrom,
        ),
        'Function definition is not allowed.',
    )

    self.verify(
        node,
        permissions.CodePermission.IMPORT,
        (ast.Import, ast.ImportFrom),
        '`import` is not allowed.',
    )

    # When `IMPORT` is not granted, block dunder names (e.g. `__import__`,
    # `__builtins__`), dunder attribute access (e.g. `.__class__`,
    # `.__subclasses__`, `.__globals__`), and frame/generator/traceback
    # introspection attributes (e.g. `gi_frame`, `f_builtins`) to prevent
    # trivial AST permission bypasses. Note that AST filtering over CPython
    # `exec()` is not a complete security boundary for untrusted code; see
    # `execution.evaluate`.
    if not (self.permission & permissions.CodePermission.IMPORT):
      if isinstance(node, ast.Name):
        self._check_name(node, node.id)
      if isinstance(node, ast.Attribute):
        self._check_attribute(node, node.attr)
      match_class = getattr(ast, 'MatchClass', None)
      if match_class is not None and isinstance(node, match_class):
        for attr in node.kwd_attrs:
          self._check_attribute(node, attr)
      match_name_nodes = tuple(
          t
          for t in (
              getattr(ast, 'MatchAs', None),
              getattr(ast, 'MatchStar', None),
          )
          if t is not None
      )
      if match_name_nodes and isinstance(node, match_name_nodes) and node.name:
        self._check_name(node, node.name)
      match_mapping = getattr(ast, 'MatchMapping', None)
      if (
          match_mapping is not None
          and isinstance(node, match_mapping)
          and node.rest
      ):
        self._check_name(node, node.rest)

    super().generic_visit(node)


def parse(
    code: str,
    permission: Optional[permissions.CodePermission] = None,
) -> ast.AST:
  try:
    parsed_code = ast.parse(code, mode='exec')
    if permission is not None:
      _CodeValidator(code, permission).visit(parsed_code)
  except SyntaxError as e:
    raise errors.CodeError(code, e) from e
  return parsed_code
