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
import inspect
import sys
import unittest
from pyglove.core.coding import errors
from pyglove.core.coding import parsing
from pyglove.core.coding import permissions


class ParsePythonCodeTest(unittest.TestCase):

  def test_no_permission_check(self):
    ast = parsing.parse(inspect.cleandoc("""
        if x > 0:
          print(x)
        """))
    self.assertIsNotNone(ast)

  def assert_allowed(self, code: str, permission: permissions.CodePermission):
    ast = parsing.parse(inspect.cleandoc(code), permission)
    self.assertIsNotNone(ast)

  def assert_not_allowed(
      self, code: str, permission: permissions.CodePermission
  ):
    with self.assertRaisesRegex(errors.CodeError, '.* is not allowed'):
      parsing.parse(inspect.cleandoc(code), permission)

  def test_parse_with_allowed_code(self):
    self.assert_allowed(
        """
        x = 1
        """,
        permissions.CodePermission.ASSIGN,
    )
    self.assert_allowed(
        """
        if x > 0:
          pass
        """,
        permissions.CodePermission.CONDITION,
    )
    self.assert_allowed(
        """
        for i in [1, 2, 3]:
          pass
        """,
        permissions.CodePermission.LOOP,
    )
    self.assert_allowed(
        """
        foo(x=1, y=bar(2))
        """,
        permissions.CodePermission.CALL,
    )
    self.assert_allowed(
        """
        assert x > 1
        """,
        permissions.CodePermission.EXCEPTION,
    )
    self.assert_allowed(
        """
        class A:
          pass
        """,
        permissions.CodePermission.CLASS_DEFINITION,
    )
    self.assert_allowed(
        """
        def foo(x, y):
          return x + y
        """,
        permissions.CodePermission.FUNCTION_DEFINITION,
    )
    self.assert_allowed(
        """
        import re
        """,
        permissions.CodePermission.IMPORT,
    )

  def test_parse_with_not_allowed_code(self):
    self.assert_not_allowed(
        """
        x = 1
        """,
        permissions.CodePermission.CONDITION,
    )
    self.assert_not_allowed(
        """
        if x > 0:
          pass
        """,
        permissions.CodePermission.BASIC,
    )
    self.assert_not_allowed(
        """
        for i in range(5):
          pass
        """,
        permissions.CodePermission.BASIC,
    )
    self.assert_not_allowed(
        """
        assert x > 1
        """,
        permissions.CodePermission.BASIC,
    )
    self.assert_not_allowed(
        """
        class A:
          pass
        """,
        permissions.CodePermission.BASIC,
    )
    self.assert_not_allowed(
        """
        def foo(x, y):
          return x + y
        """,
        permissions.CodePermission.BASIC,
    )
    self.assert_not_allowed(
        """
        import re
        """,
        permissions.CodePermission.BASIC,
    )
    self.assert_not_allowed(
        """
        range(5)
        """,
        permissions.CodePermission.ASSIGN,
    )
    self.assert_not_allowed(
        """
        x += 1
        """,
        permissions.CodePermission.CALL,
    )
    self.assert_not_allowed(
        """
        x: int = 1
        """,
        permissions.CodePermission.CALL,
    )
    self.assert_not_allowed(
        """
        (x := 1)
        """,
        permissions.CodePermission.CALL,
    )
    self.assert_not_allowed(
        """
        del x
        """,
        permissions.CodePermission.CALL,
    )
    self.assert_not_allowed(
        """
        global x
        """,
        permissions.CodePermission.CALL,
    )
    self.assert_not_allowed(
        """
        with ctx():
          pass
        """,
        permissions.CodePermission.BASIC,
    )

  def test_parse_blocks_dunder_escapes_without_import_permission(self):
    for code in [
        "__import__('os').system('id')",
        '__builtins__',
        '().__class__.__base__.__subclasses__()',
        (
            '[c for c in ().__class__.__base__.__subclasses__()'
            " if c.__name__ == 'BuiltinImporter']"
        ),
        'x.__globals__',
        (
            "g = (g.gi_frame.f_back.f_back.f_builtins['__import__']('os').name"
            ' for _ in [1])\nlist(g)'
        ),
        'e.tb_frame.f_globals',
        'c.cr_frame.f_locals',
        'a.ag_frame.f_code',
    ]:
      with self.subTest(code=code):
        self.assert_not_allowed(code, permissions.CodePermission.BASIC)
        self.assert_allowed(code, permissions.CodePermission.ALL)

  def test_parse_empty_permission_blocks_gated_nodes(self):
    empty = permissions.CodePermission(0)
    self.assert_allowed('1 + 2', empty)
    self.assert_not_allowed('x = 1', empty)
    self.assert_not_allowed('del x', empty)
    self.assert_not_allowed('foo()', empty)
    self.assert_not_allowed('import os', empty)
    self.assert_not_allowed('__builtins__', empty)

  def test_parse_allows_value_expressions_under_basic(self):
    self.assert_allowed(
        """
        x: int = 1
        y = [i * 2 for i in range(3)]
        z = 'a' if x > 0 else 'b'
        """,
        permissions.CodePermission.BASIC,
    )

  def test_parse_blocks_match_pattern_escapes_without_import_permission(self):
    if sys.version_info < (3, 10):
      self.skipTest('Structural pattern matching requires Python 3.10+.')
    perm = (
        permissions.CodePermission.BASIC | permissions.CodePermission.CONDITION
    )
    self.assert_allowed(
        """
        match x:
          case object(foo=v):
            pass
        """,
        perm,
    )
    for code in [
        """
        match x:
          case object(__class__=c):
            pass
        """,
        """
        match fn:
          case object(__globals__=g):
            pass
        """,
        """
        match g:
          case object(gi_frame=fr):
            pass
        """,
        """
        match g:
          case object(\uff47i_frame=fr):
            pass
        """,
        """
        match x:
          case __builtins__:
            pass
        """,
        """
        match x:
          case [*__builtins__]:
            pass
        """,
        """
        match x:
          case {'a': 1, **__builtins__}:
            pass
        """,
    ]:
      with self.subTest(code=code):
        self.assert_not_allowed(code, perm)
        self.assert_allowed(code, permissions.CodePermission.ALL)

  def test_parse_gates_type_alias_under_assign(self):
    if sys.version_info < (3, 12):
      self.skipTest('TypeAlias statement requires Python 3.12+.')
    self.assert_not_allowed('type Alias = int', permissions.CodePermission(0))
    self.assert_not_allowed('type Alias = int', permissions.CodePermission.CALL)
    self.assert_not_allowed(
        'type Alias = int', permissions.CodePermission.CONDITION
    )
    self.assert_allowed('type Alias = int', permissions.CodePermission.ASSIGN)
    self.assert_allowed('type Alias = int', permissions.CodePermission.BASIC)
    self.assert_not_allowed(
        'type __builtins__ = int', permissions.CodePermission.BASIC
    )
    self.assert_allowed(
        'type __builtins__ = int', permissions.CodePermission.ALL
    )


if __name__ == '__main__':
  unittest.main()
