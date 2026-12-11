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
import dataclasses
import inspect
import time
import unittest
from pyglove.core.coding import errors
from pyglove.core.coding import execution
from pyglove.core.coding import permissions


class EvaluateTest(unittest.TestCase):

  def test_with_context(self):
    with execution.context(x=1, y=0):
      with execution.context(x=2, z=2):
        self.assertEqual(
            execution.evaluate(
                inspect.cleandoc(
                    """
                    p = x + y + z
                    """
                ),
                # Override value from the context.
                global_vars=dict(z=3),
                outputs_intermediate=True,
            ),
            dict(p=2 + 0 + 3, __result__=2 + 0 + 3, __stdout__=''),
        )

  def test_basics(self):
    self.assertEqual(
        execution.evaluate(
            inspect.cleandoc(
                """
                x = 1
                y = x + 1
                print(y)
                z = x + y
                """
            ),
            outputs_intermediate=True,
        ),
        dict(x=1, y=2, z=3, __result__=3, __stdout__='2\n'),
    )
    self.assertEqual(
        execution.evaluate(
            inspect.cleandoc(
                """
                x = 1
                y = x + 1
                print(y)
                z = x + y
                """
            ),
        ),
        3,
    )
    with self.assertRaisesRegex(errors.CodeError, 'ValueError'):
      execution.evaluate(
          inspect.cleandoc(
              """
              def foo():
                raise ValueError("intentional error")
              foo()
              """
          ),
          permission=permissions.CodePermission.ALL
      )

  def test_class_def(self):
    ret = execution.evaluate(
        inspect.cleandoc(
            """
            @dataclasses.dataclass
            class A:
              x: int
              y: int
              def __call__(self):
                return self.x + self.y
            """
        ),
        permission=permissions.CodePermission.ALL,
        global_vars=dict(dataclasses=dataclasses),
        outputs_intermediate=True,
    )
    self.assertEqual(list(ret.keys()), ['A', '__result__', '__stdout__'])
    self.assertTrue(inspect.isclass(ret['A']))
    self.assertIs(ret['__result__'], ret['A'])
    self.assertEqual(ret['__stdout__'], '')

  def test_function_def(self):
    ret = execution.evaluate(
        inspect.cleandoc(
            """
            def foo(x, y):
              return x + y

            def bar(z):
              return z + foo(z, z)
            """
        ),
        permission=permissions.CodePermission.ALL,
        outputs_intermediate=True,
    )
    self.assertEqual(
        list(ret.keys()), ['foo', 'bar', '__result__', '__stdout__']
    )
    self.assertTrue(inspect.isfunction(ret['foo']))
    self.assertTrue(inspect.isfunction(ret['bar']))
    self.assertIs(ret['__result__'], ret['bar'])

  def test_function_def_and_call(self):
    code = inspect.cleandoc(
        """
        def foo(x, y):
          return x + y

        def bar(z):
          print(f'z is {z}')
          return z + foo(z, z)

        bar(1)
        """
    )
    ret = execution.evaluate(
        code,
        permission=permissions.CodePermission.ALL,
        outputs_intermediate=True,
    )
    self.assertEqual(
        list(ret.keys()), ['foo', 'bar', '__result__', '__stdout__']
    )
    self.assertEqual(ret['__result__'], 3)
    ret = execution.evaluate(
        code,
        permission=permissions.CodePermission.ALL,
        returns_stdout=True,
    )
    self.assertEqual(ret, 'z is 1\n')

  def test_attribute_assignment(self):
    ret = execution.evaluate(
        inspect.cleandoc(
            """
            class A:
              def __init__(self, x):
                self.x = x

            a = A(1)
            a.x = 2
            """
        ),
        permission=permissions.CodePermission.ALL,
        outputs_intermediate=True,
    )
    self.assertEqual(
        list(ret.keys()), ['A', 'a', '__result__', '__stdout__']
    )
    self.assertTrue(inspect.isclass(ret['A']))
    self.assertEqual(ret['__result__'], 2)

  def test_complex(self):
    ret = execution.evaluate(
        inspect.cleandoc(
            """
            @dataclasses.dataclass
            class A:
              x: int
              y: int
              def __call__(self, z):
                return self.x + self.y + z

            def foo(x, y):
              return x + y
            k = A(1, 2)
            k(foo(3, 4))
            """
        ),
        permission=permissions.CodePermission.ALL,
        global_vars=dict(dataclasses=dataclasses),
        outputs_intermediate=True,
    )
    self.assertEqual(
        list(ret.keys()), ['A', 'foo', 'k', '__result__', '__stdout__']
    )
    self.assertTrue(inspect.isclass(ret['A']))
    self.assertTrue(inspect.isfunction(ret['foo']))
    self.assertIsInstance(ret['k'], ret['A'])
    self.assertEqual(ret['__result__'], 10)

  def test_run_with_error(self):
    with self.assertRaisesRegex(
        errors.CodeError, 'NameError: name .* is not defined'
    ):
      execution.evaluate(
          inspect.cleandoc(
              """
              x = 1
              y = x + z
              """
          ),
          permission=permissions.CodePermission.ALL,
      )
    with self.assertRaisesRegex(errors.CodeError, 'ValueError'):
      execution.evaluate(
          'raise ValueError()', permission=permissions.CodePermission.ALL
      )
    with self.assertRaisesRegex(errors.CodeError, 'SystemExit'):
      execution.evaluate(
          'raise SystemExit()', permission=permissions.CodePermission.ALL
      )

  def test_empty_permission_not_treated_as_unrestricted(self):
    empty = permissions.CodePermission(0)
    self.assertEqual(execution.evaluate('1 + 2', permission=empty), 3)
    with self.assertRaisesRegex(errors.CodeError, 'Assignment is not allowed'):
      execution.evaluate('x = 1', permission=empty)
    with self.assertRaisesRegex(errors.CodeError, 'Assignment is not allowed'):
      execution.evaluate('del x', global_vars=dict(x=1), permission=empty)
    with self.assertRaisesRegex(errors.CodeError, 'Call is not allowed'):
      execution.evaluate('print(1)', permission=empty)
    with self.assertRaisesRegex(errors.CodeError, '`import` is not allowed'):
      execution.evaluate('import os', permission=empty)

  def test_restricted_permission_blocks_bypass_vectors(self):
    basic = permissions.CodePermission.BASIC
    for code in [
        "__import__('os').system('echo pwned')",
        "exec('import os')",
        "eval('1 + 1')",
        "compile('1', '', 'eval')",
        "open('/etc/passwd')",
        "getattr((), '__class__')",
        'globals()',
        'locals()',
        'vars()',
        "type('Injected', (), {})",
        "help('os')",
        'license()',
        'copyright()',
        'credits()',
        'exit()',
        'quit()',
        (
            '[c for c in ().__class__.__base__.__subclasses__()'
            " if c.__name__ == 'BuiltinImporter']"
        ),
        (
            "g = (g.gi_frame.f_back.f_back.f_builtins['__import__']('os').name"
            ' for _ in [1])\nlist(g)'
        ),
    ]:
      with self.subTest(code=code):
        with self.assertRaises(errors.CodeError):
          execution.evaluate(code, permission=basic)

  def test_basic_permission_allows_legitimate_code(self):
    res = execution.evaluate(
        inspect.cleandoc("""
            nums = [i * 2 for i in range(4)]
            total = sum(nums)
            label = 'big' if total > 5 else 'small'
            make_pair(label, total)
            """),
        global_vars=dict(make_pair=lambda a, b: (a, b)),
        permission=permissions.CodePermission.BASIC,
    )
    self.assertEqual(res, ('big', 12))

  def test_class_definition_without_import_permission(self):
    cls = execution.evaluate(
        inspect.cleandoc("""
            class A:
              x = 1
            """),
        permission=(
            permissions.CodePermission.CLASS_DEFINITION
            | permissions.CodePermission.ASSIGN
        ),
    )
    self.assertTrue(inspect.isclass(cls))
    self.assertEqual(cls.x, 1)


@dataclasses.dataclass
class Foo:
  x: int
  y: int


class SandboxCallTest(unittest.TestCase):

  def test_basics(self):
    def f(x, y):
      return x + y
    self.assertEqual(execution.sandbox_call(f, 1, y=2), 3)

  def test_complex_type(self):
    def f(x, y):
      return Foo(x, y)

    self.assertEqual(execution.sandbox_call(f, 1, 2), Foo(1, 2))

  def test_timeout(self):
    def f(x):
      time.sleep(x)

    self.assertIsNone(execution.sandbox_call(f, 0, timeout=1))
    with self.assertRaises(TimeoutError):
      execution.sandbox_call(f, 2, timeout=1)

  def test_raise(self):
    def f(x):
      if x == 0:
        raise ValueError()

    self.assertIsNone(execution.sandbox_call(f, 1))
    with self.assertRaises(ValueError):
      execution.sandbox_call(f, 0)


class CallTest(unittest.TestCase):

  def test_call_without_sandboxing(self):
    def foo(x, y):
      return x + y

    self.assertEqual(
        execution.maybe_sandbox_call(foo, 1, y=2, sandbox=False),
        3
    )

  def test_call_with_sandboxing(self):
    def foo(x, y):
      return x + y

    self.assertEqual(
        execution.maybe_sandbox_call(foo, 1, y=2, sandbox=True),
        3
    )

    def make_cls():
      @dataclasses.dataclass
      class A:
        x: str
      return A

    with self.assertRaises(errors.SerializationError):
      execution.maybe_sandbox_call(make_cls, sandbox=True)

  def test_call_with_automatic_sandboxing(self):
    def foo(x, y):
      return x + y

    self.assertEqual(
        execution.maybe_sandbox_call(foo, 1, y=2),
        3
    )

    def make_cls():
      @dataclasses.dataclass
      class A:
        x: str
      return A

    self.assertTrue(inspect.isclass(execution.maybe_sandbox_call(make_cls)))


class RunTest(unittest.TestCase):

  def test_run_without_sandboxing(self):
    self.assertEqual(
        execution.run(
            'x + y',
            global_vars=dict(x=1, y=2),
            sandbox=False,
        ),
        3,
    )

  def test_run_with_sandboxing(self):
    self.assertEqual(
        execution.run(
            'x + y',
            global_vars=dict(x=1, y=2),
            sandbox=True,
        ),
        3,
    )

  def test_run_with_automatic_sandboxing(self):
    self.assertEqual(
        execution.run(
            'x + y',
            global_vars=dict(x=1, y=2),
        ),
        3,
    )

    r = execution.run(
        inspect.cleandoc("""
            def foo(x, y):
              return x + y

            @dataclasses.dataclass
            class A:
              x: str
            """),
        global_vars=dict(dataclasses=dataclasses),
        outputs_intermediate=True,
    )
    self.assertTrue(inspect.isfunction(r['foo']))
    self.assertTrue(inspect.isclass(r['A']))


if __name__ == '__main__':
  unittest.main()
