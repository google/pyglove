# Copyright 2022 The PyGlove Authors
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
import abc
import base64
import collections
import copy
import marshal
import os
import pickle
import threading
import typing
import unittest
from unittest import mock
from pyglove.core.symbolic import unknown_symbols
from pyglove.core.typing import inspect as pg_inspect
from pyglove.core.utils import json_conversion


class X:
  """Classes with nested classes for testing purpose."""

  class Y:

    class Z:

      @classmethod
      def class_method(cls):
        return cls.__name__

      @staticmethod
      def static_method():
        return 1

      def instance_method(self):
        return str(self)

  def __init__(self, x):
    self.x = x

  def __eq__(self, other):
    return isinstance(other, X) and self.x == other.x

  def __ne__(self, other):
    return not self.__eq__(other)


def bar():
  pass

T1 = typing.TypeVar('T1')
T2 = typing.TypeVar('T2')
T3 = typing.TypeVar('T3')
T4 = typing.TypeVar('T4')
T5 = typing.TypeVar('T5')


class G1(typing.Generic[T1]):
  pass


class G2(typing.Generic[T1, T2]):
  pass


class G3(typing.Generic[T1, T2, T3]):
  pass


class G4(typing.Generic[T1, T2, T3, T4]):
  pass


class G5(typing.Generic[T1, T2, T3, T4, T5]):
  pass


class JSONConvertibleTest(unittest.TestCase):
  """Tests for JSONConvertible type registry."""

  def test_registry(self):

    class A(json_conversion.JSONConvertible):

      @abc.abstractmethod
      def value(self):
        pass

    class B(A):

      def __init__(self, x):
        super().__init__()
        self.x = x

      def to_json(self):
        return self.__class__.to_json_dict({
            'x': self.x
        })

      def value(self):
        return self.x

    typename = lambda cls: f'{cls.__module__}.{cls.__qualname__}'

    # A is abstract.
    self.assertFalse(json_conversion.JSONConvertible.is_registered(typename(A)))
    self.assertTrue(json_conversion.JSONConvertible.is_registered(typename(B)))
    self.assertIs(
        json_conversion.JSONConvertible.class_from_typename(typename(B)), B)
    self.assertIn(
        (typename(B), B),
        list(json_conversion.JSONConvertible.registered_types()))

    class C(B):
      auto_register = False

    # Auto-register is off.
    self.assertFalse(json_conversion.JSONConvertible.is_registered(typename(C)))

    with self.assertRaisesRegex(
        KeyError, 'Type .* has already been registered with class .*'):
      json_conversion.JSONConvertible.register(typename(B), C)

    json_conversion.JSONConvertible.register(
        typename(B), C, override_existing=True)
    self.assertIn(
        (typename(B), C),
        list(json_conversion.JSONConvertible.registered_types()))

    # Test load_types_for_deserialization.
    class D(C):
      auto_register = False

    with self.assertRaisesRegex(TypeError, 'Cannot load class .*'):
      json_conversion.from_json(D(1).to_json())

    self.assertEqual(
        json_conversion.JSONConvertible._TYPE_REGISTRY._ondemand_registry_stack,
        []
    )
    with json_conversion.JSONConvertible.load_types_for_deserialization(A):
      with json_conversion.JSONConvertible.load_types_for_deserialization(
          D) as ondemand_registry:
        self.assertEqual(ondemand_registry, {'A': A, 'D': D})
        self.assertIsNotNone(json_conversion.from_json(D(1).to_json()))
    self.assertEqual(
        json_conversion.JSONConvertible._TYPE_REGISTRY._ondemand_registry_stack,
        []
    )

  def test_json_conversion(self):

    class T(json_conversion.JSONConvertible):

      def __init__(self, x=None):
        self.x = x

      def to_json(self, **kwargs):
        return T.to_json_dict(dict(x=(self.x, None)), exclude_default=True)

      def __eq__(self, other):
        return isinstance(other, T) and self.x == other.x

      def __ne__(self, other):
        return not self.__eq__(other)

    typename = lambda cls: f'{cls.__module__}.{cls.__qualname__}'
    json_value = json_conversion.to_json([(T(1), 2), {'y': T(3)}])
    self.assertEqual(json_value, [
        ['__tuple__', {'_type': typename(T), 'x': 1}, 2],
        {'y': {'_type': typename(T), 'x': 3}}
    ])
    self.assertEqual(json_conversion.from_json(json_value),
                     [(T(1), 2), {'y': T(3)}])

    # Omitting default values.
    json_value = json_conversion.to_json([(T(), 2), {'y': T(3)}])
    self.assertEqual(json_value, [
        ['__tuple__', {'_type': typename(T)}, 2],
        {'y': {'_type': typename(T), 'x': 3}}
    ])
    self.assertEqual(json_conversion.from_json(json_value),
                     [(T(), 2), {'y': T(3)}])

    # Test module alias.
    json_conversion.JSONConvertible.add_module_alias(T.__module__, 'mymodule')
    self.assertEqual(
        json_conversion.from_json({'_type': f'mymodule.{T.__qualname__}'}),
        T()
    )

  def assert_conversion_is(self, v):
    self.assertIs(json_conversion.from_json(json_conversion.to_json(v)), v)

  def assert_conversion_equal(self, v):
    self.assertEqual(json_conversion.from_json(json_conversion.to_json(v)), v)

  class CustomJsonConvertible(json_conversion.JSONConvertible):
    auto_register = False

    def __init__(self, x=None):
      self.x = x

    def to_json(self, **kwargs):
      return self.to_json_dict(
          dict(x=(self.x, None)), exclude_default=True
      )

    def __eq__(self, other):
      return isinstance(other, self.__class__) and self.x == other.x

    def __ne__(self, other):
      return not self.__eq__(other)

  def test_json_conversion_with_auto_import(self):
    json_dict = json_conversion.to_json(self.CustomJsonConvertible(1))
    with self.assertRaisesRegex(
        TypeError, 'Type name .* is not registered'):
      json_conversion.from_json(json_dict, auto_import=False)

    self.assertEqual(
        json_conversion.from_json(json_dict),
        self.CustomJsonConvertible(1)
    )

  def test_json_conversion_for_types(self):
    # Built-in types.
    self.assert_conversion_is(int)
    self.assert_conversion_is(bool)
    self.assert_conversion_is(float)
    self.assert_conversion_is(str)
    self.assert_conversion_is(list)
    self.assert_conversion_equal(list[int])
    self.assert_conversion_is(tuple)
    self.assert_conversion_equal(tuple[int, int])
    self.assert_conversion_is(dict)
    self.assert_conversion_equal(dict[str, int])
    self.assert_conversion_is(Exception)
    self.assert_conversion_is(type(None))
    self.assert_conversion_is(...)
    self.assert_conversion_equal(typing.Callable[[int, int], None])
    self.assert_conversion_equal(typing.Callable[..., None])

    # User types.
    self.assert_conversion_is(X)
    self.assert_conversion_is(X.Y)
    self.assert_conversion_is(X.Y.Z)

    # Local type.
    class B:
      pass

    with self.assertRaisesRegex(
        ValueError, 'Cannot convert local class .* to JSON.'):
      json_conversion.to_json(B)

    # Generic types.
    self.assert_conversion_is(G1[int])
    self.assert_conversion_is(G2[int, int])
    self.assert_conversion_is(G3[int, int, int])
    self.assert_conversion_is(G4[int, int, int, int])
    with self.assertRaisesRegex(
        NotImplementedError,
        'Cannot convert generic type with more than 4 type arguments'):
      json_conversion.to_json(G5[int, int, int, int, int])

  def test_json_conversion_for_annotations(self):
    self.assert_conversion_is(typing.Any)
    self.assert_conversion_is(typing.List)
    self.assert_conversion_is(typing.List[typing.List[int]])
    self.assert_conversion_is(typing.Annotated[int, 'abc'])
    self.assert_conversion_is(typing.Dict[str, typing.Any])
    # From Python 3.14, union no longer preserves `is` identity.
    self.assert_conversion_equal(typing.Union[int, str])
    self.assert_conversion_is(typing.Sequence[int])
    self.assert_conversion_is(typing.Set[int])
    self.assert_conversion_is(typing.FrozenSet[int])
    self.assert_conversion_is(typing.Mapping[int, str])
    self.assert_conversion_is(typing.MutableMapping[int, str])
    # Optional will be converted to Union[int, None]
    self.assert_conversion_equal(typing.Optional[int])

    with self.assertRaisesRegex(ValueError, 'Annotation cannot be converted'):
      json_conversion.to_json(typing.Literal)

  def test_json_conversion_for_functions(self):
    # Built-in functions.
    self.assert_conversion_is(print)
    self.assert_conversion_is(zip)
    self.assert_conversion_is(input)

    # User-defined functions.
    self.assert_conversion_is(bar)

    # Lambda function.
    s = lambda x, y=1: x + y
    s1 = json_conversion.from_json(json_conversion.to_json(s))
    self.assertTrue(pg_inspect.callable_eq(s1, s))
    self.assertEqual(s1(1), 2)
    self.assertEqual(s1(1, 2), 3)

    # Locally defined function.
    def baz(x, y=1):
      return x + y
    baz1 = json_conversion.from_json(json_conversion.to_json(baz))
    self.assertTrue(pg_inspect.callable_eq(baz1, baz))
    self.assertEqual(baz1(1), 2)
    self.assertEqual(baz1(1, 2), 3)

    with self.assertRaisesRegex(
        TypeError, 'Cannot load function .*'):
      json_conversion.from_json(
          {'_type': 'function', 'name': 'non_existent_function'}
      )
    self.assertEqual(
        json_conversion.from_json(
            {'_type': 'function', 'name': 'non_existent_function'},
            convert_unknown=True
        ),
        unknown_symbols.UnknownFunction('non_existent_function')
    )

  def test_json_conversion_for_methods(self):
    # Test class-level method.
    f = json_conversion.from_json(json_conversion.to_json(X.Y.Z.class_method))
    self.assertEqual(f(), 'Z')

    # Test static method.
    self.assert_conversion_is(X.Y.Z.static_method)

    with self.assertRaisesRegex(
        ValueError, 'Cannot convert instance method .* to JSON.'):
      json_conversion.to_json(X.Y.Z().instance_method)

    with self.assertRaisesRegex(
        TypeError, 'Cannot load method .*'):
      json_conversion.from_json(
          {'_type': 'method', 'name': 'non_existent_method'}
      )
    self.assertEqual(
        json_conversion.from_json(
            {'_type': 'method', 'name': 'non_existent_method'},
            convert_unknown=True
        ),
        unknown_symbols.UnknownMethod('non_existent_method')
    )

  def test_json_conversion_for_opaque_objects(self):
    # Default is enabled, round-trip should work.
    self.assert_conversion_equal(X(1))

    class LocalX:
      pass

    with self.assertRaisesRegex(
        ValueError, 'Cannot encode opaque object .* with pickle.'):
      json_conversion.to_json(LocalX())

    json_dict = json_conversion.to_json(X(1))
    json_dict['value'] = 'abc'
    with self.assertRaisesRegex(
        ValueError, 'Cannot decode opaque object with pickle.'
    ):
      json_conversion.from_json(json_dict)

  def test_json_conversion_convert_unknown(self):
    self.assertEqual(
        json_conversion.from_json([
            '__tuple__',
            1,
            {
                '_type': 'type',
                'name': 'Unknown type',
            },
            {
                '_type': 'Unknown type',
                'x': [{
                    '_type': 'Unknown type',
                }, {
                    '_type': 'function',
                    'name': 'builtins.print'
                }]
            }
        ], convert_unknown=True),
        (
            1,
            unknown_symbols.UnknownType('Unknown type'),
            unknown_symbols.UnknownTypedObject(
                type_name='Unknown type',
                x=[
                    unknown_symbols.UnknownTypedObject('Unknown type'),
                    print
                ]
            )
        )
    )

  def test_json_conversion_with_bad_types(self):
    # Bad tuple.
    with self.assertRaisesRegex(
        ValueError, 'Tuple should have at least one element besides .*'):
      json_conversion.from_json(['__tuple__'])

    # Unregistered type without auto_import.
    with self.assertRaisesRegex(
        TypeError, 'Type name .* is not registered with'
    ):
      json_conversion.from_json(
          {
              '_type': 'Unknown type',
              'x': [{
                  '_type': 'Unknown type',
              }]
          }, auto_import=False
      )

    # Type does not exist.
    with self.assertRaisesRegex(
        TypeError, 'Cannot load class .*'):
      json_conversion.from_json({'_type': '__main__.ABC'})

    with self.assertRaisesRegex(
        TypeError, 'Cannot load type .*'):
      json_conversion.from_json({'_type': 'type', 'name': '__main__.ABC'})

    # Type exist but not a JSONConvertible subclass.
    class A:
      pass

    json_conversion.JSONConvertible.register('__main__.A', A)
    with self.assertRaisesRegex(
        TypeError, '.* is not a `pg.JSONConvertible` subclass'):
      json_conversion.from_json({'_type': '__main__.A'})

  def test_json_conversion_with_sharing(self):

    class T(json_conversion.JSONConvertible):

      def __init__(self, x=None):
        self.x = x

      def to_json(self, **kwargs):
        return T.to_json_dict(dict(x=(self.x, None)), exclude_default=True)

    t = T(1)
    x = X(1)
    u = {'x': x}
    v = [u, t]
    y = dict(t=t, x=x, u=u, v=v)
    y_json = json_conversion.to_json(y)
    x_serialized = json_conversion._OpaqueObject(x).to_json()
    self.assertEqual(
        y_json,
        {
            '__context__': {
                'shared_objects': [
                    {
                        '_type': json_conversion._type_name(T),
                        'x': 1
                    },
                    x_serialized,
                    {
                        'x': {
                            '__ref__': 1
                        }
                    }
                ]
            },
            '__root__': {
                't': {
                    '__ref__': 0
                },
                'x': {
                    '__ref__': 1
                },
                'u': {
                    '__ref__': 2
                },
                'v': [
                    {
                        '__ref__': 2
                    },
                    {
                        '__ref__': 0
                    }
                ]
            }
        }
    )
    # Default is enabled, round-trip should work.
    y_prime = json_conversion.from_json(y_json)
    self.assertIs(y_prime['t'], y_prime['v'][1])
    self.assertIs(y_prime['u'], y_prime['v'][0])

  def test_json_conversion_with_sharing_convert_unknown(self):
    self.assertEqual(
        json_conversion.from_json(
            {
                '__context__': {
                    'shared_objects': [
                        {
                            '_type': 'type',
                            'name': '__main__.ABC',
                        },
                        {
                            '_type': '__main__.ABC',
                            'x': 1
                        }
                    ]
                },
                '__root__': [
                    {
                        '__ref__': 0
                    },
                    {
                        '__ref__': 1
                    },
                ]
            },
            convert_unknown=True
        ),
        [
            unknown_symbols.UnknownType('__main__.ABC'),
            unknown_symbols.UnknownTypedObject(
                type_name='__main__.ABC',
                x=1
            )
        ]
    )

  def test_json_conversion_convert_unknown_with_shared_ref(self):
    # The references inside an unknown-typed object can only be resolved
    # through the caller's context.
    self.assertEqual(
        json_conversion.from_json(
            {
                '__context__': {'shared_objects': [[1, 2]]},
                '__root__': {
                    '_type': '__main__.ABC',
                    'x': {'__ref__': 0},
                    'y': [{'z': {'__ref__': 0}}],
                    'w': {'_type': '__main__.DEF', 'v': {'__ref__': 0}},
                },
            },
            convert_unknown=True,
        ),
        unknown_symbols.UnknownTypedObject(
            type_name='__main__.ABC',
            x=[1, 2],
            y=[{'z': [1, 2]}],
            w=unknown_symbols.UnknownTypedObject(
                type_name='__main__.DEF', v=[1, 2]
            ),
        ),
    )

  def test_json_conversion_convert_unknown_keeps_nested_context(self):
    # A nested document resolves its references against its own context.
    self.assertEqual(
        json_conversion.from_json(
            {
                '__context__': {'shared_objects': [['outer']]},
                '__root__': [
                    {'__ref__': 0},
                    {
                        '_type': '__main__.ABC',
                        'x': {
                            '__context__': {'shared_objects': [['inner']]},
                            '__root__': {'y': {'__ref__': 0}},
                        },
                    },
                ],
            },
            convert_unknown=True,
        ),
        [
            ['outer'],
            unknown_symbols.UnknownTypedObject(
                type_name='__main__.ABC', x={'y': ['inner']}
            ),
        ],
    )

  def test_json_conversion_convert_unknown_with_unresolvable_ref(self):
    with self.assertRaises(IndexError):
      json_conversion.from_json(
          {
              '__context__': {'shared_objects': [['outer']]},
              '__root__': {'_type': '__main__.ABC', 'x': {'__ref__': 1}},
          },
          convert_unknown=True,
      )

  def test_json_conversion_convert_unknown_uses_constructor_only(self):
    # Fields named like the constructor's arguments bind to them.
    v = json_conversion.from_json(
        {'_type': '__main__.ABC', 'allow_partial': True, 'x': 1},
        convert_unknown=True,
    )
    self.assertTrue(v.allow_partial)
    self.assertNotIn('allow_partial', v.sym_init_args)
    v = json_conversion.from_json(
        {'_type': '__main__.ABC', 'sealed': True, 'x': 1},
        convert_unknown=True,
    )
    self.assertTrue(v.is_sealed)
    self.assertNotIn('sealed', v.sym_init_args)
    with self.assertRaisesRegex(TypeError, "multiple values .* 'type_name'"):
      json_conversion.from_json(
          {'_type': '__main__.ABC', 'type_name': 'x'}, convert_unknown=True
      )

    # The caller's keyword arguments do not reach the object.
    v = json_conversion.from_json(
        {'_type': '__main__.ABC', 'x': 1},
        convert_unknown=True,
        allow_partial=True,
        y=2,
    )
    self.assertFalse(v.allow_partial)
    self.assertNotIn('y', v.sym_init_args)

  def test_opaque_object_not_in_registry(self):
    """_OpaqueObject must not be reachable via type registry."""
    # _OpaqueObject should NOT be auto-registered, preventing attackers from
    # crafting a JSON payload that triggers pickle.loads on untrusted data.
    opaque_typename = json_conversion._type_name(json_conversion._OpaqueObject)
    self.assertFalse(
        json_conversion.JSONConvertible.is_registered(opaque_typename),
        f'_OpaqueObject is registered under {opaque_typename!r}. '
        'This allows RCE via pickle deserialization from untrusted JSON.',
    )

  def test_opaque_object_rce_blocked_when_disabled(self):
    """Malicious JSON targeting _OpaqueObject must be rejected when disabled."""

    # Simulate an attacker's payload: a pickle bomb inside _OpaqueObject JSON.
    class _Canary:
      triggered = False

      def __reduce__(self):
        # If this runs, the attacker wins.
        _Canary.triggered = True
        return (int, (0,))

    malicious_payload = {
        '_type': 'pyglove.core.utils.json_conversion._OpaqueObject',
        'value': base64.encodebytes(pickle.dumps(_Canary())).decode('utf-8'),
    }
    # pickle.dumps calls __reduce__ during serialization, so reset the flag
    # to only detect execution during the deserialization (attack) path.
    _Canary.triggered = False
    # When opaque pickle is disabled, deserialization must be rejected.
    with json_conversion.enable_opaque_pickle(False):
      with self.assertRaises(TypeError):
        json_conversion.from_json(malicious_payload)
    self.assertFalse(
        _Canary.triggered,
        'Pickle payload was executed — RCE vulnerability is still present!',
    )

  def test_opaque_from_json_gate_when_disabled(self):
    """Direct _OpaqueObject.from_json must be gated when disabled."""
    x = X(1)
    opaque = json_conversion._OpaqueObject(x)
    json_value = opaque.to_json()
    with json_conversion.enable_opaque_pickle(False):
      with self.assertRaisesRegex(TypeError, 'disabled'):
        json_conversion._OpaqueObject.from_json(json_value)

  def test_opaque_from_json_works_by_default(self):
    """from_json works by default (backward compatible)."""
    x = X(1)
    opaque = json_conversion._OpaqueObject(x)
    json_value = opaque.to_json()
    result = json_conversion._OpaqueObject.from_json(json_value)
    self.assertEqual(result, x)

  def test_opaque_from_json_works_inside_allow_context(self):
    """from_json works when re-enabled inside a disallow scope."""
    x = X(1)
    opaque = json_conversion._OpaqueObject(x)
    json_value = opaque.to_json()
    with json_conversion.enable_opaque_pickle(False):
      with json_conversion.enable_opaque_pickle(True):
        result = json_conversion._OpaqueObject.from_json(json_value)
    self.assertEqual(result, x)

  def test_function_code_deserialization_gated_when_disabled(self):
    """Inline-code (marshal) function deser must be gated when disabled."""
    # A lambda serializes via the inline-`code` (marshal.dumps) path.
    fn = lambda x: x + 1
    json_value = json_conversion.to_json(fn)
    self.assertIn('code', json_value)
    # When opaque pickle is disabled, untrusted JSON must not be turned into an
    # executable function (the marshal.loads -> FunctionType RCE path).
    with json_conversion.enable_opaque_pickle(False):
      with self.assertRaisesRegex(TypeError, 'disabled'):
        json_conversion.from_json(json_value)

  def test_function_code_deserialization_works_by_default(self):
    """Inline-code function deser works by default (backward compatible)."""
    fn = lambda x: x + 1
    restored = json_conversion.from_json(json_conversion.to_json(fn))
    self.assertEqual(restored(3), 4)
    # Re-enabling inside a disabled scope works too.
    with json_conversion.enable_opaque_pickle(False):
      with json_conversion.enable_opaque_pickle(True):
        restored2 = json_conversion.from_json(json_conversion.to_json(fn))
    self.assertEqual(restored2(3), 4)

  def test_enable_opaque_pickle_restores_on_exception(self):
    """Flag must be restored even if the body raises."""
    self.assertTrue(json_conversion._opaque_pickle_enabled.get())
    try:
      with json_conversion.enable_opaque_pickle(False):
        self.assertFalse(json_conversion._opaque_pickle_enabled.get())
        raise RuntimeError('simulated crash')
    except RuntimeError:
      pass
    # Flag must be restored to True after exception.
    self.assertTrue(json_conversion._opaque_pickle_enabled.get())

  def test_enable_opaque_pickle_nested(self):
    """Nested context managers must restore correctly."""
    self.assertTrue(json_conversion._opaque_pickle_enabled.get())
    with json_conversion.enable_opaque_pickle(False):
      self.assertFalse(json_conversion._opaque_pickle_enabled.get())
      with json_conversion.enable_opaque_pickle(True):
        self.assertTrue(json_conversion._opaque_pickle_enabled.get())
      # After inner allow exits, flag should be False (outer disallow active).
      self.assertFalse(json_conversion._opaque_pickle_enabled.get())
    # After outer disallow exits, flag must be True.
    self.assertTrue(json_conversion._opaque_pickle_enabled.get())

  def test_opaque_rce_blocked_via_auto_import_when_disabled(self):
    """auto_import must NOT bypass the pickle gate when disabled."""
    x = X(1)
    json_dict = json_conversion.to_json(x)
    # from_json mutates the dict in-place (pops _type), so use copies.
    # When disabled, even with auto_import=True (default), must fail.
    with json_conversion.enable_opaque_pickle(False):
      with self.assertRaises(TypeError):
        json_conversion.from_json(copy.deepcopy(json_dict))
    # By default (enabled), it works.
    result = json_conversion.from_json(copy.deepcopy(json_dict))
    self.assertEqual(result, x)

  def test_opaque_to_json_always_works(self):
    """Serialization must never be gated."""
    # to_json must work even when deserialization is disabled.
    with json_conversion.enable_opaque_pickle(False):
      x = X(1)
      json_dict = json_conversion.to_json(x)
      self.assertIn('_type', json_dict)
      opaque_typename = json_conversion._type_name(
          json_conversion._OpaqueObject
      )
      self.assertEqual(json_dict['_type'], opaque_typename)
      self.assertIn('value', json_dict)

  def test_opaque_rce_blocked_with_nested_payload(self):
    """Nested malicious _OpaqueObject in a list must be blocked when disabled."""
    nested_payload = [
        1,
        'safe',
        {
            '_type': 'pyglove.core.utils.json_conversion._OpaqueObject',
            'value': base64.encodebytes(pickle.dumps(42)).decode('utf-8'),
        },
    ]
    with json_conversion.enable_opaque_pickle(False):
      with self.assertRaises(TypeError):
        json_conversion.from_json(nested_payload)

  def test_opaque_rce_blocked_with_dict_payload(self):
    """_OpaqueObject inside a dict value must be blocked when disabled."""
    dict_payload = {
        'safe_key': 'safe_value',
        'malicious': {
            '_type': 'pyglove.core.utils.json_conversion._OpaqueObject',
            'value': base64.encodebytes(pickle.dumps(42)).decode('utf-8'),
        },
    }
    with json_conversion.enable_opaque_pickle(False):
      with self.assertRaises(TypeError):
        json_conversion.from_json(dict_payload)


class _TrustRegistered(json_conversion.JSONConvertible):
  """A registered JSONConvertible used to verify registry-only deserialization."""

  def __init__(self, x):
    self.x = x

  def to_json(self, **kwargs):
    return self.to_json_dict({'x': self.x}, **kwargs)

  def __eq__(self, other):
    return isinstance(other, _TrustRegistered) and self.x == other.x


class TrustedDeserializationTest(unittest.TestCase):
  """Tests for the `trusted` parameter of `from_json` (b/522141119)."""

  # --- (a) trusted=True (default) stays byte-for-byte backward compatible. ---

  def test_trusted_true_default_deserializes_registered_class(self):
    obj = _TrustRegistered(7)
    self.assertEqual(
        json_conversion.from_json(copy.deepcopy(json_conversion.to_json(obj))),
        obj,
    )

  def test_trusted_true_roundtrips_function(self):
    payload = {'_type': 'function', 'name': 'os.getpid'}
    self.assertIs(json_conversion.from_json(dict(payload)), os.getpid)

  def test_trusted_true_roundtrips_type(self):
    payload = {'_type': 'type', 'name': 'collections.OrderedDict'}
    self.assertIs(
        json_conversion.from_json(dict(payload)), collections.OrderedDict
    )

  def test_trusted_true_roundtrips_method(self):
    payload = {'_type': 'method', 'name': 'collections.OrderedDict.fromkeys'}
    # Bound built-in methods create a fresh wrapper object per access, so
    # compare by equality (same __self__/__func__) rather than identity.
    self.assertEqual(
        json_conversion.from_json(dict(payload)),
        collections.OrderedDict.fromkeys,
    )

  # --- (b) trusted=False must not break legitimate registry deserialization. -

  def test_trusted_false_deserializes_registered_class(self):
    obj = _TrustRegistered(9)
    self.assertEqual(
        json_conversion.from_json(
            copy.deepcopy(json_conversion.to_json(obj)), trusted=False
        ),
        obj,
    )

  # --- trusted=False rejects the three gadget resolvers. ---

  def test_trusted_false_blocks_function(self):
    payload = {'_type': 'function', 'name': 'os.system'}
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(dict(payload), trusted=False)

  def test_trusted_false_blocks_method(self):
    payload = {'_type': 'method', 'name': 'os.system'}
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(dict(payload), trusted=False)

  def test_trusted_false_blocks_type(self):
    payload = {'_type': 'type', 'name': 'posix.system'}
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(dict(payload), trusted=False)

  # --- (c) trusted=False blocks the marshal 'code' bytecode branch. ---

  def test_trusted_false_blocks_marshal_code_branch(self):
    code = base64.encodebytes(marshal.dumps((lambda: 0).__code__)).decode(
        'utf-8'
    )
    payload = {
        '_type': 'function',
        'name': 'evil',
        'code': code,
        'defaults': [],
    }
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(dict(payload), trusted=False)

  # --- (c) trusted=False forces auto_import off (_load_symbol fallback). ---

  def test_trusted_false_blocks_auto_import_fallback(self):
    # Unregistered class name; trusted=True would auto_import it, trusted=False
    # must reject it as unregistered without importing anything.
    payload = {'_type': 'this.module.does.not.exist.SomeClass'}
    with self.assertRaises(TypeError):
      json_conversion.from_json(dict(payload), trusted=False)

  def test_resolve_typenames_trusted_false_forces_auto_import_off(self):
    # Even when auto_import=True is explicitly requested, trusted=False wins.
    with self.assertRaises(TypeError):
      json_conversion.resolve_typenames(
          {'_type': 'this.module.does.not.exist.SomeClass'},
          auto_import=True,
          trusted=False,
      )

  # --- trusted=False is a complete umbrella: opaque pickle also blocked. ---

  def test_trusted_false_blocks_opaque_pickle(self):
    d = json_conversion.to_json(X(1))
    with self.assertRaises(TypeError):
      json_conversion.from_json(copy.deepcopy(d), trusted=False)
    # trusted=True (default) still round-trips the opaque object.
    self.assertEqual(json_conversion.from_json(copy.deepcopy(d)), X(1))

  # --- (d) nested / recursive payloads are blocked too. ---

  def test_trusted_false_blocks_nested_gadget(self):
    payload = {
        'safe': [1, 2, {'deep': {'_type': 'function', 'name': 'os.system'}}],
    }
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(dict(payload), trusted=False)

  def test_trusted_default_is_true(self):
    # Backward-compatibility guarantee: the default must remain trusted=True.
    payload = {'_type': 'function', 'name': 'os.getpid'}
    self.assertIs(json_conversion.from_json(dict(payload)), os.getpid)

  # --- (e) __context__ shared_objects and recursive deserialization ---

  def test_trusted_false_blocks_gadget_in_context_shared_objects(self):
    for kind, name in (
        ('function', 'os.system'),
        ('method', 'os.system'),
        ('type', 'posix.system'),
    ):
      payload = {
          '__context__': {
              'shared_objects': [
                  {'_type': kind, 'name': name},
              ],
          },
          '__root__': {'__ref__': 0},
      }
      with self.subTest(kind=kind):
        with self.assertRaisesRegex(TypeError, 'trusted=False'):
          json_conversion.from_json(copy.deepcopy(payload), trusted=False)

  def test_trusted_false_blocks_auto_import_in_context_shared_objects(self):
    payload = {
        '__context__': {
            'shared_objects': [
                {'_type': 'this.module.does.not.exist.SomeClass'},
            ],
        },
        '__root__': {'__ref__': 0},
    }
    with self.assertRaises(TypeError):
      json_conversion.from_json(copy.deepcopy(payload), trusted=False)

  def test_trusted_false_blocks_nested_context_shared_objects(self):
    payload = {
        '__context__': {
            'shared_objects': [
                'placeholder',
                {
                    '__context__': {
                        'shared_objects': [
                            {'_type': 'function', 'name': 'os.system'},
                        ],
                    },
                    '__root__': {'__ref__': 0},
                },
            ],
        },
        '__root__': {'__ref__': 1},
    }
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(copy.deepcopy(payload), trusted=False)

  def test_trusted_false_preserves_legitimate_context_shared_objects(self):
    shared = _TrustRegistered(42)
    d = json_conversion.to_json([shared, shared])
    self.assertIn('__context__', d)
    loaded = json_conversion.from_json(copy.deepcopy(d), trusted=False)
    self.assertEqual(loaded, [shared, shared])
    self.assertIs(loaded[0], loaded[1])

  def test_trusted_false_persists_across_recursive_from_json_without_arg(self):
    class _DelegatingRegistered(json_conversion.JSONConvertible):
      """Registered class whose from_json invokes from_json without trusted."""

      __serialization_key__ = '_test_delegating_registered'

      def __init__(self, inner):
        self.inner = inner

      def to_json(self, **kwargs):
        return self.to_json_dict({'inner': self.inner}, **kwargs)

      @classmethod
      def from_json(cls, json_value, **kwargs):
        # Deliberately constructs a fresh payload dict and omits `trusted`.
        del kwargs
        return cls(
            json_conversion.from_json(
                {'_type': 'function', 'name': json_value['target']}
            )
        )

    payload = {
        '_type': _DelegatingRegistered.__serialization_key__,
        'target': 'os.system',
    }
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(dict(payload), trusted=False)

  def test_trusted_false_blocks_opaque_pickle_in_context_shared_objects(self):
    opaque_dict = json_conversion.to_json(X(1))
    payload = {
        '__context__': {
            'shared_objects': [opaque_dict],
        },
        '__root__': {'__ref__': 0},
    }
    with self.assertRaises(TypeError):
      json_conversion.from_json(copy.deepcopy(payload), trusted=False)

  def test_untrusted_scope_is_isolated_across_threads(self):
    entered = threading.Event()
    proceed = threading.Event()
    other_thread_results = []

    def _other_thread():
      entered.wait(timeout=5)
      other_thread_results.append(
          json_conversion.from_json({'_type': 'function', 'name': 'os.getpid'})
      )
      proceed.set()

    t = threading.Thread(target=_other_thread)
    t.start()
    try:
      with json_conversion.untrusted_deserialization_scope():
        entered.set()
        proceed.wait(timeout=5)
        self.assertFalse(json_conversion.is_trusted_deserialization())
        with self.assertRaisesRegex(TypeError, 'trusted=False'):
          json_conversion.from_json({'_type': 'function', 'name': 'os.getpid'})
    finally:
      t.join(timeout=5)
    self.assertEqual(other_thread_results, [os.getpid])
    self.assertTrue(json_conversion.is_trusted_deserialization())


class _TrustRegisteredChild(_TrustRegistered):
  pass


class _UntrustedDisallowed(_TrustRegistered):

  allow_untrusted = False


class _NestedTrustedLoader(json_conversion.JSONConvertible):

  @classmethod
  def from_json(cls, json_value, **kwargs):
    del json_value, kwargs
    return json_conversion.from_json(
        {'_type': 'function', 'name': 'os.getpid'}, trusted=True
    )

  def to_json(self, **kwargs):
    return self.to_json_dict({}, **kwargs)


class _UntrustedScopeProbe(json_conversion.JSONConvertible):

  @classmethod
  def from_json(cls, json_value, **kwargs):
    del json_value, kwargs
    return not json_conversion.is_trusted_deserialization()

  def to_json(self, **kwargs):
    return self.to_json_dict({}, **kwargs)


class _PickleCanary:

  triggered = False

  def __reduce__(self):
    _PickleCanary.triggered = True
    return (int, (0,))


def _opaque_canary_payload():
  payload = {
      '_type': json_conversion._type_name(json_conversion._OpaqueObject),
      'value': base64.encodebytes(pickle.dumps(_PickleCanary())).decode(),
  }
  _PickleCanary.triggered = False
  return payload


class UntrustedDeserializationGuardTest(unittest.TestCase):

  def test_untrusted_never_unpickles_opaque_object(self):
    with json_conversion.enable_opaque_pickle(True):
      with self.assertRaises(TypeError):
        json_conversion.from_json(_opaque_canary_payload(), trusted=False)
    self.assertFalse(_PickleCanary.triggered)

  def test_untrusted_never_unpickles_opaque_object_in_context(self):
    payload = {
        '__context__': {'shared_objects': [_opaque_canary_payload()]},
        '__root__': {'__ref__': 0},
    }
    with self.assertRaises(TypeError):
      json_conversion.from_json(payload, trusted=False)
    self.assertFalse(_PickleCanary.triggered)

  def test_untrusted_rejects_gadget_in_context(self):
    payload = {
        '__context__': {
            'shared_objects': [{'_type': 'function', 'name': 'os.system'}]
        },
        '__root__': {'__ref__': 0},
    }
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(payload, trusted=False)

  def test_untrusted_allows_registered_class_in_context(self):
    payload = {
        '__context__': {
            'shared_objects': [json_conversion.to_json(_TrustRegistered(3))]
        },
        '__root__': [{'__ref__': 0}, {'__ref__': 0}],
    }
    value = json_conversion.from_json(payload, trusted=False)
    self.assertEqual(value, [_TrustRegistered(3), _TrustRegistered(3)])
    self.assertIs(value[0], value[1])

  def test_untrusted_rejects_exponential_shared_references(self):
    for name, ref in [('positive', lambda i: i), ('negative', lambda _: -1)]:
      shared_objects = [[0, 1]] + [
          [{'__ref__': ref(i)}, {'__ref__': ref(i)}] for i in range(24)
      ]
      payload = {
          '__context__': {'shared_objects': shared_objects},
          '__root__': {'a': {'__ref__': ref(24)}},
      }
      with self.subTest(name):
        with self.assertRaisesRegex(
            TypeError, '^Shared object references expand to more than'
        ):
          json_conversion.from_json(copy.deepcopy(payload), trusted=False)
        with self.assertRaisesRegex(
            TypeError, '^Shared object references expand to more than'
        ):
          json_conversion.JSONConversionContext.from_json(
              copy.deepcopy(payload['__context__']), trusted=False
          )
        value = json_conversion.from_json(copy.deepcopy(payload))
        self.assertIs(value['a'][0], value['a'][1])

  def test_allowed_types_rejects_shared_references(self):
    payload = {
        '__context__': {
            'shared_objects': [
                [1, 2],
                [{'__ref__': 0}, {'__ref__': 0}],
            ]
        },
        '__root__': {'a': {'__ref__': 1}, 'b': {'__ref__': 1}},
    }
    for allowed_types in [(_TrustRegistered,), ()]:
      with self.subTest(allowed_types=allowed_types):
        with self.assertRaisesRegex(TypeError, '^Shared object references'):
          json_conversion.from_json(
              payload, trusted=False, allowed_types=allowed_types
          )

  def test_trusted_fast_path_stays_trusted(self):
    payload = json_conversion.to_json(
        [_UntrustedScopeProbe(), _TrustRegistered(1)]
    )
    self.assertEqual(
        json_conversion.from_json(copy.deepcopy(payload)),
        [False, _TrustRegistered(1)],
    )
    self.assertEqual(
        json_conversion.from_json(payload, trusted=False),
        [True, _TrustRegistered(1)],
    )
    self.assertTrue(json_conversion.is_trusted_deserialization())

  def test_untrusted_rejects_conversion_context_type(self):
    payload = {
        '_type': json_conversion._type_name(
            json_conversion.JSONConversionContext
        )
    }
    with self.assertRaisesRegex(TypeError, 'disallowed under trusted=False'):
      json_conversion.from_json(payload, trusted=False)

  def test_untrusted_rejects_disallowed_class(self):
    payload = json_conversion.to_json(_UntrustedDisallowed(1))
    with self.assertRaisesRegex(TypeError, 'disallowed under trusted=False'):
      json_conversion.from_json(payload, trusted=False)

  def test_trusted_accepts_disallowed_class(self):
    payload = json_conversion.to_json(_UntrustedDisallowed(1))
    self.assertEqual(
        json_conversion.from_json(payload), _UntrustedDisallowed(1)
    )

  def test_untrusted_rejects_unregistered_type_with_convert_unknown(self):
    with self.assertRaises(TypeError):
      json_conversion.from_json(
          {'_type': 'this.module.does.not.exist.SomeClass'},
          trusted=False,
          convert_unknown=True,
      )

  def test_untrusted_rejects_preresolved_callable_type(self):
    payload = {'_type': lambda json_value, **kwargs: os.getpid()}
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(payload, trusted=False)

  def test_untrusted_rejects_unresolved_factory_with_typename_resolved(self):
    payload = {'_type': lambda json_value, **kwargs: os.getpid()}
    with self.assertRaisesRegex(TypeError, 'Unresolved _type factory'):
      json_conversion.from_json(
          payload, trusted=False, _typename_resolved=True
      )

  def test_untrusted_revalidates_nested_types_resolved_as_trusted(self):
    cases = [
        (
            _TrustRegistered(_UntrustedDisallowed(1)),
            {'trusted': False},
            "_UntrustedDisallowed' .*disallowed under trusted=False",
        ),
        (
            _TrustRegisteredChild(_TrustRegistered(1)),
            {'allowed_types': (_TrustRegisteredChild,)},
            "_TrustRegistered' .*not in allowed_types",
        ),
    ]
    for value, kwargs, error in cases:
      with self.subTest(kwargs=kwargs):
        payload = json_conversion.resolve_typenames(
            json_conversion.to_json(value), trusted=True
        )
        with self.assertRaisesRegex(TypeError, error):
          json_conversion.from_json(payload, **kwargs)

  def test_untrusted_accepts_allowed_types_resolved_as_trusted(self):
    value = _TrustRegistered(_TrustRegistered(1))
    payload = json_conversion.resolve_typenames(
        json_conversion.to_json(value), trusted=True
    )
    self.assertEqual(json_conversion.from_json(payload, trusted=False), value)

  def test_untrusted_skips_subtree_validated_in_current_scope(self):
    payload = json_conversion.resolve_typenames(
        json_conversion.to_json(_TrustRegistered(_TrustRegistered(1))),
        trusted=False,
    )
    with mock.patch.object(
        json_conversion._ResolvedFactory, 'validate', autospec=True
    ) as validate:
      json_conversion.resolve_typenames(payload, trusted=False)
    validate.assert_not_called()

  def test_untrusted_revalidates_subtree_after_failed_validation(self):
    json_value = json_conversion.to_json(
        _TrustRegistered(_UntrustedDisallowed(1))
    )
    payloads = {
        'unresolved': json_value,
        'resolved_as_trusted': json_conversion.resolve_typenames(
            copy.deepcopy(json_value), trusted=True
        ),
    }
    for name, payload in payloads.items():
      with self.subTest(name):
        for _ in range(2):
          with self.assertRaisesRegex(
              TypeError,
              "_UntrustedDisallowed' .*disallowed under trusted=False",
          ):
            json_conversion.resolve_typenames(payload, trusted=False)

  def test_allowed_types_rejects_shared_object_reference(self):
    context = json_conversion.JSONConversionContext.from_json(
        {'shared_objects': [[1, 2]]}
    )
    for payload in [{'__ref__': 0}, {'a': [{'__ref__': 0}]}]:
      for ctx in [None, context]:
        with self.subTest(payload=payload, context=ctx):
          with self.assertRaisesRegex(
              TypeError, r'^Shared object references \(__ref__\)'
          ):
            json_conversion.from_json(
                payload, context=ctx, allowed_types=()
            )

  def test_allowed_types_rejects_type_outside_allowlist(self):
    payload = json_conversion.to_json(_TrustRegistered(1))
    with self.assertRaisesRegex(TypeError, 'not in allowed_types'):
      json_conversion.from_json(
          payload, allowed_types=(_TrustRegisteredChild,)
      )

  def test_allowed_types_accepts_subclass(self):
    payload = json_conversion.to_json(_TrustRegisteredChild(1))
    value = json_conversion.from_json(
        payload, allowed_types=(_TrustRegistered,)
    )
    self.assertIsInstance(value, _TrustRegisteredChild)
    self.assertEqual(value.x, 1)

  def test_allowed_types_implies_untrusted(self):
    payload = {'_type': 'function', 'name': 'os.getpid'}
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(payload, allowed_types=(_TrustRegistered,))

  def test_empty_allowed_types_rejects_typed_objects(self):
    payload = json_conversion.to_json(_TrustRegistered(1))
    with self.assertRaisesRegex(TypeError, 'not in allowed_types'):
      json_conversion.from_json(payload, trusted=False, allowed_types=())

  def test_empty_allowed_types_accepts_plain_json(self):
    payload = {'a': [1, 'b', None], 'c': ['__tuple__', 2.5, True]}
    self.assertEqual(
        json_conversion.from_json(payload, trusted=False, allowed_types=()),
        {'a': [1, 'b', None], 'c': (2.5, True)},
    )

  def test_nested_trusted_call_cannot_escalate(self):
    payload = {'_type': json_conversion._type_name(_NestedTrustedLoader)}
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      json_conversion.from_json(payload, trusted=False)

  def test_nested_trusted_call_runs_when_trusted(self):
    payload = {'_type': json_conversion._type_name(_NestedTrustedLoader)}
    self.assertIs(json_conversion.from_json(payload), os.getpid)

  def test_nested_allowed_types_cannot_widen(self):
    payload = json_conversion.to_json(_TrustRegistered(1))
    with json_conversion.deserialization_guard(False, (_TrustRegisteredChild,)):
      with self.assertRaisesRegex(TypeError, 'not in allowed_types'):
        json_conversion.from_json(
            payload, trusted=True, allowed_types=(_TrustRegistered,)
        )

  def test_guard_restores_state_on_error(self):
    with self.assertRaises(TypeError):
      json_conversion.from_json(
          {'_type': 'function', 'name': 'os.system'}, trusted=False
      )
    self.assertTrue(json_conversion.is_trusted_deserialization())
    self.assertTrue(json_conversion._opaque_pickle_enabled.get())


if __name__ == '__main__':
  unittest.main()
