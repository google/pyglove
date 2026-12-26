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
import contextlib
import contextvars
import copy
import datetime
import inspect
import math
import pickle
import re
import sys
import time
import typing
import unittest

from pyglove.core import utils
from pyglove.core.typing import annotation_conversion   # pylint: disable=unused-import
from pyglove.core.typing import callable_signature
from pyglove.core.typing import class_schema
from pyglove.core.typing import custom_typing
from pyglove.core.typing import key_specs as ks
from pyglove.core.typing import typed_missing
from pyglove.core.typing import value_specs as vs


Argument = callable_signature.Argument
Signature = callable_signature.Signature


class ValueSpecTest(unittest.TestCase):
  """Base class for value spec test."""

  def assert_json_conversion(self, v):
    self.assertEqual(utils.from_json(v.to_json()), v)

  def assert_json_conversion_key(self, v, key):
    self.assertEqual(v.to_json()[utils.JSONConvertible.TYPE_NAME_KEY], key)


class BoolTest(ValueSpecTest):
  """Tests for `Bool`."""

  def test_value_type(self):
    self.assertEqual(vs.Bool().value_type, bool)

  def test_forward_refs(self):
    self.assertEqual(vs.Bool().forward_refs, set())

  def test_type_resolved(self):
    self.assertTrue(vs.Bool().type_resolved)

  def test_default(self):
    self.assertEqual(vs.Bool().default, typed_missing.MISSING_VALUE)
    self.assertEqual(vs.Bool(True).default, True)

  def test_noneable(self):
    self.assertFalse(vs.Bool().is_noneable)
    self.assertTrue(vs.Bool().noneable().is_noneable)
    self.assertIsNone(vs.Bool().noneable().default)
    self.assertFalse(vs.Bool().noneable(use_none_as_default=False).has_default)
    self.assertFalse(vs.Bool().noneable().noneable(False).is_noneable)
    self.assertFalse(vs.Bool().noneable().noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Bool()), 'Bool()')
    self.assertEqual(repr(vs.Bool(True)), 'Bool(default=True)')
    self.assertEqual(repr(vs.Bool(True).freeze()),
                     'Bool(default=True, frozen=True)')
    self.assertEqual(
        repr(vs.Bool().noneable()), 'Bool(default=None, noneable=True)')
    self.assertEqual(
        repr(vs.Bool(True).noneable()), 'Bool(default=True, noneable=True)')

  def test_annotation(self):
    self.assertEqual(vs.Bool().annotation, bool)
    self.assertEqual(vs.Bool().noneable().annotation, typing.Optional[bool])

  def test_eq(self):
    v = vs.Bool()
    self.assertEqual(v, v)

    self.assertEqual(vs.Bool(), vs.Bool())
    self.assertEqual(vs.Bool(True), vs.Bool(True))
    self.assertEqual(vs.Bool().noneable(), vs.Bool().noneable())
    self.assertNotEqual(vs.Bool(True), vs.Int())
    self.assertNotEqual(vs.Bool(True), vs.Bool())
    self.assertNotEqual(vs.Bool().noneable(), vs.Bool())

  def test_apply(self):
    self.assertTrue(vs.Bool().apply(True))
    self.assertIsNone(vs.Bool().noneable().apply(None))
    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'bool\'> but encountered '
        '<(type|class) \'int\'>.'):
      vs.Bool().apply(1)

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Bool().apply(None)

  def test_instantiation(self):
    self.assertTrue(vs.Bool()(True))
    self.assertFalse(vs.Bool()(False))
    self.assertIsNone(vs.Bool().noneable()())
    self.assertFalse(vs.Bool()())
    self.assertTrue(vs.Bool().freeze(True)(False))

  def test_is_compatible(self):
    v = vs.Bool()
    self.assertTrue(v.is_compatible(v))
    self.assertTrue(vs.Bool().is_compatible(vs.Bool()))
    self.assertTrue(vs.Bool().noneable().is_compatible(vs.Bool()))
    self.assertFalse(vs.Bool().is_compatible(vs.Bool().noneable()))
    self.assertFalse(vs.Bool().is_compatible(vs.Int()))

  def test_extend(self):
    # Child may change default value.
    self.assertEqual(vs.Bool(False).extend(vs.Bool(True)).default, False)

    # Child may make a parent default value not specified.
    self.assertTrue(vs.Bool().extend(vs.Bool(True)).default)

    # Child may extend a noneable base into non-noneable.
    self.assertFalse(vs.Bool().extend(vs.Bool().noneable()).is_noneable)

    # A frozen child may extend a enum with its value as candidate.
    self.assertEqual(
        vs.Bool().freeze(True).extend(vs.Enum(2, [2, True])),
        vs.Enum(True, [2, True]).freeze(),
    )

    # Child cannot extend a base with different type.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Bool().extend(vs.Int())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Bool().noneable().extend(vs.Bool())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* with incompatible frozen value'):
      vs.Bool().freeze(True).extend(vs.Enum(False, [2, False]))

  def test_freeze(self):
    self.assertFalse(vs.Bool().frozen)

    v = vs.Bool().freeze(True)
    self.assertTrue(v.frozen)
    self.assertTrue(v.default)
    self.assertTrue(v.apply(True))
    self.assertTrue(v.apply(typed_missing.MISSING_VALUE))
    with self.assertRaisesRegex(
        ValueError, 'Frozen field is not assignable.'):
      v.apply(False)

    v = vs.Bool(default=True).freeze()
    self.assertTrue(v.frozen)
    self.assertTrue(v.default)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Bool().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Bool().freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Bool())
    self.assert_json_conversion(vs.Bool(True))
    self.assert_json_conversion(vs.Bool(True).noneable())
    self.assert_json_conversion(vs.Bool().noneable().freeze(True))
    self.assert_json_conversion_key(vs.Bool(), 'pyglove.typing.Bool')

  def test_or(self):
    self.assertEqual(vs.Bool() | None, vs.Bool().noneable())
    self.assertEqual(None | vs.Bool(), vs.Bool().noneable())
    self.assertEqual(vs.Bool() | vs.Int(), vs.Union([vs.Bool(), vs.Int()]))


class StrTest(ValueSpecTest):
  """Tests for `Str`."""

  def test_generic(self):
    self.assertEqual(vs.Str['.*'], vs.Str(regex='.*'))
    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Str` requires 1 argument'
    ):
      _ = vs.Str[1, 2]

    with self.assertRaisesRegex(
        TypeError, 'first argument must be string or compiled pattern'
    ):
      _ = vs.Str[1]

  def test_value_type(self):
    self.assertEqual(vs.Str().value_type, str)

  def test_forward_refs(self):
    self.assertEqual(vs.Str().forward_refs, set())

  def test_type_resolved(self):
    self.assertTrue(vs.Str().type_resolved)

  def test_default(self):
    self.assertEqual(vs.Str().default, typed_missing.MISSING_VALUE)
    self.assertEqual(vs.Str('abc').default, 'abc')

  def test_noneable(self):
    self.assertFalse(vs.Str().is_noneable)
    self.assertTrue(vs.Str().noneable().is_noneable)
    self.assertIsNone(vs.Str().noneable().default)
    self.assertFalse(vs.Str().noneable(use_none_as_default=False).has_default)
    self.assertFalse(vs.Str().noneable().noneable(False).is_noneable)
    self.assertFalse(vs.Str().noneable().noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Str()), 'Str()')
    self.assertEqual(
        repr(vs.Str().noneable()), 'Str(default=None, noneable=True)')
    self.assertEqual(repr(vs.Str('a')), 'Str(default=\'a\')')
    self.assertEqual(repr(vs.Str('a').freeze()),
                     'Str(default=\'a\', frozen=True)')
    self.assertEqual(repr(vs.Str(regex='.*')), 'Str(regex=\'.*\')')

  def test_annotation(self):
    self.assertEqual(vs.Str().annotation, str)
    self.assertEqual(vs.Str().noneable().annotation, typing.Optional[str])

  def test_eq(self):
    v = vs.Str()
    self.assertEqual(v, v)
    self.assertEqual(vs.Str(), vs.Str())
    self.assertEqual(vs.Str().noneable(), vs.Str().noneable())
    self.assertEqual(vs.Str('a'), vs.Str('a'))
    self.assertEqual(vs.Str('a', '.*'), vs.Str('a', '.*'))
    self.assertEqual(vs.Str(regex='a.*'), vs.Str(regex='a.*'))
    self.assertNotEqual(vs.Str(), vs.Bool())
    self.assertNotEqual(vs.Str(), vs.Str().noneable())
    self.assertNotEqual(vs.Str('a'), vs.Str())
    self.assertNotEqual(vs.Str('a'), vs.Str('b'))
    self.assertNotEqual(vs.Str(), vs.Str(regex='.*'))
    self.assertNotEqual(vs.Str(regex='a'), vs.Str(regex='.*'))

  def test_instantiation(self):
    self.assertEqual(vs.Str()('abc'), 'abc')
    self.assertIsNone(vs.Str().noneable()())
    self.assertEqual(vs.Str()(), '')
    self.assertEqual(vs.Str().freeze('abc')('def'), 'abc')

  def test_apply(self):
    self.assertEqual(vs.Str().apply('a'), 'a')
    self.assertEqual(vs.Str(regex='a.*').apply('a1'), 'a1')
    with self.assertRaisesRegex(
        TypeError, 'Expect .*str.* but encountered <(type|class) \'dict\'>.'):
      vs.Str().apply({})

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Str().apply(None)

    with self.assertRaisesRegex(
        ValueError, 'String \'b\' does not match regular expression \'a.*\'.'):
      vs.Str(regex='a.*').apply('b')

  def test_is_compatible(self):
    self.assertTrue(vs.Str().is_compatible(vs.Str()))
    self.assertTrue(vs.Str().noneable().is_compatible(vs.Str()))
    self.assertTrue(vs.Str(regex='.*').is_compatible(vs.Str(regex='.*')))

    # This is a false-positive, but we don't have a good way to check the
    # compatibility of two regular expressions.
    self.assertTrue(vs.Str(regex='abc.*').is_compatible(vs.Str(regex='xyz.*')))
    self.assertFalse(vs.Str().is_compatible(vs.Str().noneable()))
    self.assertFalse(vs.Str().is_compatible(vs.Int()))

  def test_extend(self):
    # Child may make a parent default value not specified.
    self.assertEqual(
        vs.Str().extend(vs.Str('foo')).default,
        typed_missing.MISSING_VALUE)

    # Child without regular expression remain unchanged.
    self.assertEqual(
        vs.Str(regex='a.*').extend(vs.Str(regex='.*')).regex.pattern, 'a.*')

    # Child with regular expression remain unchanged.
    self.assertEqual(
        vs.Str(regex='a.*').extend(vs.Str(regex='.*')).regex.pattern, 'a.*')

    # Child may extend a noneable base into non-noneable.
    self.assertFalse(vs.Str().extend(vs.Str().noneable()).is_noneable)

    # A frozen child may extend a enum with its value as candidate.
    self.assertEqual(
        vs.Str().freeze('a').extend(vs.Enum(2, [2, 'a'])),
        vs.Enum('a', [2, 'a']).freeze(),
    )

    # Child cannot extend a base of different type.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Str().extend(vs.Int())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Str().noneable().extend(vs.Str())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* with incompatible frozen value'):
      vs.Str().freeze('b').extend(vs.Enum('a', ['a', False]))

  def test_freeze(self):
    self.assertFalse(vs.Str().frozen)

    v = vs.Str().freeze('foo')
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 'foo')
    self.assertEqual(v.apply('foo'), 'foo')
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), 'foo')
    with self.assertRaisesRegex(
        ValueError, 'Frozen field is not assignable.'):
      v.apply('bar')

    v = vs.Str(default='foo').freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 'foo')

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Str().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Str().freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Str())
    self.assert_json_conversion(vs.Str('a'))
    self.assert_json_conversion(vs.Str('a', '.*').noneable())
    self.assert_json_conversion(vs.Str().noneable().freeze('abc'))
    self.assert_json_conversion_key(vs.Str(), 'pyglove.typing.Str')

  def test_from_json_skips_regex_validation_on_default(self):
    evil_default = 'a' * 30 + '!'
    payload = {
        '_type': 'pyglove.typing.Str',
        'regex': '^(a+)+$',
        'default': evil_default,
    }
    start = time.monotonic()
    spec = utils.from_json(payload)
    elapsed = time.monotonic() - start
    self.assertLess(elapsed, 0.5)
    self.assertIsInstance(spec, vs.Str)
    self.assertEqual(spec.regex.pattern, '^(a+)+$')
    self.assertEqual(spec.default, evil_default)
    self.assertIsNone(utils.json_conversion.active_deserialization_scope())
    # Deserialized Str can be deep-copied and pickled, and enforces regex
    # after deserialization completes.
    copied = copy.deepcopy(spec)
    self.assertEqual(copied, spec)
    self.assertEqual(copied.apply('aaa'), 'aaa')
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      copied.apply('b')
    self.assertIsInstance(pickle.dumps(spec), bytes)

    # Deserialized Str still enforces regex on apply() and round-trips.
    roundtrip = utils.from_json(vs.Str(regex='^foo$', default='foo').to_json())
    self.assertEqual(roundtrip, vs.Str(regex='^foo$', default='foo'))
    self.assertEqual(roundtrip.apply('foo'), 'foo')
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      roundtrip.apply('bar')

    # In-process construction still validates default against regex.
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      vs.Str(regex='^foo$', default='bar')

  def test_from_json_edge_cases(self):
    # trusted=False still rejects pyglove.typing.Str.
    with self.assertRaisesRegex(TypeError, 'disallowed under trusted=False'):
      utils.from_json(
          {
              '_type': 'pyglove.typing.Str',
              'regex': '^(a+)+$',
              'default': 'a' * 30 + '!',
          },
          trusted=False,
      )

    # default=MISSING_VALUE (omitted and explicit).
    spec = utils.from_json({'_type': 'pyglove.typing.Str', 'regex': '^foo$'})
    self.assertEqual(spec.default, typed_missing.MISSING_VALUE)
    spec_explicit_missing = utils.from_json({
        '_type': 'pyglove.typing.Str',
        'regex': '^foo$',
        'default': utils.to_json(utils.MISSING_VALUE),
    })
    self.assertEqual(spec_explicit_missing.default, typed_missing.MISSING_VALUE)

    # is_noneable=True with default=None vs is_noneable=False.
    noneable_spec = utils.from_json({
        '_type': 'pyglove.typing.Str',
        'regex': '^foo$',
        'default': None,
        'is_noneable': True,
    })
    self.assertTrue(noneable_spec.is_noneable)
    self.assertIsNone(noneable_spec.default)
    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      utils.from_json({
          '_type': 'pyglove.typing.Str',
          'regex': '^foo$',
          'default': None,
          'is_noneable': False,
      })

    # frozen=True preserves frozen semantics without running regex on default.
    evil_default = 'a' * 30 + '!'
    start = time.monotonic()
    frozen_spec = utils.from_json({
        '_type': 'pyglove.typing.Str',
        'regex': '^(a+)+$',
        'default': evil_default,
        'frozen': True,
    })
    self.assertLess(time.monotonic() - start, 0.5)
    self.assertTrue(frozen_spec.frozen)
    self.assertEqual(frozen_spec.default, evil_default)
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      frozen_spec.apply('other')

    # Invalid non-str default still raises TypeError.
    with self.assertRaisesRegex(TypeError, 'Expect .*str.*'):
      utils.from_json({
          '_type': 'pyglove.typing.Str',
          'regex': '^foo$',
          'default': 123,
      })

    # Invalid regex syntax still raises re.error.
    with self.assertRaises(re.error):
      utils.from_json({
          '_type': 'pyglove.typing.Str',
          'regex': '[unclosed',
      })

    # Invalid non-str regex (both truthy and falsy) raises TypeError.
    for bad_regex in (123, False, 0, [], {}):
      with self.subTest(bad_regex=bad_regex):
        with self.assertRaises(TypeError):
          utils.from_json({
              '_type': 'pyglove.typing.Str',
              'regex': bad_regex,
          })

    # Empty regex string maps to None.
    self.assertIsNone(
        utils.from_json({'_type': 'pyglove.typing.Str', 'regex': ''}).regex
    )

    # Unexpected kwargs still raise TypeError.
    with self.assertRaises(TypeError):
      utils.from_json({
          '_type': 'pyglove.typing.Str',
          'unexpected_arg': 1,
      })

    # Guard resets cleanly after errors so in-process validation stays active.
    self.assertIsNone(utils.json_conversion.active_deserialization_scope())
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      vs.Str(regex='^foo$', default='bar')

  def test_from_json_nested_container_regex_defaults(self):
    evil_str = 'a' * 30 + '!'
    evil_str_spec = {'_type': 'pyglove.typing.Str', 'regex': '^(a+)+$'}
    evil_strkey_schema = {
        '_type': 'pyglove.typing.Schema',
        'fields': [{
            '_type': 'pyglove.typing.Field',
            'key_spec': {'_type': 'pyglove.typing.StrKey', 'regex': '^(a+)+$'},
            'value_spec': {'_type': 'pyglove.typing.Int'},
        }],
        'allow_nonconst_keys': True,
    }
    payloads = {
        'list_of_str': {
            '_type': 'pyglove.typing.List',
            'element_value': evil_str_spec,
            'default': [evil_str],
        },
        'tuple_of_str': {
            '_type': 'pyglove.typing.Tuple',
            'element_values': evil_str_spec,
            'default': ['__tuple__', evil_str],
        },
        'union_with_str': {
            '_type': 'pyglove.typing.Union',
            'candidates': [{'_type': 'pyglove.typing.Int'}, evil_str_spec],
            'default': evil_str,
        },
        'dict_with_str_explicit_default': {
            '_type': 'pyglove.typing.Dict',
            'schema': {
                '_type': 'pyglove.typing.Schema',
                'fields': [{
                    '_type': 'pyglove.typing.Field',
                    'key_spec': {
                        '_type': 'pyglove.typing.ConstStrKey',
                        'text': 'x',
                    },
                    'value_spec': evil_str_spec,
                }],
            },
            'default': {'x': evil_str},
        },
        'dict_with_str_generated_default': {
            '_type': 'pyglove.typing.Dict',
            'schema': {
                '_type': 'pyglove.typing.Schema',
                'fields': [{
                    '_type': 'pyglove.typing.Field',
                    'key_spec': {
                        '_type': 'pyglove.typing.ConstStrKey',
                        'text': 'x',
                    },
                    'value_spec': {
                        '_type': 'pyglove.typing.Str',
                        'regex': '^(a+)+$',
                        'default': evil_str,
                    },
                }],
            },
        },
        'dict_with_strkey': {
            '_type': 'pyglove.typing.Dict',
            'schema': evil_strkey_schema,
            'default': {evil_str: 1},
        },
        'list_of_dict_with_strkey': {
            '_type': 'pyglove.typing.List',
            'element_value': {
                '_type': 'pyglove.typing.Dict',
                'schema': evil_strkey_schema,
            },
            'default': [{evil_str: 1}],
        },
        'list_of_type_args_str': {
            '_type': 'pyglove.typing.List',
            'element_value': {
                '_type': 'type',
                'name': 'pyglove.core.typing.value_specs.Str',
                'args': ['__tuple__', '^(a+)+$'],
            },
            'default': [evil_str],
        },
    }
    for name, payload in payloads.items():
      with self.subTest(name=name):
        start = time.monotonic()
        spec = utils.from_json(copy.deepcopy(payload))
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIsInstance(spec, class_schema.ValueSpec)
        self.assertIsNone(utils.json_conversion.active_deserialization_scope())

    # Deserialized Dict with StrKey still enforces StrKey regex on apply(),
    # round-trips cleanly, and rejects non-dict defaults.
    dict_spec = vs.Dict([(ks.StrKey('^foo.*$'), vs.Int())], default={'foo1': 1})
    restored_dict_spec = utils.from_json(dict_spec.to_json())
    self.assertEqual(restored_dict_spec, dict_spec)
    self.assertEqual(restored_dict_spec.apply({'foo2': 2}), {'foo2': 2})
    with self.assertRaises(KeyError):
      restored_dict_spec.apply({'bar': 2})
    with self.assertRaisesRegex(TypeError, 'Expect .*dict.*'):
      utils.from_json({
          '_type': 'pyglove.typing.Dict',
          'schema': copy.deepcopy(evil_strkey_schema),
          'default': 123,
      })

    # Single-StrKey Dict still fills ConstStrKey defaults, resolves
    # MISSING_VALUE, converts types, validates values, and rejects non-str keys.
    single_strkey_schema = {
        '_type': 'pyglove.typing.Schema',
        'fields': [
            {
                '_type': 'pyglove.typing.Field',
                'key_spec': {
                    '_type': 'pyglove.typing.ConstStrKey',
                    'text': 'x',
                },
                'value_spec': {'_type': 'pyglove.typing.Int', 'default': 42},
            },
            {
                '_type': 'pyglove.typing.Field',
                'key_spec': {
                    '_type': 'pyglove.typing.ConstStrKey',
                    'text': 'f',
                },
                'value_spec': {'_type': 'pyglove.typing.Float'},
            },
            {
                '_type': 'pyglove.typing.Field',
                'key_spec': {
                    '_type': 'pyglove.typing.StrKey',
                    'regex': '^foo.*$',
                },
                'value_spec': {'_type': 'pyglove.typing.Int'},
            },
        ],
        'allow_nonconst_keys': True,
    }
    restored_single = utils.from_json({
        '_type': 'pyglove.typing.Dict',
        'schema': copy.deepcopy(single_strkey_schema),
        'default': {'f': 1, 'foo1': 2},
    })
    self.assertEqual(restored_single.default, {'x': 42, 'f': 1.0, 'foo1': 2})
    self.assertIsInstance(restored_single.default['f'], float)
    restored_missing = utils.from_json({
        '_type': 'pyglove.typing.Dict',
        'schema': copy.deepcopy(single_strkey_schema),
        'default': {
            'x': utils.to_json(utils.MISSING_VALUE),
            'f': 1.5,
            'foo1': 2,
        },
    })
    self.assertEqual(restored_missing.default['x'], 42)
    with self.assertRaises(TypeError):
      utils.from_json({
          '_type': 'pyglove.typing.Dict',
          'schema': copy.deepcopy(single_strkey_schema),
          'default': {'x': 'wrong', 'f': 1.0, 'foo1': 2},
      })
    with self.assertRaises(TypeError):
      utils.from_json({
          '_type': 'pyglove.typing.Dict',
          'schema': copy.deepcopy(single_strkey_schema),
          'default': {'f': 1.0, 'foo1': 'wrong'},
      })
    with self.assertRaises(KeyError):
      utils.from_json({
          '_type': 'pyglove.typing.Dict',
          'schema': copy.deepcopy(single_strkey_schema),
          'default': {1: 2},
      })

    # Multi-StrKey Dict round-trips cleanly, fills ConstStrKey defaults,
    # validates ConstStrKey types, rejects non-str keys, and enforces both
    # StrKeys on post-load apply().
    multi_spec = vs.Dict(
        [
            ('x', vs.Int(default=42)),
            (ks.StrKey('^foo.*$'), vs.Int()),
            (ks.StrKey('^bar.*$'), vs.Str()),
        ],
        default={'foo1': 1, 'bar1': 'hi'},
    )
    restored_multi = utils.from_json(multi_spec.to_json())
    self.assertEqual(restored_multi, multi_spec)
    self.assertEqual(restored_multi.default, {'x': 42, 'foo1': 1, 'bar1': 'hi'})
    self.assertEqual(
        restored_multi.apply({'foo2': 2, 'bar2': 'ok'}),
        {'x': 42, 'foo2': 2, 'bar2': 'ok'},
    )
    with self.assertRaises(KeyError):
      restored_multi.apply({'baz': 1})
    with self.assertRaises(TypeError):
      restored_multi.apply({'foo2': 'not_int'})
    # Missing ConstStrKey default still filled and non-str keys still rejected.
    multi_json = multi_spec.to_json()
    multi_json['default'] = {'foo1': 1, 'bar1': 'hi'}
    restored_multi_partial = utils.from_json(copy.deepcopy(multi_json))
    self.assertEqual(
        restored_multi_partial.default, {'x': 42, 'foo1': 1, 'bar1': 'hi'}
    )
    multi_json_bad_const = multi_spec.to_json()
    multi_json_bad_const['default'] = {'x': 'wrong', 'foo1': 1}
    with self.assertRaises(TypeError):
      utils.from_json(multi_json_bad_const)
    multi_json_bad_key = multi_spec.to_json()
    multi_json_bad_key['default'] = {1: 2}
    with self.assertRaises(KeyError):
      utils.from_json(multi_json_bad_key)

    # Multi-StrKey dynamic keys still fill nested defaults, apply candidate
    # field types, and reject values accepted by no candidate field.
    nested_multi_spec = vs.Dict([
        (ks.StrKey('^a.*$'), vs.Dict([('x', vs.Int(default=5))])),
        (ks.StrKey('^b.*$'), vs.Str()),
    ])
    list_multi_schema = nested_multi_spec.to_json()
    restored_list_multi = utils.from_json({
        '_type': 'pyglove.typing.List',
        'element_value': copy.deepcopy(list_multi_schema),
        'default': [{'a1': {}}],
    })
    self.assertEqual(restored_list_multi.default, [{'a1': {'x': 5}}])

    restored_list_multi_b = utils.from_json({
        '_type': 'pyglove.typing.List',
        'element_value': copy.deepcopy(list_multi_schema),
        'default': [{'b1': 'hello'}],
    })
    self.assertEqual(restored_list_multi_b.default, [{'b1': 'hello'}])

    for bad_elem in (
        {'b1': 7},
        {'zzz': 1},
        {'a1': {'unknown_nested': 1}},
    ):
      with self.subTest(bad_elem=bad_elem):
        with self.assertRaises((TypeError, KeyError)):
          utils.from_json({
              '_type': 'pyglove.typing.List',
              'element_value': copy.deepcopy(list_multi_schema),
              'default': [bad_elem],
          })

    # Dict's own default rejects dynamic values accepted by no candidate field.
    two_int_strkeys = vs.Dict([
        (ks.StrKey('^a.*$'), vs.Int()),
        (ks.StrKey('^b.*$'), vs.Int()),
    ]).to_json()
    two_int_strkeys['default'] = {'a1': 'not-int'}
    with self.assertRaises(TypeError):
      utils.from_json(two_int_strkeys)

    # Multi-StrKey backtracking payload still completes quickly during load.
    evil_multi_strkey_payload = {
        '_type': 'pyglove.typing.Dict',
        'schema': {
            '_type': 'pyglove.typing.Schema',
            'fields': [
                {
                    '_type': 'pyglove.typing.Field',
                    'key_spec': {
                        '_type': 'pyglove.typing.StrKey',
                        'regex': '^(a+)+$',
                    },
                    'value_spec': {'_type': 'pyglove.typing.Int'},
                },
                {
                    '_type': 'pyglove.typing.Field',
                    'key_spec': {
                        '_type': 'pyglove.typing.StrKey',
                        'regex': '^(b+)+$',
                    },
                    'value_spec': {
                        '_type': 'pyglove.typing.Str',
                        'regex': '^(c+)+$',
                    },
                },
            ],
            'allow_nonconst_keys': True,
        },
        'default': {evil_str: 'c' * 30 + '!'},
    }
    start = time.monotonic()
    restored_evil_multi = utils.from_json(evil_multi_strkey_payload)
    self.assertLess(time.monotonic() - start, 0.5)
    self.assertIsInstance(restored_evil_multi, vs.Dict)

  def test_deserialization_scope_closed_in_copied_context(self):
    # Context copied during deserialization_scope() must not skip regexes
    # after the scope closes.
    with utils.json_conversion.deserialization_scope():
      spec = utils.from_json({
          '_type': 'pyglove.typing.Str',
          'regex': '^[a-z]+$',
          'default': 'ABC',
      })
      str_key = utils.from_json({
          '_type': 'pyglove.typing.StrKey',
          'regex': '^[a-z]+$',
      })
      copied_ctx = contextvars.copy_context()

    self.assertIsNone(
        copied_ctx.run(utils.json_conversion.active_deserialization_scope)
    )
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      copied_ctx.run(spec.apply, 'ABC')
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      copied_ctx.run(copy.deepcopy(spec).apply, 'ABC')
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      copied_ctx.run(vs.Str().extend(spec).apply, 'ABC')
    self.assertFalse(copied_ctx.run(str_key.match, 'ABC'))

    # Re-entering deserialization_scope() or utils.from_json() inside a
    # captured context starts a fresh scope and does not reopen the closed one.
    def _reenter_and_apply():
      with utils.json_conversion.deserialization_scope():
        spec.apply('ABC')

    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      copied_ctx.run(_reenter_and_apply)

    # Also verify scope captured directly inside utils.from_json() (fast path).
    captured = []

    class _CaptureContext(utils.JSONConvertible):
      auto_register = False

      def to_json(self, **kwargs):
        return self.to_json_dict({}, **kwargs)

      @classmethod
      def from_json(cls, json_value, **kwargs):
        del json_value, kwargs
        captured.append(contextvars.copy_context())
        return cls()

    with utils.JSONConvertible.load_types_for_deserialization(_CaptureContext):
      loaded = utils.from_json({
          'spec': {
              '_type': 'pyglove.typing.Str',
              'regex': '^[a-z]+$',
              'default': 'ABC',
          },
          'capture': {'_type': _CaptureContext.__name__},
      })
    self.assertEqual(len(captured), 1)
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      captured[0].run(loaded['spec'].apply, 'ABC')
    # In-process container construction still validates regexes.
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      vs.List(vs.Str(regex='^foo$'), default=['bar'])
    with self.assertRaises(KeyError):
      vs.Dict([(ks.StrKey('^foo$'), vs.Int())], default={'bar': 1})


class IntTest(ValueSpecTest):
  """Tests for `Int`."""

  def test_generic(self):
    self.assertEqual(vs.Int[0, None], vs.Int(min_value=0, max_value=None))
    self.assertEqual(vs.Int[None, 0], vs.Int(min_value=None, max_value=0))
    self.assertEqual(vs.Int[0, 100], vs.Int(min_value=0, max_value=100))

    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Int` requires 2 arguments'
    ):
      _ = vs.Int[1]

  def test_value_type(self):
    self.assertEqual(vs.Int().value_type, int)

  def test_forward_refs(self):
    self.assertEqual(vs.Int().forward_refs, set())

  def test_type_resolved(self):
    self.assertTrue(vs.Int().type_resolved)

  def test_default(self):
    self.assertEqual(vs.Int().default, typed_missing.MISSING_VALUE)
    self.assertEqual(vs.Int(1).default, 1)

  def test_noneable(self):
    self.assertFalse(vs.Int().is_noneable)
    self.assertTrue(vs.Int().noneable().is_noneable)
    self.assertIsNone(vs.Int().noneable().default)
    self.assertFalse(vs.Int().noneable(use_none_as_default=False).has_default)
    self.assertFalse(vs.Int().noneable().noneable(False).is_noneable)
    self.assertFalse(vs.Int().noneable().noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Int()), 'Int()')
    self.assertEqual(repr(vs.Int(1)), 'Int(default=1)')
    self.assertEqual(repr(vs.Int(1).freeze()),
                     'Int(default=1, frozen=True)')
    self.assertEqual(
        repr(vs.Int().noneable()), 'Int(default=None, noneable=True)')
    self.assertEqual(
        repr(vs.Int(1).noneable()), 'Int(default=1, noneable=True)')
    self.assertEqual(
        repr(vs.Int(min_value=0, max_value=1)), 'Int(min=0, max=1)')

  def test_annotation(self):
    self.assertEqual(vs.Int().annotation, int)
    self.assertEqual(vs.Int().noneable().annotation, typing.Optional[int])

  def test_eq(self):
    v = vs.Int()
    self.assertEqual(v, v)
    self.assertEqual(vs.Int(), vs.Int())
    self.assertEqual(vs.Int().noneable(), vs.Int().noneable())
    self.assertEqual(vs.Int(1), vs.Int(1))
    self.assertEqual(vs.Int(min_value=0, max_value=1),
                     vs.Int(min_value=0, max_value=1))
    self.assertNotEqual(vs.Int(), vs.Bool())
    self.assertNotEqual(vs.Int(), vs.Int().noneable())
    self.assertNotEqual(vs.Int(1), vs.Int())
    self.assertNotEqual(vs.Int(1), vs.Int(2))
    self.assertNotEqual(vs.Int(1, min_value=1), vs.Int(1))
    self.assertNotEqual(vs.Int(1, max_value=1), vs.Int(1))
    self.assertNotEqual(vs.Int(min_value=0), vs.Int())
    self.assertNotEqual(vs.Int(max_value=0), vs.Int())
    self.assertNotEqual(vs.Int(min_value=0), vs.Int(min_value=1))
    self.assertNotEqual(vs.Int(max_value=0), vs.Int(max_value=1))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        ValueError, '"max_value" must be equal or greater than "min_value".'):
      vs.Int(min_value=1, max_value=0)

  def test_instantiation(self):
    self.assertEqual(vs.Int()(1), 1)
    self.assertEqual(vs.Int()(), 0)
    self.assertIsNone(vs.Int().noneable()())
    self.assertEqual(vs.Int().freeze(1)(0), 1)
    with self.assertRaisesRegex(
        ValueError, 'Value .* is out of range'
    ):
      vs.Int(min_value=1)()

  def test_apply(self):
    self.assertEqual(vs.Int().apply(1), 1)
    self.assertEqual(vs.Int(min_value=1, max_value=1).apply(1), 1)

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Int().apply(None)

    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'int\'> but encountered '
        '<(type|class) \'float\'>.'):
      vs.Int().apply(1.0)

    with self.assertRaisesRegex(
        ValueError, 'Value -1 is out of range \\(min=0, max=None\\)'):
      vs.Int(min_value=0).apply(-1)

    with self.assertRaisesRegex(
        ValueError, 'Value 1 is out of range \\(min=None, max=0\\)'):
      vs.Int(max_value=0).apply(1)

  def test_is_compatible(self):
    self.assertTrue(vs.Int().is_compatible(vs.Int()))
    self.assertTrue(vs.Int().noneable().is_compatible(vs.Int()))
    self.assertTrue(vs.Int().is_compatible(vs.Int(min_value=1)))
    self.assertTrue(vs.Int().is_compatible(vs.Int(max_value=1)))
    self.assertTrue(
        vs.Int(min_value=1, max_value=10).is_compatible(
            vs.Int(min_value=2, max_value=10)))
    self.assertFalse(vs.Int().is_compatible(vs.Int().noneable()))
    self.assertFalse(vs.Int().is_compatible(vs.Bool()))
    self.assertFalse(vs.Int(min_value=1).is_compatible(vs.Int()))
    self.assertFalse(
        vs.Int(min_value=2, max_value=5).is_compatible(
            vs.Int(min_value=2, max_value=10)))

  def test_extend(self):
    # Child without constraints will inheirt constraints.
    self.assertEqual(vs.Int().extend(vs.Int(min_value=0, max_value=1)),
                     vs.Int(min_value=0, max_value=1))

    # Child extends base with constraints will intersect valid range.
    self.assertEqual(
        vs.Int(min_value=2, max_value=5).extend(
            vs.Int(min_value=2, max_value=6)
        ),
        vs.Int(min_value=2, max_value=5),
    )

    # Child may extend a noneable base into non-noneable.
    self.assertFalse(vs.Int().extend(vs.Int().noneable()).is_noneable)

    # Child may extend a union that has the same type.
    self.assertEqual(
        vs.Int().extend(vs.Union([vs.Int(min_value=1), vs.Bool()])),
        vs.Int(min_value=1),
    )

    # A frozen child may extend a enum with its value as candidate.
    self.assertEqual(
        vs.Int().freeze(2).extend(vs.Enum(2, [2, 'a'])),
        vs.Enum(2, [2, 'a']).freeze(),
    )

    with self.assertRaisesRegex(TypeError,
                                '.* cannot extend .*: incompatible type.'):
      vs.Int().extend(vs.Bool())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Int().noneable().extend(vs.Int())

    # Child with wider range cannot extend a base with narrower range.
    with self.assertRaisesRegex(TypeError,
                                '.* cannot extend .*: min_value is smaller'):
      vs.Int(min_value=0).extend(vs.Int(min_value=1))

    with self.assertRaisesRegex(TypeError,
                                '.* cannot extend .*: max_value is larger'):
      vs.Int(max_value=1).extend(vs.Int(max_value=0))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: '
        'min_value .* is greater than max_value .* after extension'):
      vs.Int(max_value=1).extend(vs.Int(min_value=5))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: '
        'min_value .* is greater than max_value .* after extension'):
      vs.Int(min_value=1).extend(vs.Int(max_value=0))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: no compatible type found in Union.'):
      vs.Int().extend(vs.Union([vs.Bool(), vs.Str()]))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* with incompatible frozen value'):
      vs.Int().freeze(1).extend(vs.Enum('a', ['a', False]))

  def test_freeze(self):
    self.assertFalse(vs.Int().frozen)

    v = vs.Int().freeze(1)
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 1)
    self.assertEqual(v.apply(1), 1)
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), 1)
    with self.assertRaisesRegex(
        ValueError, 'Frozen field is not assignable.'):
      v.apply(2)

    v = vs.Int(default=1).freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 1)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Int().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Int().freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Int())
    self.assert_json_conversion(vs.Int(1))
    self.assert_json_conversion(vs.Int(min_value=1).noneable())
    self.assert_json_conversion(vs.Int(max_value=2).noneable())
    self.assert_json_conversion(vs.Int(min_value=1, max_value=2).freeze(1))
    self.assert_json_conversion_key(vs.Int(), 'pyglove.typing.Int')


class FloatTest(ValueSpecTest):
  """Tests for `Float`."""

  def test_generic(self):
    self.assertEqual(vs.Float[0, None], vs.Float(min_value=0, max_value=None))
    self.assertEqual(vs.Float[None, 0], vs.Float(min_value=None, max_value=0))
    self.assertEqual(vs.Float[0, 100], vs.Float(min_value=0, max_value=100))

    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Float` requires 2 arguments'
    ):
      _ = vs.Float[1]

  def test_value_type(self):
    self.assertEqual(vs.Float().value_type, float)

  def test_forward_refs(self):
    self.assertEqual(vs.Float().forward_refs, set())

  def test_type_resolved(self):
    self.assertTrue(vs.Float().type_resolved)

  def test_default(self):
    self.assertEqual(vs.Float().default, typed_missing.MISSING_VALUE)
    self.assertEqual(vs.Float(1.0).default, 1.0)

  def test_noneable(self):
    self.assertFalse(vs.Float().is_noneable)
    self.assertTrue(vs.Float().noneable().is_noneable)
    self.assertIsNone(vs.Float().noneable().default)
    self.assertFalse(vs.Float().noneable(use_none_as_default=False).has_default)
    self.assertFalse(vs.Float().noneable().noneable(False).is_noneable)
    self.assertFalse(vs.Float().noneable().noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(str(vs.Float()), 'Float()')
    self.assertEqual(
        repr(vs.Float().noneable()), 'Float(default=None, noneable=True)')
    self.assertEqual(
        repr(vs.Float(1.0).freeze()), 'Float(default=1.0, frozen=True)')
    self.assertEqual(
        repr(vs.Float(1.0).noneable()), 'Float(default=1.0, noneable=True)')
    self.assertEqual(
        repr(vs.Float(default=1., min_value=0., max_value=1.).noneable()),
        'Float(default=1.0, min=0.0, max=1.0, noneable=True)')

  def test_annotation(self):
    self.assertEqual(vs.Float().annotation, float)
    self.assertEqual(vs.Float().noneable().annotation,
                     typing.Optional[float])

  def test_eq(self):
    f = vs.Float()
    self.assertEqual(f, f)
    self.assertEqual(vs.Float(), vs.Float())
    self.assertEqual(vs.Float().noneable(), vs.Float().noneable())
    self.assertEqual(vs.Float(1.), vs.Float(1.))
    self.assertEqual(
        vs.Float(min_value=0., max_value=1.),
        vs.Float(min_value=0., max_value=1.))
    self.assertNotEqual(vs.Float(), vs.Int())
    self.assertNotEqual(vs.Float(), vs.Float().noneable())
    self.assertNotEqual(vs.Float(1.), vs.Float())
    self.assertNotEqual(vs.Float(1.), vs.Float(2.))
    self.assertNotEqual(vs.Float(1., min_value=1.), vs.Float(1.))
    self.assertNotEqual(vs.Float(1., max_value=1.), vs.Float(1.))
    self.assertNotEqual(vs.Float(min_value=0.), vs.Float())
    self.assertNotEqual(vs.Float(max_value=0.), vs.Float())
    self.assertNotEqual(vs.Float(min_value=0.), vs.Float(min_value=1.))
    self.assertNotEqual(vs.Float(max_value=0.), vs.Float(max_value=1.))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        ValueError, '"max_value" must be equal or greater than "min_value".'):
      vs.Float(min_value=1., max_value=0.)

  def test_instantiation(self):
    self.assertEqual(vs.Float()(1), 1.0)
    self.assertEqual(vs.Float()(), 0.0)
    self.assertIsNone(vs.Float().noneable()())
    self.assertEqual(vs.Float().freeze(1.0)(0), 1.0)
    with self.assertRaisesRegex(
        ValueError, 'Value .* is out of range'
    ):
      vs.Float(min_value=1)()

  def test_apply(self):
    self.assertEqual(vs.Float().apply(1.), 1.)
    self.assertEqual(vs.Float().apply(1), 1.)
    self.assertEqual(vs.Float(min_value=1., max_value=1.).apply(1.), 1.)

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Float().apply(None)

    with self.assertRaisesRegex(
        ValueError, 'Value -1.0 is out of range \\(min=0.0, max=None\\).'):
      vs.Float(min_value=0.).apply(-1.)

    with self.assertRaisesRegex(
        ValueError, 'Value 1.0 is out of range \\(min=None, max=0.0\\).'):
      vs.Float(max_value=0.).apply(1.)

  def test_apply_nan(self):
    self.assertTrue(math.isnan(vs.Float().apply(float('nan'))))

    for spec in (
        vs.Float(min_value=0.),
        vs.Float(max_value=1.),
        vs.Float(min_value=0., max_value=1.),
    ):
      with self.assertRaisesRegex(ValueError, 'Value nan is out of range'):
        spec.apply(float('nan'))

  def test_nan_bound(self):
    nan = float('nan')
    for name, kwargs in (
        ('min_value', dict(min_value=nan)),
        ('max_value', dict(max_value=nan)),
        ('min_value', dict(min_value=nan, max_value=1.)),
        ('max_value', dict(min_value=0., max_value=nan)),
    ):
      with self.assertRaisesRegex(ValueError, f'"{name}" must not be NaN'):
        vs.Float(**kwargs)

    inf = float('inf')
    self.assertEqual(vs.Float(min_value=-inf, max_value=inf).apply(inf), inf)

  def test_is_compatible(self):
    self.assertTrue(vs.Float().is_compatible(vs.Float()))
    self.assertTrue(vs.Float().noneable().is_compatible(vs.Float()))
    self.assertTrue(vs.Float().is_compatible(vs.Float(min_value=1.)))
    self.assertTrue(vs.Float().is_compatible(vs.Float(max_value=1.)))
    self.assertTrue(
        vs.Float(min_value=1., max_value=10.).is_compatible(
            vs.Float(min_value=2., max_value=10.)))
    self.assertFalse(vs.Float().is_compatible(vs.Float().noneable()))
    self.assertFalse(vs.Float().is_compatible(vs.Bool()))
    self.assertFalse(vs.Float(min_value=1).is_compatible(vs.Float()))
    self.assertFalse(
        vs.Float(min_value=2, max_value=5).is_compatible(
            vs.Float(min_value=2, max_value=10)))

  def test_extend(self):
    # Child without constraints will inheirt constraints.
    self.assertEqual(
        vs.Float().extend(vs.Float(min_value=0., max_value=1.)),
        vs.Float(min_value=0., max_value=1.))

    # Child extends base with constraints will intersect valid range.
    self.assertEqual(
        vs.Float(min_value=3.).extend(
            vs.Float(min_value=2., max_value=6.)),
        vs.Float(min_value=3., max_value=6.))

    # Child may extend a noneable base into non-noneable.
    self.assertFalse(vs.Float().extend(vs.Float().noneable()).is_noneable)

    # A frozen child may extend a enum with its value as candidate.
    self.assertEqual(
        vs.Float().freeze(2.5).extend(vs.Enum(2.5, [2.5, 'a'])),
        vs.Enum(2.5, [2.5, 'a']).freeze(),
    )

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Float().extend(vs.Int())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Float().noneable().extend(vs.Float())

    # Child with wider range cannot extend a base with narrower range.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: min_value is smaller'):
      vs.Float(min_value=0.).extend(vs.Float(min_value=1.))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: max_value is larger'):
      vs.Float(max_value=1.).extend(vs.Float(max_value=0.))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: '
        'min_value .* is greater than max_value .* after extension'):
      vs.Float(max_value=1.).extend(vs.Float(min_value=5.))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: '
        'min_value .* is greater than max_value .* after extension'):
      vs.Float(min_value=1.).extend(vs.Float(max_value=0.))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* with incompatible frozen value'):
      vs.Float().freeze(1.0).extend(vs.Enum('a', ['a', False]))

  def test_freeze(self):
    self.assertFalse(vs.Float().frozen)

    v = vs.Float().freeze(1.0)
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 1.0)
    self.assertEqual(v.apply(1.0), 1.0)
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), 1.0)
    with self.assertRaisesRegex(
        ValueError, 'Frozen field is not assignable.'):
      v.apply(2.0)

    v = vs.Float(default=1.0).freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 1.0)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Float().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Float().freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Float())
    self.assert_json_conversion(vs.Float(1.0))
    self.assert_json_conversion(vs.Float(min_value=1.0).noneable())
    self.assert_json_conversion(vs.Float(max_value=2.0).noneable())
    self.assert_json_conversion(
        vs.Float(min_value=1.0, max_value=2.0).freeze(1.0)
    )
    self.assert_json_conversion_key(vs.Float(), 'pyglove.typing.Float')


class EnumTest(ValueSpecTest):
  """Tests for `Enum`."""

  def test_generic(self):
    self.assertEqual(vs.Enum['a', 'b', 'c'],
                     vs.Enum(vs.MISSING_VALUE, ['a', 'b', 'c']))
    self.assertEqual(vs.Enum['a', 'b', 'c'].set_default('b'),
                     vs.Enum('b', ['a', 'b', 'c']))

    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Enum` requires at least 2 arguments'
    ):
      _ = vs.Enum['a']

  def test_value_type(self):
    self.assertEqual(vs.Enum('a', ['a', None]).value_type, str)
    self.assertEqual(vs.Enum(1, [1, None]).value_type, int)

    class A:
      pass

    class B(A):
      pass

    class C:
      pass

    a = A()
    b1 = B()
    b2 = B()
    c = C()
    self.assertEqual(vs.Enum(a, [a, b1, None]).value_type, A)
    self.assertEqual(vs.Enum(b1, [b1, b2]).value_type, B)
    self.assertIsNone(vs.Enum(a, [a, b1, c]).value_type)

  def test_forward_refs(self):
    self.assertEqual(vs.Enum('a', ['a', None]).forward_refs, set())

  def test_type_resolved(self):
    self.assertTrue(vs.Enum('a', ['a', None]).type_resolved)

  def test_default(self):
    self.assertEqual(vs.Enum('a', ['a', 'b']).default, 'a')
    self.assertEqual(vs.Enum('a', ['a']).noneable().default, 'a')
    self.assertIsNone(vs.Enum(None, [None, 'a']).default)

  def test_noneable(self):
    self.assertFalse(vs.Enum('a', ['a', 'b']).is_noneable)
    self.assertTrue(vs.Enum('a', ['a', 'b', None]).is_noneable)
    self.assertEqual(
        vs.Enum('a', ['a', 'b']).noneable(),
        vs.Enum('a', ['a', 'b', None]))
    self.assertEqual(
        vs.Enum('a', ['a', 'b']).noneable().default,
        'a'
    )
    self.assertEqual(
        vs.Enum('a', ['a', None]).noneable(False),
        vs.Enum('a', ['a'])
    )
    self.assertEqual(
        vs.Enum(None, [None, 'a']).noneable(False),
        vs.Enum(typed_missing.MISSING_VALUE, ['a'])
    )

  def test_repr(self):
    self.assertEqual(
        repr(vs.Enum('a', ['a', 'b', 'c'])),
        'Enum(default=\'a\', values=[\'a\', \'b\', \'c\'])')

    self.assertEqual(
        repr(vs.Enum('a', ['a', 'b', 'c']).freeze()),
        'Enum(default=\'a\', values=[\'a\', \'b\', \'c\'], frozen=True)')

  def test_annotation(self):
    self.assertEqual(vs.Enum('a', ['a', 'b']).annotation, str)
    self.assertEqual(vs.Enum('a', ['a', None]).annotation, typing.Optional[str])
    self.assertEqual(vs.Enum(1, [1, 2]).annotation, int)
    self.assertEqual(vs.Enum(1, [1, None]).annotation, typing.Optional[int])
    self.assertEqual(vs.Enum(1, [1, 'foo']).annotation, typing.Any)

  def test_eq(self):
    e = vs.Enum('a', ['a', 'b'])
    self.assertEqual(e, e)
    self.assertEqual(vs.Enum('a', ['a']), vs.Enum('a', ['a']))
    self.assertEqual(vs.Enum('a', ['a']).noneable(), vs.Enum('a', ['a', None]))
    self.assertNotEqual(vs.Enum('a', ['a']), vs.Int())
    self.assertNotEqual(vs.Enum('a', ['a']), vs.Enum('a', ['a', 'b']))
    self.assertNotEqual(
        vs.Enum('a', ['a', 'b']), vs.Enum('b', ['a', 'b']))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        ValueError, 'Values for Enum should be a non-empty list.'):
      vs.Enum(None, [])

    with self.assertRaisesRegex(
        ValueError, 'Enum default value \'a\' is not in candidate list.'):
      vs.Enum('a', ['b'])

  def test_instantiation(self):
    self.assertEqual(vs.Enum(1, [1, 2, 3])(), 1)
    self.assertEqual(vs.Enum(1, [1, 2, 3])(2), 2)
    self.assertEqual(vs.Enum(1, [1, 2, 3]).freeze(2)(3), 2)

  def test_apply(self):
    self.assertEqual(vs.Enum('a', ['a']).apply('a'), 'a')
    self.assertIsNone(vs.Enum('a', ['a', None]).apply(None))

    with self.assertRaisesRegex(
        TypeError, 'Expect .* but encountered <(type|class) \'int\'>'):
      vs.Enum('a', ['a']).apply(1)

    with self.assertRaisesRegex(
        ValueError, 'Value \'b\' is not in candidate list'):
      vs.Enum('a', ['a']).apply('b')

  def test_is_compatible(self):
    self.assertTrue(
        vs.Enum(0, [0, 1]).is_compatible(vs.Enum(0, [0, 1])))
    self.assertTrue(vs.Enum(0, [0, 1]).is_compatible(vs.Enum(0, [0])))
    self.assertTrue(vs.Enum(0, [0, 'a']).is_compatible(vs.Int().freeze(0)))
    self.assertTrue(vs.Enum(0, [0, 'a']).is_compatible(vs.Str().freeze('a')))
    self.assertFalse(vs.Enum(0, [0]).is_compatible(vs.Enum(0, [0, 1])))
    self.assertFalse(vs.Enum(0, [0]).is_compatible(vs.Int()))

  def test_extend(self):
    self.assertEqual(
        vs.Enum('a', ['a']).extend(vs.Enum('b', ['a', 'b'])),
        vs.Enum('a', ['a']))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: \'b\' is not an acceptable value.'):
      vs.Enum('a', ['a', 'b']).extend(vs.Enum('a', ['a']))

  def test_freeze(self):
    self.assertFalse(vs.Enum('a', ['a', 'b']).frozen)

    v = vs.Enum('a', ['a', 'b', 'c']).freeze('b')
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 'b')
    self.assertEqual(v.apply('b'), 'b')
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), 'b')
    with self.assertRaisesRegex(
        ValueError, 'Frozen field is not assignable.'):
      v.apply('a')

    v = vs.Enum('a', ['a', 'b', 'c']).freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 'a')

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Enum('c', ['a', 'b', 'c']).extend(v)

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Enum(1, [1, 'a']))
    self.assert_json_conversion(vs.Enum(1, [1, 'a', None]))
    self.assert_json_conversion(vs.Enum(1, [1, 'a']).noneable())
    self.assert_json_conversion(vs.Enum(1, [1, 'a']).noneable().freeze(None))
    self.assert_json_conversion_key(vs.Enum(1, [1, 2]), 'pyglove.typing.Enum')


class ListTest(ValueSpecTest):
  """Tests for `List`."""

  def test_generic(self):
    self.assertEqual(vs.List[int], vs.List(vs.Int()))
    self.assertEqual(vs.List[Exception], vs.List(vs.Object(Exception)))
    with self.assertRaisesRegex(
        TypeError, '`pg.typing.List` requires 1 type argument'):
      _ = vs.List[int, int]

    # PyType checking.
    typing.TYPE_CHECKING = True
    self.assertIs(vs.List[int], typing.List[int])
    typing.TYPE_CHECKING = False

  def test_value_type(self):
    self.assertEqual(vs.List(vs.Int()).value_type, list)

  def test_forward_refs(self):
    self.assertEqual(vs.List(vs.Int()).forward_refs, set())
    self.assertEqual(
        vs.List(vs.Object('A')).forward_refs, set([forward_ref('A')])
    )

  def test_type_resolved(self):
    self.assertTrue(vs.List(vs.Int()).type_resolved)
    self.assertFalse(vs.List(vs.Object('A')).type_resolved)

    class A:
      pass

    with simulate_forward_declaration(A):
      self.assertTrue(vs.List(vs.Object('A')).type_resolved)

  def test_default(self):
    self.assertEqual(
        vs.List(vs.Int()).default, typed_missing.MISSING_VALUE)
    self.assertIsNone(vs.List(vs.Int()).noneable().default)
    self.assertEqual(vs.List(vs.Int(), []).default, [])

  def test_min_max_size(self):
    self.assertEqual(vs.List(vs.Int()).min_size, 0)
    self.assertIsNone(vs.List(vs.Int()).max_size)

    v = vs.List(vs.Int(), size=2)
    self.assertEqual(v.min_size, 2)
    self.assertEqual(v.max_size, 2)

  def test_noneable(self):
    self.assertFalse(vs.List(vs.Int()).is_noneable)
    self.assertTrue(vs.List(vs.Int()).noneable().is_noneable)
    self.assertIsNone(vs.List(vs.Int()).noneable().default)
    self.assertFalse(
        vs.List(vs.Int()).noneable(use_none_as_default=False).has_default
    )
    self.assertFalse(vs.List(vs.Int()).noneable().noneable(False).is_noneable)
    self.assertFalse(vs.List(vs.Int()).noneable().noneable(False).has_default)

  def test_str(self):
    self.assertEqual(
        repr(vs.List(vs.Int(min_value=0))), 'List(Int(min=0))')
    self.assertEqual(
        repr(vs.List(vs.Int(min_value=0)).freeze([1])),
        'List(Int(min=0), default=[1], frozen=True)')
    self.assertEqual(
        repr(vs.List(vs.Str(), default=[], max_size=5).noneable()),
        'List(Str(), max_size=5, default=[], noneable=True)')

  def test_annotation(self):
    self.assertEqual(vs.List(vs.Int()).annotation, typing.List[int])
    self.assertEqual(
        vs.List(vs.Any()).annotation, typing.List[typing.Any])
    self.assertEqual(
        vs.List(vs.Int()).noneable().annotation,
        typing.Optional[typing.List[int]])
    self.assertEqual(
        vs.List(vs.Int().noneable()).annotation,
        typing.List[typing.Optional[int]])
    self.assertEqual(
        vs.List(vs.Object(BoolTest)).annotation, typing.List[BoolTest]
    )
    # Unresolved forward declaration will use string as annotation.
    self.assertEqual(vs.List(vs.Object('A')).annotation, typing.List['A'])

  def test_eq(self):
    self.assertEqual(vs.List(vs.Int()), vs.List(vs.Int()))
    self.assertEqual(
        vs.List(vs.Int(), []), vs.List(vs.Int(), []))
    self.assertEqual(
        vs.List(vs.Int(), [], max_size=10),
        vs.List(vs.Int(), [], max_size=10))

    self.assertNotEqual(vs.List(vs.Int()), vs.Int())
    self.assertNotEqual(
        vs.List(vs.Int()),
        vs.List(vs.Int()).noneable())
    self.assertNotEqual(vs.List(vs.Int()), vs.List(vs.Str()))
    self.assertNotEqual(
        vs.List(vs.Int(min_value=0)), vs.List(vs.Int()))
    self.assertNotEqual(
        vs.List(vs.Int(), []), vs.List(vs.Int()))
    self.assertNotEqual(
        vs.List(vs.Int(), max_size=10), vs.List(vs.Int()))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.List(1)

    with self.assertRaisesRegex(ValueError,
                                '"min_size" of List must be no less than 0.'):
      vs.List(vs.Int(), min_size=-1)

    with self.assertRaisesRegex(
        ValueError, '"max_size" of List must be no less than "min_size".'):
      vs.List(vs.Int(), min_size=10, max_size=5)

    with self.assertRaisesRegex(
        ValueError,
        'Either "size" or "min_size"/"max_size" pair can be specified.'):
      vs.List(vs.Int(), size=5, min_size=1)

  def test_instantiation(self):
    self.assertEqual(vs.List(vs.Int())([1]), [1])
    self.assertEqual(vs.List(vs.Int())(), [])
    self.assertIsNone(vs.List(vs.Int()).noneable()())
    self.assertEqual(vs.List(vs.Int()).freeze([0])([]), [0])

  def test_apply(self):
    self.assertEqual(vs.List(vs.Int()).apply([]), [])
    self.assertEqual(vs.List(vs.Int()).apply([1]), [1])
    self.assertEqual(vs.List(vs.Int().noneable()).apply([1, None]), [1, None])
    # Automatic conversion: str -> KeyPath is a registered conversion.
    # See 'type_conversion.py'.
    l = vs.List(vs.Object(utils.KeyPath)).apply(['a.b.c'])
    self.assertIsInstance(l[0], utils.KeyPath)
    self.assertEqual(l, [utils.KeyPath.parse('a.b.c')])
    self.assertEqual(
        vs.List(vs.Int()).apply(
            typed_missing.MISSING_VALUE, allow_partial=True),
        typed_missing.MISSING_VALUE)
    self.assertEqual(
        vs.List(vs.Dict([('a', vs.Str())])).apply([{}], allow_partial=True),
        [{'a': typed_missing.MissingValue(vs.Str())}],
    )

    l = vs.List(vs.Object('A'))

    # Element spec `vs.Object('A')` is not resolved, thus we do not perform type
    # checking on list element.
    self.assertEqual(l.apply([1]), [1])

    class A:
      pass

    with simulate_forward_declaration(A):
      # Now 'A' is resolved, thus type check will occur.
      with self.assertRaisesRegex(TypeError, 'Expect .* but encountered'):
        l.apply([1])

      # But objects of `A` are acceptable.
      a = A()
      self.assertEqual(l.apply([a]), [a])

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.List(vs.Int()).apply(None)

    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'list\'> but encountered '
        '<(type|class) \'int\'>.'):
      vs.List(vs.Int()).apply(1)

    with self.assertRaisesRegex(
        ValueError, 'Value 0 is out of range \\(min=1, max=None\\)'):
      vs.List(vs.Int(min_value=1)).apply([0])

    with self.assertRaisesRegex(
        ValueError, 'Length of list .* is less than min size \\(1\\).'):
      vs.List(vs.Int(), min_size=1).apply([])

    with self.assertRaisesRegex(
        ValueError, 'Length of list .* is greater than max size \\(1\\).'):
      vs.List(vs.Int(), max_size=1).apply([0, 1])

  def test_apply_with_transform(self):
    def _sum_greater_than_zero(value):
      if sum(value) <= 0:
        raise ValueError('Sum expected to be larger than zero')
      return value

    self.assertEqual(
        vs.List(vs.Int(), transform=_sum_greater_than_zero).apply([0, 1]),
        [0, 1],
    )

    with self.assertRaisesRegex(
        ValueError, 'Sum expected to be larger than zero \\(path=\\[0\\]\\)'):
      vs.List(vs.List(vs.Int(), transform=_sum_greater_than_zero)).apply(
          [[-1]]
      )

  def test_is_compatible(self):
    self.assertTrue(
        vs.List(vs.Int()).is_compatible(vs.List(vs.Int())))

    self.assertTrue(
        vs.List(vs.Int()).noneable().is_compatible(vs.List(vs.Int())))

    self.assertTrue(
        vs.List(vs.Int()).is_compatible(vs.List(vs.Int(min_value=1))))

    self.assertTrue(
        vs.List(vs.Int().noneable()).is_compatible(vs.List(vs.Int())))

    self.assertTrue(
        vs.List(vs.Int(), min_size=10).is_compatible(
            vs.List(vs.Int(), min_size=5)))

    self.assertTrue(
        vs.List(vs.Int()).is_compatible(vs.List(vs.Int(), max_size=10)))

    self.assertFalse(vs.List(vs.Int()).is_compatible(vs.Int()))

    self.assertFalse(vs.List(vs.Int()).is_compatible(vs.List(vs.Str())))

    self.assertFalse(
        vs.List(vs.Int()).is_compatible(vs.List(vs.Int().noneable())))

    self.assertFalse(
        vs.List(vs.Int(min_value=1)).is_compatible(vs.List(vs.Int())))

    self.assertFalse(
        vs.List(vs.Int()).is_compatible(vs.List(vs.Int()).noneable()))

    self.assertFalse(
        vs.List(vs.Int(), max_size=10).is_compatible(vs.List(vs.Int())))

    self.assertFalse(
        vs.List(vs.Int(), max_size=10).is_compatible(
            vs.List(vs.Int(), max_size=11)))

  def test_extend(self):
    # Child without constraints will inheirt constraints.
    self.assertEqual(
        vs.List(vs.Int()).extend(vs.List(
            vs.Int(min_value=0))).element.value, vs.Int(min_value=0))

    self.assertEqual(
        vs.List(vs.Int()).extend(vs.List(vs.Int(), max_size=10)),
        vs.List(vs.Int(), max_size=10))

    self.assertFalse(
        vs.List(vs.Int()).extend(vs.List(vs.Int()).noneable()).is_noneable)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.List(vs.Int()).extend(vs.Int())

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.List(vs.Int()).extend(vs.List(vs.Str()))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.List(vs.Int()).noneable().extend(vs.List(vs.Int()))

    # Child with smaller min_size cannot extend base with larger min_size.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: min_value is smaller.'):
      vs.List(vs.Int(), min_size=0).extend(vs.List(vs.Int(), min_size=1))

    # Child with larger max_size cannot extend base with smaller max_size.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: max_value is greater.'):
      vs.List(vs.Int(), max_size=10).extend(vs.List(vs.Int(), max_size=1))

  def test_freeze(self):
    self.assertFalse(vs.List(vs.Int()).frozen)

    v = vs.List(vs.Int()).freeze([1])
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, [1])
    self.assertEqual(v.apply([1]), [1])
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), [1])
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply([2])

    v = vs.List(vs.Int(), default=[1]).freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, [1])

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.List(vs.Int()).extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.List(vs.Int()).freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.List(vs.Int()))
    self.assert_json_conversion(vs.List(vs.Int(min_value=1), size=2))
    self.assert_json_conversion(
        vs.List(vs.Int().noneable(), min_size=1, max_size=2).noneable()
    )
    self.assert_json_conversion(
        vs.List(vs.Int().noneable(), min_size=1, max_size=2).freeze([None])
    )

    def validator(x):
      if sorted(x) != x:
        raise ValueError('list must be sorted.')

    self.assert_json_conversion(vs.List(vs.Int(), transform=validator))
    self.assert_json_conversion_key(vs.List(vs.Int()), 'pyglove.typing.List')


class TupleTest(ValueSpecTest):
  """Tests for `Tuple`."""

  def test_generic(self):
    self.assertEqual(vs.Tuple[int], vs.Tuple([vs.Int()]))
    self.assertEqual(vs.Tuple[int, str], vs.Tuple([vs.Int(), vs.Str()]))
    self.assertEqual(vs.Tuple[int, ...], vs.Tuple(vs.Int()))
    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'):
      _ = vs.Tuple[1]

  def test_value_type(self):
    self.assertEqual(vs.Tuple([vs.Int()]).value_type, tuple)
    self.assertEqual(vs.Tuple(vs.Int()).value_type, tuple)

  def test_forward_refs(self):
    self.assertEqual(vs.Tuple(vs.Int()).forward_refs, set())
    self.assertEqual(
        vs.Tuple(vs.Object('A')).forward_refs, set([forward_ref('A')])
    )
    self.assertEqual(
        vs.Tuple([vs.Object('A'), vs.Int(), vs.Object('B')]).forward_refs,
        set([forward_ref('A'), forward_ref('B')]),
    )

  def test_type_resolved(self):
    self.assertTrue(vs.Tuple(vs.Int()).type_resolved)
    self.assertFalse(vs.Tuple(vs.Object('A')).type_resolved)
    self.assertFalse(vs.Tuple([vs.Int(), vs.Object('A')]).type_resolved)

    class A:
      pass

    with simulate_forward_declaration(A):
      self.assertTrue(vs.Tuple(vs.Object('A')).type_resolved)
      self.assertTrue(vs.Tuple([vs.Int(), vs.Object('A')]).type_resolved)

  def test_default(self):
    self.assertEqual(
        vs.Tuple(vs.Int()).default, typed_missing.MISSING_VALUE)
    self.assertIsNone(vs.Tuple([vs.Int()]).noneable().default)
    self.assertEqual(vs.Tuple([vs.Int()], (1,)).default, (1,))

  def test_noneable(self):
    self.assertFalse(vs.Tuple([vs.Int()]).is_noneable)
    self.assertTrue(vs.Tuple([vs.Int()]).noneable().is_noneable)
    self.assertFalse(
        vs.Tuple([vs.Int()]).noneable().noneable(False).is_noneable
    )
    self.assertFalse(
        vs.Tuple([vs.Int()]).noneable().noneable(False).has_default
    )

  def test_fixed_length(self):
    self.assertFalse(vs.Tuple(vs.Int()).fixed_length)
    self.assertTrue(vs.Tuple(vs.Int(), size=2).fixed_length)
    self.assertTrue(vs.Tuple([vs.Int(), vs.Str()]).fixed_length)

  def test_min_size(self):
    self.assertEqual(vs.Tuple(vs.Int()).min_size, 0)
    self.assertEqual(vs.Tuple(vs.Int(), min_size=1).min_size, 1)
    self.assertEqual(vs.Tuple(vs.Int(), size=2).min_size, 2)
    self.assertEqual(vs.Tuple([vs.Int()]).min_size, 1)

  def test_max_size(self):
    self.assertIsNone(vs.Tuple(vs.Int()).max_size)
    self.assertEqual(vs.Tuple(vs.Int(), max_size=1).max_size, 1)
    self.assertEqual(vs.Tuple(vs.Int(), size=2).max_size, 2)
    self.assertEqual(vs.Tuple([vs.Int()]).max_size, 1)

  def test_len(self):
    self.assertEqual(len(vs.Tuple(vs.Int())), 0)
    self.assertEqual(len(vs.Tuple(vs.Int(), size=2)), 2)
    self.assertEqual(len(vs.Tuple([vs.Int(), vs.Str()])), 2)

  def test_str(self):
    self.assertEqual(repr(vs.Tuple(vs.Int())), 'Tuple(Int())')

    self.assertEqual(
        repr(vs.Tuple(vs.Int(), min_size=2, max_size=3)),
        'Tuple(Int(), min_size=2, max_size=3)')

    self.assertEqual(
        repr(vs.Tuple([vs.Int(), vs.Bool()])),
        'Tuple([Int(), Bool()])')
    self.assertEqual(
        repr(vs.Tuple([vs.Int(), vs.Bool()], default=(1, True)).noneable()),
        'Tuple([Int(), Bool()], default=(1, True), noneable=True)')
    self.assertEqual(
        repr(vs.Tuple([vs.Int(), vs.Bool()], default=(1, True)).freeze()),
        'Tuple([Int(), Bool()], default=(1, True), frozen=True)')

  def test_annotation(self):
    self.assertEqual(
        vs.Tuple(vs.Int()).annotation, typing.Tuple[int, ...])
    self.assertEqual(
        vs.Tuple(vs.Int()).annotation, typing.Tuple[int, ...])
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Str()]).annotation, typing.Tuple[int, str])
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Any()]).annotation,
        typing.Tuple[int, typing.Any])
    self.assertEqual(
        vs.Tuple(vs.Object('BoolTest')).annotation, typing.Tuple[BoolTest, ...]
    )
    self.assertEqual(
        vs.Tuple(vs.Object('A')).annotation, typing.Tuple['A', ...]
    )
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Object('BoolTest')]).annotation,
        typing.Tuple[int, BoolTest],
    )
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Object('A')]).annotation, typing.Tuple[int, 'A']
    )

  def test_eq(self):
    v = vs.Tuple([vs.Int(), vs.Int()])
    self.assertEqual(v, v)

    self.assertEqual(vs.Tuple(vs.Int()), vs.Tuple(vs.Int()))
    self.assertEqual(vs.Tuple([vs.Int()]), vs.Tuple([vs.Int()]))
    self.assertEqual(vs.Tuple(vs.Int(), size=2), vs.Tuple([vs.Int(), vs.Int()]))

    self.assertEqual(
        vs.Tuple([vs.Int()], (1,)), vs.Tuple([vs.Int()], (1,)))
    self.assertEqual(vs.Tuple([vs.Int(), vs.Bool()]),
                     vs.Tuple([vs.Int(), vs.Bool()]))

    self.assertNotEqual(vs.Tuple([vs.Int()]), vs.Int())
    self.assertNotEqual(vs.Tuple([vs.Int()]), vs.Tuple(vs.Int()))
    self.assertNotEqual(vs.Tuple(vs.Int()), vs.Tuple(vs.Int(), max_size=2))

    self.assertNotEqual(vs.Tuple([vs.Int()]), vs.Tuple([vs.Bool()]))
    self.assertNotEqual(vs.Tuple([vs.Int()]), vs.Tuple([vs.Int()]).noneable())
    self.assertNotEqual(vs.Tuple([vs.Int(min_value=0)]), vs.Tuple([vs.Int()]))
    self.assertNotEqual(vs.Tuple([vs.Int()], (1,)), vs.Tuple([vs.Int()]))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.Tuple(1)

    with self.assertRaisesRegex(
        ValueError, 'Argument \'element_values\' must be a non-empty list'):
      vs.Tuple([])

    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.Tuple([1])

    with self.assertRaisesRegex(
        ValueError,
        'Either "size" or "min_size"/"max_size" pair can be specified'):
      vs.Tuple(vs.Int(), size=2, min_size=1)

    with self.assertRaisesRegex(
        ValueError, '"min_size" of List must be no less than 0.'):
      vs.Tuple(vs.Int(), min_size=-1)

    with self.assertRaisesRegex(
        ValueError, '"max_size" of List must be no less than "min_size"'):
      vs.Tuple(vs.Int(), min_size=2, max_size=1)

    with self.assertRaisesRegex(
        ValueError, '"size", "min_size" and "max_size" are not applicable'):
      vs.Tuple([vs.Int(), vs.Str()], size=2)

    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'tuple\'> but encountered '
        '<(type|class) \'int\'>.'):
      vs.Tuple([vs.Int()], default=1)

  def test_instantiation(self):
    self.assertEqual(vs.Tuple(vs.Int())([1]), (1,))
    self.assertEqual(vs.Tuple(vs.Int())(), ())
    self.assertIsNone(vs.Tuple(vs.Int()).noneable()())
    self.assertEqual(vs.Tuple(vs.Int()).freeze((0,))((1, 2)), (0,))

  def test_apply(self):
    self.assertEqual(vs.Tuple(vs.Int()).apply(tuple()), tuple())
    self.assertEqual(vs.Tuple(vs.Int()).apply((1, 1, 1)), (1, 1, 1))
    self.assertEqual(vs.Tuple(vs.Int(), min_size=1).apply((1, 1, 1)), (1, 1, 1))
    self.assertEqual(vs.Tuple(vs.Int(), max_size=2).apply((1, 1)), (1, 1))

    self.assertEqual(vs.Tuple([vs.Int()]).apply((1,)), (1,))
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Bool()]).apply((1, True)), (1, True))
    self.assertIsNone(vs.Tuple([vs.Int()]).noneable().apply(None))
    self.assertEqual(vs.Tuple([vs.Int().noneable()]).apply((None,)), (None,))
    self.assertEqual(
        vs.Tuple([vs.Int()]).apply(
            typed_missing.MISSING_VALUE, allow_partial=True),
        typed_missing.MISSING_VALUE)
    self.assertEqual(
        vs.Tuple([vs.Int()]).apply(
            (typed_missing.MISSING_VALUE,), allow_partial=True),
        (typed_missing.MISSING_VALUE,))
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Dict([('a', vs.Str())])]).apply(
            (1, {}), allow_partial=True),
        (1, {
            'a': typed_missing.MissingValue(vs.Str())
        }))

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Tuple([vs.Int()]).apply(None)

    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'tuple\'> but encountered '
        '<(type|class) \'int\'>.'):
      vs.Tuple([vs.Int()]).apply(1)

    with self.assertRaisesRegex(
        TypeError,
        'Expect <(type|class) \'int\'> but encountered <(type|class) \'str\'>'):
      vs.Tuple([vs.Int()]).apply(('abc',))

    with self.assertRaisesRegex(
        TypeError,
        'Expect <(type|class) \'int\'> but encountered <(type|class) \'str\'>'):
      vs.Tuple(vs.Int()).apply(('abc',))

    with self.assertRaisesRegex(
        ValueError, 'Length of tuple .* is less than min size'):
      vs.Tuple(vs.Int(), min_size=2).apply((1,))

    with self.assertRaisesRegex(
        ValueError, 'Length of tuple .* is greater than max size'):
      vs.Tuple(vs.Int(), max_size=2).apply((1, 1, 1))

    with self.assertRaisesRegex(
        ValueError,
        'Length of input tuple .* does not match the length of spec.'):
      vs.Tuple([vs.Int()]).apply((1, 1))

  def test_apply_with_transform(self):
    def _sum_greater_than_zero(value):
      if sum(value) <= 0:
        raise ValueError('Sum expected to be larger than zero')
      return tuple(value)

    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Int()],
                 transform=_sum_greater_than_zero).apply([0, 1]),
        (0, 1))

    with self.assertRaisesRegex(
        ValueError, 'Sum expected to be larger than zero \\(path=\\[0\\]\\)'):
      vs.Tuple(
          [vs.Tuple([vs.Int()], transform=_sum_greater_than_zero)]
      ).apply(((-1,),))

  def test_is_compatible(self):
    self.assertTrue(vs.Tuple(vs.Int()).is_compatible(vs.Tuple(vs.Int())))
    self.assertTrue(vs.Tuple(vs.Int()).is_compatible(vs.Tuple([vs.Int()])))
    self.assertTrue(
        vs.Tuple(vs.Int()).is_compatible(
            vs.Tuple(vs.Int(), min_size=2, max_size=4)))

    self.assertTrue(
        vs.Tuple(vs.Int(), min_size=1).is_compatible(
            vs.Tuple(vs.Int(), min_size=2)))

    self.assertTrue(
        vs.Tuple(vs.Int(), max_size=5).is_compatible(
            vs.Tuple(vs.Int(), max_size=4)))

    self.assertTrue(
        vs.Tuple([vs.Int()]).is_compatible(vs.Tuple([vs.Int()])))

    self.assertTrue(
        vs.Tuple([vs.Int()]).noneable().is_compatible(vs.Tuple([vs.Int()])))

    self.assertTrue(
        vs.Tuple([vs.Int()]).is_compatible(vs.Tuple([vs.Int(min_value=1)])))

    self.assertTrue(
        vs.Tuple([vs.Int().noneable()]).is_compatible(vs.Tuple([vs.Int()])))

    self.assertFalse(vs.Tuple(vs.Int()).is_compatible(vs.Int()))
    self.assertFalse(vs.Tuple([vs.Int()]).is_compatible(vs.Int()))

    self.assertFalse(
        vs.Tuple(vs.Int(), min_size=2).is_compatible(
            vs.Tuple(vs.Int(), min_size=1)))

    self.assertFalse(
        vs.Tuple(vs.Int(), max_size=2).is_compatible(
            vs.Tuple(vs.Int(), max_size=3)))

    self.assertFalse(
        vs.Tuple(vs.Int()).is_compatible(
            vs.Tuple([vs.Int(), vs.Str()])))

    self.assertFalse(
        vs.Tuple(vs.Int(), min_size=3).is_compatible(
            vs.Tuple([vs.Int(), vs.Int()])))

    self.assertFalse(
        vs.Tuple(vs.Int(), max_size=2).is_compatible(
            vs.Tuple([vs.Int(), vs.Int(), vs.Int()])))

    self.assertFalse(
        vs.Tuple([vs.Int()]).is_compatible(
            vs.Tuple([vs.Int(), vs.Int()])))

    self.assertFalse(vs.Tuple([vs.Int()]).is_compatible(vs.Tuple([vs.Str()])))
    self.assertFalse(vs.Tuple([vs.Int()]).is_compatible(vs.List(vs.Int())))
    self.assertFalse(vs.Tuple([vs.Int()]).is_compatible(vs.Tuple(vs.Int())))

    self.assertFalse(
        vs.Tuple([vs.Int()]).is_compatible(vs.Tuple([vs.Int().noneable()])))

    self.assertFalse(
        vs.Tuple([vs.Int(min_value=1)]).is_compatible(vs.Tuple([vs.Int()])))

    self.assertFalse(
        vs.Tuple([vs.Int()]).is_compatible(vs.Tuple([vs.Int()]).noneable()))

  def test_extend(self):
    # Variable length tuple extend variable length tuple:
    self.assertEqual(
        vs.Tuple(vs.Int(), max_size=5).extend(vs.Tuple(vs.Int(), min_size=2)),
        vs.Tuple(vs.Int(), min_size=2, max_size=5))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* as it has smaller min size'):
      vs.Tuple(vs.Int(), min_size=2).extend(vs.Tuple(vs.Int(), min_size=5))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* as it has greater max size'):
      vs.Tuple(vs.Int(), max_size=5).extend(vs.Tuple(vs.Int(), max_size=3))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type'):
      vs.Tuple(vs.Int()).extend(vs.Tuple(vs.Str()))

    # Variable length tuple extend fixed length tuple.
    with self.assertRaisesRegex(
        TypeError,
        '.* cannot extend .*: a variable length tuple cannot extend a fixed '
        'length tuple'):
      vs.Tuple(vs.Int()).extend(vs.Tuple([vs.Int()]))

    # Fixed length tuple extend variable length tuple.
    self.assertEqual(
        vs.Tuple([vs.Int(), vs.Int()]).extend(vs.Tuple(vs.Int(min_value=0))),
        vs.Tuple([vs.Int(min_value=0), vs.Int(min_value=0)]))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* as it has less elements than required'):
      vs.Tuple([vs.Int()]).extend(vs.Tuple(vs.Int(), min_size=2))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .* as it has more elements than required'):
      vs.Tuple([vs.Int(), vs.Int()]).extend(vs.Tuple(vs.Int(), max_size=1))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type'):
      vs.Tuple([vs.Int(), vs.Str()]).extend(vs.Tuple(vs.Int()))

    # Fixed length tuple extend fixed length tuple.
    # Child without constraints will inheirt constraints.
    self.assertEqual(
        vs.Tuple([vs.Int()]).extend(
            vs.Tuple([vs.Int(min_value=0)])).elements[0].value,
        vs.Int(min_value=0))

    self.assertFalse(
        vs.Tuple([vs.Int()]).extend(
            vs.Tuple([vs.Int()]).noneable()).is_noneable)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Tuple([vs.Int()]).extend(vs.Int())

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Tuple([vs.Int()]).extend(vs.Tuple([vs.Str()]))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: unmatched number of elements.'):
      vs.Tuple([vs.Int()]).extend(vs.Tuple([vs.Int(), vs.Int()]))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Tuple([vs.Int()]).noneable().extend(vs.Tuple([vs.Int()]))

    # Child with larger max_size cannot extend base with smaller max_size.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: max_value is larger.'):
      vs.Tuple([vs.Int(max_value=100)]).extend(vs.Tuple([vs.Int(max_value=0)]))

  def test_freeze(self):
    self.assertFalse(vs.Tuple(vs.Int()).frozen)

    v = vs.Tuple(vs.Int()).freeze((1,))
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, (1,))
    self.assertEqual(v.apply((1,)), (1,))
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), (1,))
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply((1, 1))

    v = vs.Tuple(vs.Int(), default=(1,)).freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, (1,))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Tuple(vs.Int()).extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Tuple(vs.Int()).freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Tuple(vs.Int()))
    self.assert_json_conversion(vs.Tuple(vs.Int(), min_size=1, max_size=2))
    self.assert_json_conversion(
        vs.Tuple([vs.Int(min_value=1), vs.Str()]).noneable()
    )
    self.assert_json_conversion(
        vs.Tuple([vs.Int(min_value=1), vs.Str()], default=(1, 'abc'))
    )
    self.assert_json_conversion(
        vs.Tuple(vs.Int().noneable()).noneable().freeze((None, 1))
    )

    def validator(x):
      if sorted(x) != x:
        raise ValueError('tuple must be sorted.')

    self.assert_json_conversion(vs.Tuple(vs.Int(), transform=validator))
    self.assert_json_conversion_key(vs.Tuple(vs.Int()), 'pyglove.typing.Tuple')


class DictTest(ValueSpecTest):
  """Tests for `Dict`."""

  def test_generic(self):
    self.assertEqual(vs.Dict[str, int], vs.Dict([(ks.StrKey(), vs.Int())]))
    self.assertEqual(vs.Dict[int, int], vs.Dict())
    self.assertEqual(vs.Dict[{
        'x': int,
        'y': (str, 'field y.'),
        'z': (vs.Int[0, None], 'field z.', dict(foo=1))
    }], vs.Dict([
        ('x', vs.Int()),
        ('y', vs.Str(), 'field y.'),
        ('z', vs.Int(min_value=0, max_value=None), 'field z.', dict(foo=1))
    ]))

    self.assertEqual(vs.Dict(vs.Int()), vs.Dict([(ks.StrKey(), vs.Int())]))
    self.assertEqual(vs.Dict(int), vs.Dict([(ks.StrKey(), vs.Int())]))

    with self.assertRaisesRegex(
        TypeError,
        '`pg.typing.Dict` accepts 1 dict type argument as the schema'):
      _ = vs.Dict[str]

    with self.assertRaisesRegex(
        TypeError,
        '`pg.typing.Dict` accepts 1 dict type argument as the schema, or '
        '2 type arguments as the key type and value type'):
      _ = vs.Dict[str, str, str]

  def test_value_type(self):
    self.assertIs(vs.Dict().value_type, dict)

  def test_forward_refs(self):
    self.assertEqual(vs.Dict().forward_refs, set())
    self.assertEqual(
        vs.Dict([
            ('x', vs.Object('A')),
            ('y', vs.Dict([
                ('z', vs.Object('B'))
            ]))
        ]).forward_refs,
        set((forward_ref('A'), forward_ref('B'))))

  def test_type_resolved(self):
    self.assertTrue(vs.Dict().type_resolved)
    v = vs.Dict([
        ('x', vs.Object('A')),
        ('y', vs.Dict([
            ('z', vs.Object('B'))
        ]))
    ])
    self.assertFalse(v.type_resolved)

    class A:
      pass

    class B:
      pass

    with simulate_forward_declaration(A):
      self.assertFalse(v.type_resolved)

    with simulate_forward_declaration(A, B):
      self.assertTrue(v.type_resolved)

  def test_default(self):
    self.assertEqual(
        vs.Dict([('a', vs.Int(), 'field 1')]).default,
        {'a': typed_missing.MISSING_VALUE})

    self.assertEqual(
        vs.Dict([
            ('a', vs.Int(1), 'field 1'),
            ('b', vs.Dict([
                ('c', 'foo', 'field 2.1')
            ]), 'field 2')
        ]).default,
        dict(a=1, b={'c': 'foo'}))

    self.assertEqual(
        vs.Dict([
            ('a', vs.Int(1), 'field 1'),
            ('b', vs.Dict([
                ('c', vs.Object('A'), 'field 2.1')
            ]), 'field 2')]).default,
        dict(a=1, b={'c': typed_missing.MISSING_VALUE}))

    self.assertIsNone(vs.Dict([('a', vs.Int(), 'field 1')]).noneable().default)

  def test_noneable(self):
    self.assertFalse(vs.Dict().is_noneable)
    self.assertTrue(vs.Dict().noneable().is_noneable)
    self.assertFalse(vs.Dict().noneable().noneable(False).is_noneable)
    self.assertFalse(vs.Dict().noneable().noneable(False).has_default)
    self.assertEqual(
        vs.Dict({'x': vs.Int(default=1)}).noneable().noneable(False).default,
        {'x': 1}
    )

  def test_repr(self):
    self.assertEqual(repr(vs.Dict()), 'Dict()')
    self.assertEqual(
        repr(
            vs.Dict([
                ('b', 1, 'field 1'),
                ('a', vs.Str(), 'field 2'),
            ]).noneable()),
        (
            'Dict(fields=[Field(key=b, value=Int(default=1), '
            'description=\'field 1\'), Field(key=a, value=Str(), '
            'description=\'field 2\')], noneable=True)'
        )
    )

    self.assertEqual(
        repr(
            vs.Dict([
                ('b', 1, 'field 1'),
                ('a', vs.Str('abc'), 'field 2'),
            ]).freeze()),
        (
            'Dict(fields=[Field(key=b, value=Int(default=1), '
            'description=\'field 1\'), Field(key=a, '
            'value=Str(default=\'abc\'), description=\'field 2\')], '
            'frozen=True)'
        )
    )

  def test_str(self):
    self.assertEqual(str(vs.Dict()), 'Dict()')
    self.assertEqual(
        str(
            vs.Dict([
                ('b', 1, 'field 1'),
                ('a', vs.Str(), 'field 2'),
            ]).noneable()),
        inspect.cleandoc('''
        Dict(
          fields=[
            Field(
              key=b,
              value=Int(
                default=1
              ),
              description='field 1'
            ),
            Field(
              key=a,
              value=Str(),
              description='field 2'
            )
          ],
          noneable=True
        )
        ''')
    )

  def test_annotation(self):
    self.assertEqual(vs.Dict().annotation, typing.Dict[str, typing.Any])
    self.assertEqual(vs.Dict().noneable().annotation,
                     typing.Optional[typing.Dict[str, typing.Any]])

  def test_eq(self):
    d = vs.Dict([('a', vs.Int())])
    self.assertEqual(d, d)
    self.assertEqual(d.schema, class_schema.create_schema([('a', vs.Int())]))
    self.assertEqual(vs.Dict(), vs.Dict())
    self.assertEqual(vs.Dict().noneable(), vs.Dict().noneable())
    self.assertEqual(
        vs.Dict([('a', 1, 'field 1')]), vs.Dict([('a', 1, 'field 1')]))
    self.assertEqual(
        vs.Dict([(ks.StrKey(), 1, 'field 1')]),
        vs.Dict([(ks.StrKey(), 1, 'field 1')]),
    )
    self.assertNotEqual(vs.Dict(), vs.Dict().noneable())
    self.assertNotEqual(vs.Dict(), vs.Dict([('a', 1, 'field 1')]))
    self.assertNotEqual(vs.Dict(), vs.Dict([('a', 1, 'field 1')]))
    self.assertNotEqual(
        vs.Dict([('a', vs.Int(), 'field 1')]), vs.Dict([('a', 1, 'field 1')]))

  def test_init(self):
    self.assertEqual(
        vs.Dict(class_schema.create_schema([('a', vs.Int())])),
        vs.Dict([('a', vs.Int())]))

    with self.assertRaisesRegex(
        TypeError, 'The 1st element of field definition should be of '
        '<(type|class) \'str\'>'):
      vs.Dict([(1, 1, 'field 1')])

    with self.assertRaisesRegex(
        TypeError, 'Description \\(the 3rd element\\) of field definition '
        'should be text type.'):
      vs.Dict([('key', 1, 1)])

    with self.assertRaisesRegex(
        TypeError, 'Metadata \\(the 4th element\\) of field definition '
        'should be a dict of objects.'):
      vs.Dict([('key', 1, 'field 1', 123)])

  def test_instantiation(self):
    self.assertEqual(vs.Dict()(), {})
    self.assertEqual(vs.Dict()({'x': 1, 2: 2}), {'x': 1, 2: 2})
    self.assertEqual(vs.Dict()(x=1), dict(x=1))
    self.assertEqual(vs.Dict({'a': int, 'b': 1})(a=1), dict(a=1, b=1))

  def test_apply(self):
    self.assertEqual(vs.Dict().apply({'a': 1}), {'a': 1})
    self.assertEqual(
        list(vs.Dict().apply({'b': 1, 'a': 2}).keys()), ['b', 'a'])

    self.assertEqual(
        vs.Dict([
            ('a', vs.Int(), 'field 1'),
            ('b', vs.Bool().noneable(), 'field 2'),
        ]).apply({'a': 1}),
        {
            'a': 1,
            'b': None
        })

    # Tests with forward declaration.
    v = vs.Dict([
        ('a', vs.Int(), 'field 1'),
        ('b', vs.Object('B'), 'field 2')
    ])

    # Before forward reference 'B' can be resolved, `b` can accept anything.
    self.assertEqual(v.apply(dict(a=1, b=2)), dict(a=1, b=2))

    # After forward reference 'B' can be resolved, `b` can accept only objects
    # of `B`.
    class B:
      pass

    b = B()
    with simulate_forward_declaration(B):
      self.assertEqual(v.apply(dict(a=1, b=b)), dict(a=1, b=b))
      with self.assertRaisesRegex(TypeError, 'Expect .* but encountered'):
        v.apply(dict(a=1, b=2))

    # Tests for partial apply.
    self.assertEqual(
        vs.Dict([
            ('a', vs.Int(), 'field 1'),
            ('b', vs.Bool().noneable(), 'field 2'),
        ]).apply({'b': True}, allow_partial=True),
        {
            'a': typed_missing.MISSING_VALUE,
            'b': True
        })

    self.assertEqual(
        vs.Dict([
            ('a', 1, 'field a'),
            ('b', vs.Str(), 'field b'),
            ('c', vs.Dict([
                ('d', True, 'field d'),
                ('e', vs.Float(), 'field f'),
            ]), 'field c')]).apply({}, allow_partial=True),
        {
            'a': 1,
            'b': typed_missing.MissingValue(vs.Str()),
            'c': {
                'd': True,
                'e': typed_missing.MissingValue(vs.Float()),
            }
        })

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Dict().apply(None)

    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'dict\'> but encountered '
        '<(type|class) \'int\'>.'):
      vs.Dict().apply(1)

    with self.assertRaisesRegex(
        TypeError, 'Expect <(type|class) \'int\'> but encountered '
        '<(type|class) \'str\'>.'):
      vs.Dict([('a', 1, 'field 1')]).apply({'a': 'foo'})

    with self.assertRaisesRegex(
        KeyError,
        'Keys \\[\'b\'\\] are not allowed in Schema. \\(parent=\'\'\\)'):
      vs.Dict([('a', 1, 'field 1')]).apply({'b': 1})

    with self.assertRaisesRegex(
        ValueError, 'Required value is not specified. \\(Path=\'a\'.*\\)'):
      vs.Dict([
          ('a', vs.Int(), 'field 1'),
          ('b', vs.Bool().noneable(), 'field 2'),
      ]).apply({'b': True})

  def test_apply_with_transform(self):
    def _sum_greater_than_zero(value):
      if sum(value.values()) <= 0:
        raise ValueError('Sum of values expected to be larger than zero')
      return value

    self.assertEqual(
        vs.Dict(transform=_sum_greater_than_zero).apply({
            'a': 1,
            'b': 2,
        }),
        {
            'a': 1,
            'b': 2
        })

    with self.assertRaisesRegex(
        ValueError,
        'Sum of values expected to be larger than zero \\(path=x\\)'):
      vs.Dict([
          ('x', vs.Dict(transform=_sum_greater_than_zero))
      ]).apply({'x': {'a': -1}})

  def test_is_compatible(self):
    self.assertTrue(vs.Dict().is_compatible(vs.Dict()))
    self.assertTrue(vs.Dict().noneable().is_compatible(vs.Dict()))
    self.assertTrue(vs.Dict().is_compatible(vs.Dict([('a', vs.Int())])))

    self.assertTrue(
        vs.Dict([
            ('a', vs.Int())
        ]).is_compatible(vs.Dict([('a', vs.Int(min_value=1))])))

    self.assertFalse(vs.Dict().is_compatible(vs.Int()))
    self.assertFalse(vs.Dict().is_compatible(vs.Dict().noneable()))
    self.assertFalse(vs.Dict([('a', vs.Int())]).is_compatible(vs.Dict()))

    self.assertFalse(
        vs.Dict([('a', vs.Int(min_value=1))]).is_compatible(
            vs.Dict([('a', vs.Int())])))

    self.assertFalse(
        vs.Dict([('a', vs.Int())]).is_compatible(
            vs.Dict([('a', vs.Int()), ('b', vs.Int())])))

  def test_extend(self):
    self.assertFalse(vs.Dict().extend(vs.Dict().noneable()).is_noneable)
    self.assertEqual(
        vs.Dict().extend(vs.Dict([('a', 1, 'field 1')])).schema,
        vs.Dict([('a', 1, 'field 1')]).schema)

    self.assertEqual(
        vs.Dict([('b', vs.Str(), 'field 2')]).extend(
            vs.Dict([('a', 1, 'field 1')])),
        vs.Dict([('a', 1, 'field 1'), ('b', vs.Str(), 'field 2')]))

    self.assertEqual(
        vs.Dict([('a', 1)]).extend(vs.Dict([('a', vs.Int(), 'field 1')])),
        vs.Dict([('a', 1, 'field 1')]))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Dict().extend(vs.Int())

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Dict().noneable().extend(vs.Dict())

    # Child extends base dict with incompatible values.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Dict([('a', 1, 'field 1')]).extend(
          vs.Dict([('a', vs.Str(), 'field 1')]))

  def test_freeze(self):
    # Test frozen value for dict.
    v = vs.Dict([
        ('x', vs.Int(default=1)),
        ('y', vs.Bool(default=True))
    ])
    v.freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), dict(x=1, y=True))

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Dict())
    self.assert_json_conversion(vs.Dict([('a', int, 'field 1', dict(x=1))]))
    self.assert_json_conversion(
        vs.Dict([('a', int, 'field 1', dict(x=1)), (ks.StrKey(), str)])
    )
    self.assert_json_conversion(
        vs.Dict([
            ('a', int, 'field 1', dict(x=1)),
        ]).noneable()
    )
    x = vs.Dict([
        ('a', int, 'field 1', dict(x=1)),
    ]).freeze(dict(a=1))
    y = utils.from_json(x.to_json())
    self.assert_json_conversion(
        vs.Dict([
            ('a', int, 'field 1', dict(x=1)),
        ]).freeze(dict(a=1))
    )

    def validate(x):
      if any(len(k) > 3 for k in x):
        raise KeyError('Keys must be at most 3 characters long.')

    self.assert_json_conversion(
        vs.Dict([(ks.StrKey(), str)], transform=validate)
    )
    self.assert_json_conversion_key(vs.Dict(), 'pyglove.typing.Dict')


# Global classes used for JSON conversion test.
class P:

  class Q:
    pass


class ObjectTest(ValueSpecTest):
  """Tests for `Object`."""

  def setUp(self):
    super().setUp()

    class A:

      def __call__(self, a):
        pass

    class B(A):

      def __init__(self, value=0):
        self.value = value

    class C(A):
      pass

    class D(C, utils.MaybePartial):

      def missing_values(self):
        return {'SOME_KEY': 'SOME_VALUE'}

    # pylint: disable=invalid-name
    self.A = A
    self.B = B
    self.C = C
    self.D = D
    # pylint: enable=invalid-name

  def test_generic(self):
    self.assertEqual(vs.Object[self.A], vs.Object(self.A))
    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Object` requires 1 type argument'):
      _ = vs.Object[str, str]

  def test_value_type(self):
    self.assertEqual(vs.Object(self.A).value_type, self.A)
    v = vs.Object('A')

    with simulate_forward_declaration(self.A):
      self.assertIs(v.value_type, self.A)

    with self.assertRaisesRegex(TypeError, "'A' does not exist in module .*"):
      _ = vs.Object('A').value_type

  def test_generic_type(self):
    class G(typing.Generic[typing.TypeVar('X'), typing.TypeVar('Y')]):
      pass

    class G1(G[int, str]):
      pass

    o = G1()

    v = vs.Object(G[int, str])
    self.assertIs(v.value_type, G[int, str])
    self.assertIs(v.apply(o), o)

    self.assertIs(vs.Object(G).apply(o), o)
    with self.assertRaisesRegex(TypeError, 'Expect .* but encountered .*'):
      vs.Object(G[str, int]).apply(o)

    self.assertTrue(
        vs.Object(G[int, typing.Any]).is_compatible(vs.Object(G[int, str])))
    self.assertTrue(
        vs.Object(G[typing.Any, typing.Any]).is_compatible(
            vs.Object(G[int, str])))
    self.assertFalse(
        vs.Object(G[int, str]).is_compatible(vs.Object(G[str, str])))

  def test_forward_refs(self):
    self.assertEqual(vs.Object(self.A).forward_refs, set())
    self.assertEqual(vs.Object('Foo').forward_refs, set([forward_ref('Foo')]))
    self.assertEqual(
        vs.Object(forward_ref('Foo')).forward_refs, set([forward_ref('Foo')]))

  def test_no_type_check_special_handling(self):
    x = self.A()
    setattr(x, '__no_type_check__', True)
    self.assertIs(vs.Object(x).cls, object)

  def test_default(self):
    self.assertEqual(vs.Object(self.A).default, typed_missing.MISSING_VALUE)
    a = self.A()
    self.assertEqual(vs.Object(self.A, a).default, a)

  def test_noneable(self):
    self.assertFalse(vs.Object(self.A).is_noneable)
    self.assertTrue(vs.Object(self.A).noneable().is_noneable)
    self.assertTrue(vs.Object('Foo').noneable().is_noneable)
    self.assertFalse(vs.Object(self.A).noneable(False).is_noneable)
    self.assertFalse(vs.Object(self.A).noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Object(self.A)), 'Object(A)')
    self.assertEqual(repr(vs.Object('Foo')), 'Object(Foo)')
    self.assertEqual(
        repr(vs.Object(self.A).noneable()),
        'Object(A, default=None, noneable=True)')
    self.assertEqual(
        repr(vs.Object(self.A).noneable().freeze()),
        'Object(A, default=None, noneable=True, frozen=True)')

  def test_annotation(self):
    self.assertEqual(vs.Object(self.A).annotation, self.A)
    with simulate_forward_declaration(self.A):
      self.assertEqual(vs.Object('A').annotation, self.A)
    self.assertEqual(vs.Object('Foo').annotation, 'Foo')
    self.assertEqual(
        vs.Object(self.A).noneable().annotation, typing.Optional[self.A])

  def test_eq(self):
    o = vs.Object(self.A)
    self.assertEqual(o, o)
    self.assertIsNone(o.schema)
    self.assertEqual(vs.Object(self.A), vs.Object(self.A))

    class A:
      pass

    o = vs.Object('A')
    # The local class 'A' is not a module level class.
    self.assertNotEqual(o, vs.Object(A))
    with simulate_forward_declaration(self.A):
      self.assertEqual(o, vs.Object(self.A))

    self.assertEqual(vs.Object('A'), vs.Object('A'))
    self.assertNotEqual(vs.Object('A'), vs.Object('B'))
    self.assertEqual(
        vs.Object(self.A).noneable(), vs.Object(self.A).noneable())
    self.assertNotEqual(vs.Object(self.A).noneable(), vs.Object(self.A))
    self.assertNotEqual(vs.Object(self.A), vs.Object(self.B))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        TypeError, '"cls" for Object spec cannot be None.'):
      vs.Object(None)

    with self.assertRaisesRegex(
        TypeError, '"cls" for Object spec should be a type.'):
      vs.Object(1)

    with self.assertRaisesRegex(
        TypeError, '<(type|class) \'object\'> is too general for Object spec.'):
      vs.Object(object)

  def test_instantiation(self):
    self.assertIsInstance(vs.Object(self.A)(), self.A)
    self.assertIsInstance(vs.Object(self.B)(1), self.B)

  def test_apply(self):
    a = self.A()
    self.assertEqual(vs.Object(self.A).apply(a), a)
    self.assertIsNone(vs.Object(self.A).noneable().apply(None))

    b = self.B()
    self.assertEqual(vs.Object(self.A).apply(b), b)

    d = self.D()
    self.assertEqual(vs.Object(self.C).apply(d, allow_partial=True), d)

    v = vs.Object('A')
    # 'A' is not resolved, so it could accept any object type.
    self.assertIs(v.apply(1), 1)
    with simulate_forward_declaration(self.A, self.B):
      self.assertIs(v.apply(a), a)
      self.assertIs(v.apply(b), b)
      with self.assertRaisesRegex(TypeError, 'Expect .* but encountered'):
        # 'A' is resolved, so it could not accept 1 any more.
        _ = v.apply(1)

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Object(self.A).apply(None)

    with self.assertRaisesRegex(
        TypeError,
        'Expect <class .*A\'> but encountered <(type|class) \'int\'>.'):
      vs.Object(self.A).apply(1)

    with self.assertRaisesRegex(
        TypeError, 'Expect <class .*B\'> but encountered <class .*C\'>.'):
      vs.Object(self.B).apply(self.C())

    with self.assertRaisesRegex(ValueError, 'Object .* is not fully bound.'):
      vs.Object(self.C).apply(self.D())

  def test_apply_with_transform(self):
    def _value_is_zero(b):
      if b.value != 0:
        raise ValueError('Value should be zero')
      return b

    b = self.B()
    self.assertEqual(
        vs.Object(self.B, transform=_value_is_zero).apply(b), b)

    with self.assertRaisesRegex(ValueError, 'Value should be zero \\(path=\\)'):
      vs.Object(self.B, transform=_value_is_zero).apply(self.B(1))

  def test_is_compatible(self):
    self.assertTrue(vs.Object(self.A).is_compatible(vs.Object(self.A)))
    self.assertTrue(
        vs.Object(self.A).noneable().is_compatible(vs.Object(self.A)))

    # Before a forward declaration can be resolved, `is_compatible` always
    # returns True.
    self.assertTrue(vs.Object('A').is_compatible(vs.Object('B')))
    with simulate_forward_declaration(self.A, self.B):
      self.assertTrue(vs.Object('A').is_compatible(vs.Object('B')))
      self.assertFalse(vs.Object('B').is_compatible(vs.Object('A')))

    self.assertTrue(vs.Object(self.A).is_compatible(vs.Object(self.B)))
    self.assertTrue(vs.Object('Foo').is_compatible(vs.Object('Bar')))

    self.assertFalse(vs.Object(self.A).is_compatible(vs.Int()))
    self.assertFalse(
        vs.Object(self.A).is_compatible(vs.Object(self.A).noneable()))
    self.assertFalse(vs.Object(self.B).is_compatible(vs.Object(self.A)))
    self.assertFalse(vs.Object(self.B).is_compatible(vs.Object(self.C)))

  def test_extend(self):
    # Before a forward declaration can be resolved, `extend` will succeed
    self.assertEqual(
        vs.Object('A').extend(vs.Object('B')), vs.Object('A'))

    # When forward declaration is resolved, `extend` will follow class
    # relationships.
    with simulate_forward_declaration(self.A, self.B):
      with self.assertRaisesRegex(
          TypeError, '.* cannot extend .*: incompatible class.'):
        vs.Object('A').extend(vs.Object('B'))

    self.assertEqual(
        vs.Object(self.B).extend(vs.Object(self.A)),
        vs.Object(self.B))
    self.assertEqual(
        vs.Object(self.A).extend(vs.Callable([vs.Any()])),
        vs.Object(self.A))
    self.assertEqual(
        vs.Object(self.A).extend(vs.Callable(kw=[('a', vs.Any())])),
        vs.Object(self.A))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible class.'):
      vs.Object(self.A).extend(vs.Object(self.B))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Object(self.A).extend(vs.Callable([vs.Any(), vs.Any(), vs.Any()]))

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Object(self.A).extend(vs.Callable(kw=[('b', vs.Any())]))

  def test_freeze(self):
    self.assertFalse(vs.Object(self.A).frozen)

    a = self.A()
    v = vs.Object(self.A).freeze(a)
    self.assertTrue(v.frozen)
    self.assertIs(v.default, a)
    self.assertIs(v.apply(a), a)
    self.assertIs(v.apply(typed_missing.MISSING_VALUE), a)
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply(self.B())

    b = self.B()
    v = vs.Object(self.A, default=b).freeze()
    self.assertTrue(v.frozen)
    self.assertIs(v.default, b)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Object(self.A).extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Object(self.A).freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Object(P))
    self.assert_json_conversion(vs.Object(P.Q).noneable())
    self.assert_json_conversion(vs.Object(P.Q).noneable())
    self.assert_json_conversion(vs.Object(P).noneable().freeze(None))

    def validator(x):
      del x

    self.assert_json_conversion(vs.Object(P, transform=validator))
    self.assert_json_conversion_key(vs.Object(P), 'pyglove.typing.Object')


class CallableTest(ValueSpecTest):
  """Tests for `Callable`."""

  def test_generic(self):
    self.assertEqual(
        vs.Callable[..., None], vs.Callable(returns=vs.Object(type(None))))
    self.assertEqual(
        vs.Callable[[int, str], int],
        vs.Callable(
            [vs.Int(), vs.Str()],
            returns=vs.Int()))
    self.assertEqual(
        vs.Functor[int, typing.Any],
        vs.Functor([vs.Int()], returns=vs.Any(annotation=typing.Any)))

    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Callable` requires 2 type arguments'):
      _ = vs.Callable[int]

  def test_value_type(self):
    self.assertIsNone(vs.Callable().value_type)
    self.assertEqual(vs.Functor().annotation, utils.Functor)

  def test_forward_refs(self):
    self.assertEqual(vs.Callable().forward_refs, set())
    self.assertEqual(
        vs.Callable([vs.Int(), vs.Object('A')],
                    kw=[('x', vs.Object('B'))],
                    returns=vs.Object('C')).forward_refs,
        set([forward_ref('A'), forward_ref('B'), forward_ref('C')]))

  def test_type_resolved(self):
    self.assertTrue(vs.Callable().type_resolved)
    self.assertTrue(vs.Callable([vs.Object('BoolTest')]).type_resolved)
    self.assertTrue(
        vs.Callable(kw=[('x', vs.Object('BoolTest'))]).type_resolved)
    self.assertTrue(vs.Callable(returns=vs.Object('BoolTest')).type_resolved)

    self.assertFalse(vs.Callable([vs.Object('A')]).type_resolved)
    self.assertFalse(
        vs.Callable(kw=[('x', vs.Object('A'))]).type_resolved)
    self.assertFalse(vs.Callable(returns=vs.Object('A')).type_resolved)

    class A:
      pass

    with simulate_forward_declaration(A):
      self.assertTrue(vs.Callable([vs.Object('A')]).type_resolved)
      self.assertTrue(
          vs.Callable(kw=[('x', vs.Object('A'))]).type_resolved)
      self.assertTrue(vs.Callable(returns=vs.Object('A')).type_resolved)

  def test_default(self):
    self.assertEqual(vs.Callable().default, typed_missing.MISSING_VALUE)
    func = lambda x: x
    self.assertIs(vs.Callable(default=func).default, func)

  def test_noneable(self):
    self.assertFalse(vs.Callable().is_noneable)
    self.assertTrue(vs.Callable().noneable().is_noneable)
    self.assertFalse(vs.Callable().noneable().noneable(False).is_noneable)
    self.assertFalse(vs.Callable().noneable().noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Callable()), 'Callable()')
    self.assertEqual(
        repr(
            vs.Callable(
                args=[vs.Int(), vs.Int()],
                kw=[('a', vs.Str().noneable())],
                returns=vs.Int())),
        'Callable(args=[Int(), Int()], kw=[(\'a\', '
        'Str(default=None, noneable=True))], returns=Int())')
    self.assertEqual(
        repr(
            vs.Callable(
                args=[vs.Int(), vs.Int()],
                kw=[('a', vs.Str().noneable())],
                returns=vs.Int()).noneable().freeze()),
        'Callable(args=[Int(), Int()], kw=[(\'a\', '
        'Str(default=None, noneable=True))], returns=Int(), default=None, '
        'noneable=True, frozen=True)')

  def test_annotation(self):
    self.assertEqual(vs.Callable().annotation, typing.Callable[[], None])
    self.assertEqual(
        vs.Callable([vs.Int(), vs.Bool()], returns=vs.Int()).annotation,
        typing.Callable[[int, bool], int])
    self.assertEqual(
        vs.Callable(kw=[('x', vs.Int())], returns=vs.Int()).annotation,
        typing.Callable[..., int])

  def test_eq(self):
    func = vs.Callable()
    self.assertEqual(func, func)
    self.assertEqual(vs.Callable(), vs.Callable())
    self.assertEqual(vs.Callable().noneable(), vs.Callable().noneable())
    self.assertEqual(
        vs.Callable(
            args=[vs.Str()], kw=[('a', vs.Int())], returns=vs.Any()).noneable(),
        vs.Callable(
            args=[vs.Str()], kw=[('a', vs.Int())], returns=vs.Any()).noneable())
    self.assertNotEqual(vs.Callable().noneable(), vs.Callable())
    self.assertNotEqual(vs.Callable(args=[vs.Int()]), vs.Callable())
    self.assertNotEqual(
        vs.Callable(kw=[('b', vs.Int())]),
        vs.Callable(kw=[('a', vs.Int())]))
    self.assertNotEqual(vs.Callable(returns=vs.Int()), vs.Callable())
    self.assertNotEqual(vs.Functor(), vs.Callable())
    self.assertNotEqual(vs.Functor(), vs.Callable())

  def test_bad_init(self):
    with self.assertRaisesRegex(
        TypeError, '\'args\' should be a list of ValueSpec objects.'):
      vs.Callable(1)

    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.Callable([1])

    with self.assertRaisesRegex(
        TypeError, '\'kw\' should be a list of \\(name, value_spec\\) tuples'):
      vs.Callable(kw='a')

    with self.assertRaisesRegex(
        TypeError, '\'kw\' should be a list of \\(name, value_spec\\) tuples'):
      vs.Callable(kw=['a'])

    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.Callable(kw=[('a', 1)])

    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.Callable(returns=1)

  def test_apply_on_functions(self):
    self.assertIsNone(vs.Callable().noneable().apply(None))
    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Callable().apply(None)

    with self.assertRaisesRegex(TypeError, 'Value is not callable'):
      vs.Callable().apply(1)

    # Apply on function without wildcard arguments.
    f = lambda x: x
    self.assertEqual(vs.Callable().apply(f), f)
    self.assertEqual(vs.Callable([vs.Int()]).apply(f), f)
    self.assertEqual(vs.Callable(kw=[('x', vs.Int())]).apply(f), f)
    with self.assertRaisesRegex(
        TypeError, '.* only take 1 positional arguments, while 2 is required'):
      vs.Callable([vs.Int(), vs.Int()]).apply(f)
    with self.assertRaisesRegex(
        TypeError, 'Keyword argument \'y\' does not exist in .*'):
      vs.Callable(kw=[('y', vs.Int())]).apply(f)

    # Apply on function with wildcard positional args.
    f = lambda *args: sum(args)
    self.assertEqual(vs.Callable().apply(f), f)
    self.assertEqual(vs.Callable([vs.Int()]).apply(f), f)
    with self.assertRaisesRegex(TypeError,
                                'Keyword argument \'y\' does not exist in .*'):
      vs.Callable(kw=[('y', vs.Int())]).apply(f)

    with self.assertRaisesRegex(TypeError, 'Expect .*Functor'):
      vs.Functor().apply(f)

    # Apply on function with wildcard keyword args.
    f = lambda **kwargs: sum(kwargs.values())
    self.assertEqual(vs.Callable().apply(f), f)
    self.assertEqual(
        vs.Callable(kw=[('a', vs.Int())]).apply(f), f)
    with self.assertRaisesRegex(
        TypeError, '.* only take 0 positional arguments, while 1 is required'):
      vs.Callable([vs.Int()]).apply(f)

  def test_instantiation(self):
    with self.assertRaisesRegex(TypeError, '.* cannot be instantiated'):
      vs.Callable()()

  def test_apply_on_callable_object(self):

    class CallableObject:

      def __call__(self, x, y):
        pass

    f = CallableObject()
    self.assertEqual(vs.Callable().apply(f), f)
    self.assertEqual(vs.Callable([vs.Int()]).apply(f), f)
    self.assertEqual(vs.Callable(kw=[('x', vs.Int())]).apply(f), f)

    with self.assertRaisesRegex(
        TypeError, '.* only take 2 positional arguments, while 3 is required'):
      vs.Callable([vs.Int(), vs.Int(), vs.Int()]).apply(f)

    with self.assertRaisesRegex(
        TypeError, 'Keyword argument \'z\' does not exist'):
      vs.Callable(kw=[('z', vs.Int())]).apply(f)

    with self.assertRaisesRegex(TypeError, 'Expect .*Functor'):
      vs.Functor().apply(f)

    self.assertEqual(vs.Callable().apply(CallableObject), CallableObject)

  def test_apply_with_transform(self):

    class CallableObject:
      def __init__(self, value):
        self.value = value

      def __call__(self):
        return self.value + 1

    def _value_is_one(func):
      if func.value != 1:
        raise ValueError('Value should be one')
      return func

    f = CallableObject(1)
    self.assertIs(vs.Callable(transform=_value_is_one).apply(f), f)
    with self.assertRaisesRegex(ValueError, 'Value should be one \\(path=\\)'):
      vs.Callable(transform=_value_is_one).apply(CallableObject(0))

  def test_apply_on_functor(self):

    class FunctorWithRegularArgs(utils.Functor):

      __signature__ = Signature(
          callable_type=callable_signature.CallableType.FUNCTION,
          name='foo',
          module_name='__main__',
          args=[
              Argument('a', Argument.Kind.POSITIONAL_OR_KEYWORD, vs.Int()),
              Argument('b', Argument.Kind.POSITIONAL_OR_KEYWORD, vs.Str()),
          ])

      def __init__(self, value):
        self.value = value

      def __call__(self, a, b):
        del a, b

    f = FunctorWithRegularArgs(1)
    self.assertEqual(vs.Callable().apply(f), f)
    self.assertEqual(vs.Callable([vs.Int()]).apply(f), f)
    self.assertEqual(
        vs.Callable([vs.Int(), vs.Str()]).apply(f), f)
    self.assertEqual(
        vs.Callable(kw=[('a', vs.Int())]).apply(f), f)
    self.assertEqual(vs.Functor().apply(f), f)
    self.assertEqual(vs.Functor([vs.Int()]).apply(f), f)
    self.assertEqual(vs.Functor(returns=vs.Any()).apply(f), f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec of positional argument 0 is not compatible'):
      vs.Callable([vs.Str()]).apply(f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec of keyword argument \'b\' is not compatible'):
      vs.Callable(kw=[('b', vs.Int())]).apply(f)

    with self.assertRaisesRegex(
        TypeError, '.* only take 2 positional arguments, while 3 is required'):
      vs.Callable([vs.Int(), vs.Str(), vs.Int()]).apply(f)

    with self.assertRaisesRegex(TypeError,
                                'Keyword argument \'c\' does not exist'):
      vs.Callable(kw=[('c', vs.Int())]).apply(f)

  def test_apply_on_functor_with_varargs(self):

    class FunctorWithVarArgs(utils.Functor):

      __signature__ = Signature(
          callable_type=callable_signature.CallableType.FUNCTION,
          name='foo',
          module_name='__main__',
          args=[
              Argument(
                  'a', Argument.Kind.POSITIONAL_OR_KEYWORD, vs.Int()
              ),
              Argument(
                  'b', Argument.Kind.POSITIONAL_OR_KEYWORD, vs.Str()
              )
          ],
          varargs=Argument(
              'args', Argument.Kind.VAR_POSITIONAL, vs.List(vs.Int())
          ),
          varkw=Argument(
              'kwargs',
              Argument.Kind.VAR_KEYWORD,
              vs.Dict([(ks.StrKey(), vs.Int())])
          ),
          return_value=vs.Object(ValueError))

      def __init__(self, value):
        self.value = value

      def __call__(self, a, b, *args, **kwargs):
        del a, b, args, kwargs

    f = FunctorWithVarArgs(1)
    self.assertEqual(vs.Callable().apply(f), f)
    self.assertEqual(vs.Callable([vs.Int()]).apply(f), f)
    self.assertEqual(vs.Callable([vs.Int(), vs.Str(), vs.Int()]).apply(f), f)
    self.assertEqual(vs.Callable(kw=[('a', vs.Int())]).apply(f), f)
    self.assertEqual(vs.Callable(kw=[('c', vs.Int())]).apply(f), f)
    self.assertEqual(vs.Functor().apply(f), f)
    self.assertEqual(vs.Functor([vs.Int()]).apply(f), f)
    self.assertEqual(vs.Functor(returns=vs.Any()).apply(f), f)
    self.assertEqual(vs.Functor(returns=vs.Object(Exception)).apply(f), f)
    self.assertEqual(vs.Functor(returns=vs.Object(ValueError)).apply(f), f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec of positional argument 0 is not compatible'):
      vs.Callable([vs.Str()]).apply(f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec of keyword argument \'b\' is not compatible'):
      vs.Callable(kw=[('b', vs.Int())]).apply(f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec of positional argument 2 is not compatible '
        'with the value spec of \\*args'):
      vs.Callable([vs.Int(), vs.Str(), vs.Str()]).apply(f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec of keyword argument \'c\' is not compatible '
        'with the value spec of \\*\\*kwargs'):
      vs.Callable(kw=[('c', vs.Str())]).apply(f)

    with self.assertRaisesRegex(
        TypeError, 'Value spec for return value is not compatible'):
      vs.Callable(returns=vs.Object(KeyError)).apply(f)

  def test_is_compatible(self):

    class CallableObject:

      def __call__(self, x, y):
        return x + y

    self.assertTrue(vs.Callable().noneable().is_compatible(vs.Callable()))
    self.assertTrue(vs.Callable().is_compatible(vs.Callable([vs.Int()])))
    self.assertTrue(vs.Callable().is_compatible(
        vs.Callable(kw=[('a', vs.Int())])))
    self.assertTrue(vs.Callable().is_compatible(
        vs.Functor(kw=[('a', vs.Int())])))

    self.assertTrue(vs.Callable().is_compatible(vs.Object(CallableObject)))
    self.assertTrue(
        vs.Callable(kw=[('x', vs.Any())]).is_compatible(
            vs.Object(CallableObject)))
    self.assertTrue(
        vs.Callable(kw=[('x', vs.Any()), ('y', vs.Any())]).is_compatible(
            vs.Object(CallableObject)))

    self.assertFalse(
        vs.Callable([vs.Int()]).is_compatible(
            vs.Callable(kw=[('a', vs.Int())])))
    self.assertFalse(vs.Callable().is_compatible(vs.Callable().noneable()))
    self.assertFalse(vs.Callable([vs.Int()]).is_compatible(vs.Callable()))
    self.assertFalse(
        vs.Callable([vs.Int(min_value=0)]).is_compatible(
            vs.Callable([vs.Int(max_value=-1)])))
    self.assertFalse(
        vs.Callable(kw=[('a', vs.Int())]).is_compatible(vs.Callable()))
    self.assertFalse(
        vs.Callable(kw=[('a', vs.Int())]).is_compatible(
            vs.Callable(kw=[('b', vs.Int())])))
    self.assertFalse(
        vs.Callable(kw=[('a', vs.Int())]).is_compatible(vs.Object(Exception)))
    self.assertFalse(
        vs.Callable(kw=[('a', vs.Int())]).is_compatible(
            vs.Callable(kw=[('a', vs.Str())])))
    self.assertFalse(
        vs.Callable(returns=vs.Int()).is_compatible(
            vs.Callable(returns=vs.Str())))

  def test_extend(self):
    self.assertEqual(
        vs.Callable().extend(vs.Callable().noneable()), vs.Callable())
    self.assertEqual(
        vs.Callable(kw=[('a', vs.Str())]).extend(
            vs.Callable([vs.Int()], returns=vs.Any())),
        vs.Callable([vs.Int()], kw=[('a', vs.Str())], returns=vs.Any()))

  def test_freeze(self):
    self.assertFalse(vs.Callable().frozen)

    f = lambda: 1
    v = vs.Callable().freeze(f)
    self.assertTrue(v.frozen)
    self.assertIs(v.default, f)
    self.assertIs(v.apply(f), f)
    self.assertIs(v.apply(typed_missing.MISSING_VALUE), f)
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply(lambda: 2)

    v = vs.Callable().freeze(f)
    self.assertTrue(v.frozen)
    self.assertIs(v.default, f)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Callable().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Callable().freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Callable())
    self.assert_json_conversion(
        vs.Callable([vs.Int(), vs.Object(P)], returns=vs.Int())
    )
    self.assert_json_conversion(
        vs.Callable(
            kw=[('x', vs.Int()), ('y', vs.Object(P))], returns=vs.Any(int)
        )
    )
    x = vs.Callable([vs.Int()], default=lambda x: x + 1).noneable()
    y = utils.from_json(x.to_json())
    self.assert_json_conversion(
        vs.Callable([vs.Int()], default=lambda x: x + 1).noneable()
    )
    self.assert_json_conversion(vs.Callable([vs.Int()]).freeze(lambda x: x + 1))

    def validator(x):
      del x

    self.assert_json_conversion(vs.Callable(transform=validator))
    self.assert_json_conversion_key(vs.Callable(), 'pyglove.typing.Callable')

    # Functor.
    self.assert_json_conversion(vs.Functor())
    self.assert_json_conversion(
        vs.Functor(
            [vs.Int(), vs.Object(P)],
            kw=[('x', vs.Int()), ('y', vs.Object(P))],
            returns=vs.Any(int),
        ).noneable()
    )
    self.assert_json_conversion_key(vs.Functor(), 'pyglove.typing.Functor')


class TypeTest(ValueSpecTest):
  """Tests for `Type`."""

  def test_generic(self):
    self.assertEqual(vs.Type[str], vs.Type(str))
    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Type` requires 1 type argument'):
      _ = vs.Type[str, str]

  def test_init(self):
    with self.assertRaisesRegex(TypeError, '.* is not a type'):
      _ = vs.Type(1)

  def test_value_type(self):
    self.assertEqual(vs.Type(Exception).value_type, type)
    self.assertEqual(vs.Type('A').value_type, type)

  def test_forward_refs(self):
    self.assertEqual(vs.Type(Exception).forward_refs, set())
    self.assertEqual(vs.Type('A').forward_refs, set([forward_ref('A')]))

  def test_type_resolved(self):
    self.assertTrue(vs.Type(Exception).type_resolved)
    self.assertTrue(vs.Type('BoolTest').type_resolved)
    self.assertFalse(vs.Type('A').type_resolved)

  def test_type(self):
    self.assertIs(vs.Type(int).type, int)
    self.assertIs(vs.Type(Exception).type, Exception)
    self.assertIs(vs.Type('BoolTest').type, BoolTest)

    class G(typing.Generic[typing.TypeVar('T1'), typing.TypeVar('T2')]):
      pass

    class G1(G[int, str]):
      pass

    self.assertIs(vs.Type(G).type, G)
    self.assertIs(vs.Type(G[int, str]).type, G[int, str])
    self.assertIs(vs.Type(G[int, str]).apply(G1), G1)

    with self.assertRaisesRegex(TypeError, '.* does not exist'):
      _ = vs.Type('A').type

    class A:
      pass

    with simulate_forward_declaration(A):
      self.assertIs(vs.Type('A').type, A)

  def test_default(self):
    self.assertEqual(vs.Type(Exception).default, typed_missing.MISSING_VALUE)
    self.assertEqual(vs.Type(Exception, default=ValueError).default, ValueError)

  def test_noneable(self):
    self.assertFalse(vs.Type(Exception).is_noneable)
    self.assertTrue(vs.Type(Exception).noneable().is_noneable)
    self.assertFalse(vs.Type(Exception).noneable(False).is_noneable)
    self.assertFalse(vs.Type(Exception).noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Type(Exception)), 'Type(<class \'Exception\'>)')
    self.assertEqual(
        repr(vs.Type(Exception).noneable()),
        'Type(<class \'Exception\'>, default=None, noneable=True)'
    )
    self.assertEqual(
        repr(vs.Type(Exception).noneable().freeze()),
        'Type(<class \'Exception\'>, default=None, noneable=True, frozen=True)'
    )

  def test_annotation(self):
    self.assertEqual(vs.Type(Exception).annotation, typing.Type[Exception])
    self.assertEqual(vs.Type('BoolTest').annotation, typing.Type[BoolTest])
    self.assertEqual(vs.Type('A').annotation, typing.Type['A'])
    self.assertEqual(
        vs.Type(Exception).noneable().annotation,
        typing.Optional[typing.Type[Exception]])

  def test_eq(self):
    t = vs.Type(Exception)
    self.assertEqual(t, t)
    self.assertEqual(vs.Type(Exception), vs.Type(Exception))
    self.assertEqual(vs.Type('A'), vs.Type('A'))

    class A:
      pass

    self.assertNotEqual(vs.Type('A'), vs.Type(A))
    with simulate_forward_declaration(A):
      self.assertEqual(vs.Type('A'), vs.Type(A))

    self.assertEqual(
        vs.Type(Exception).noneable(),
        vs.Type(Exception).noneable())
    self.assertEqual(
        vs.Type(Exception, default=ValueError),
        vs.Type(Exception, default=ValueError))
    self.assertNotEqual(vs.Type(Exception), vs.Type(int))
    self.assertNotEqual(
        vs.Type(Exception),
        vs.Type(Exception).noneable())
    self.assertNotEqual(
        vs.Type(Exception), vs.Type(Exception, default=ValueError))

  def test_instantiate(self):
    self.assertIs(vs.Type[str](), str)

  def test_apply(self):
    self.assertEqual(vs.Type(Exception).apply(Exception), Exception)
    self.assertEqual(vs.Type(Exception).apply(ValueError), ValueError)
    self.assertIsNone(vs.Type(Exception).noneable().apply(None))

    v = vs.Type('A')

    # Before 'A' can be resolved, v could accept any type.
    self.assertIs(v.apply(int), int)

    class A:
      pass

    with simulate_forward_declaration(A):
      self.assertIs(v.apply(A), A)

      # After 'A' can be resolved, v could only accept 'A'.
      with self.assertRaisesRegex(ValueError, '.* is not a subclass of .*'):
        _ = v.apply(int)

    with self.assertRaisesRegex(ValueError, '.* is not a subclass of .*'):
      vs.Type(Exception).apply(int)

    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Type(Exception).apply(None)

  def test_is_compatible(self):
    self.assertTrue(vs.Type(Exception).is_compatible(vs.Type(Exception)))
    self.assertTrue(vs.Type(Exception).is_compatible(vs.Type(ValueError)))

    # Before `A` can be accepted, it's always considered compatible.
    self.assertTrue(vs.Type('A').is_compatible(vs.Type(Exception)))
    self.assertTrue(vs.Type(Exception).is_compatible(vs.Type('A')))

    # After `A` can be accepted, it can only accept subclasses of `A`.
    class A:
      pass

    class B(A):
      pass

    with simulate_forward_declaration(A, B):
      self.assertTrue(vs.Type('A').is_compatible(vs.Type('A')))
      self.assertTrue(vs.Type('A').is_compatible(vs.Type('B')))
      self.assertFalse(vs.Type('B').is_compatible(vs.Type('A')))
      self.assertFalse(vs.Type(Exception).is_compatible(vs.Type('A')))
      self.assertFalse(vs.Type('A').is_compatible(vs.Type(Exception)))

    self.assertTrue(
        vs.Type(Exception).noneable().is_compatible(vs.Type(ValueError)))
    self.assertFalse(
        vs.Type(Exception).is_compatible(vs.Type(ValueError).noneable()))
    self.assertFalse(vs.Type(Exception).is_compatible(vs.Type(int)))

    class G(typing.Generic[typing.TypeVar('T1'), typing.TypeVar('T2')]):
      pass

    class G1(G[int, str]):
      pass

    self.assertTrue(vs.Type(G[int, str]).is_compatible(vs.Type(G1)))
    self.assertTrue(
        vs.Type(G[typing.Any, typing.Any]).is_compatible(vs.Type(G1)))
    self.assertTrue(
        vs.Type(G[typing.Any, typing.Any]).is_compatible(
            vs.Type(G[int, str])))
    self.assertFalse(vs.Type(G[str, int]).is_compatible(vs.Type(G[int, int])))
    self.assertFalse(vs.Type(G[str, int]).is_compatible(vs.Type(G1)))

  def test_extend(self):
    # Child may make a parent default value not specified.
    self.assertEqual(
        vs.Type(Exception).extend(
            vs.Type(Exception, default=ValueError)).default,
        typed_missing.MISSING_VALUE)

    # Child may extend a noneable base into non-noneable.
    self.assertFalse(
        vs.Type(Exception).extend(vs.Type(Exception).noneable()).is_noneable)

    # Child cannot extend a base of different type.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Type(Exception).extend(vs.Type(ValueError))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Type(Exception).noneable().extend(vs.Type(Exception))

  def test_freeze(self):
    self.assertFalse(vs.Type(Exception).frozen)

    e = ValueError
    v = vs.Type(Exception).freeze(e)
    self.assertTrue(v.frozen)
    self.assertIs(v.default, e)
    self.assertIs(v.apply(e), e)
    self.assertIs(v.apply(typed_missing.MISSING_VALUE), e)
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply(KeyError)

    v = vs.Type(Exception, default=e).freeze()
    self.assertTrue(v.frozen)
    self.assertIs(v.default, e)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Type(Exception).extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Type(Exception).freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Type(Exception))
    self.assert_json_conversion(vs.Type(typing.List[int]))
    self.assert_json_conversion(vs.Type(Exception).noneable())
    self.assert_json_conversion(vs.Type(Exception).freeze(ValueError))
    self.assert_json_conversion_key(vs.Type(Exception), 'pyglove.typing.Type')


class UnionTest(ValueSpecTest):
  """Tests for `Union`."""

  def test_generic(self):
    self.assertEqual(vs.Union[int, None], vs.Int().noneable())
    self.assertEqual(vs.Union[int, str], vs.Union([vs.Int(), vs.Str()]))
    self.assertEqual(vs.Union[int, str, None],
                     vs.Union([vs.Int(), vs.Str()]).noneable())
    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Union` requires at least 2 type arguments'):
      _ = vs.Union[str]

  def setUp(self):
    super().setUp()

    class A:

      def __call__(self):
        pass

    class B(A):
      pass

    # pylint: disable=invalid-name
    self.A = A
    self.B = B
    # pylint: enable=invalid-name

  def test_value_type(self):
    self.assertEqual(
        set(vs.Union([vs.Int(), vs.Bool()]).value_type),
        set([int, bool]))
    v = vs.Union([vs.Object('A'), vs.Object('B')])
    with simulate_forward_declaration(self.A, self.B):
      self.assertEqual(set(v.value_type), set([self.A, self.B]))

    v = vs.Union(
        [vs.Int(), vs.Object('A'), vs.Union([vs.Int(), vs.Float()]).noneable()]
    )
    with simulate_forward_declaration(self.A):
      self.assertEqual(set(v.value_type), set((int, self.A, float)))

  def test_forward_refs(self):
    self.assertEqual(
        vs.Union([vs.Int(), vs.Object(self.A)]).forward_refs, set()
    )
    self.assertEqual(
        vs.Union([vs.Int(), vs.Object('Foo')]).forward_refs,
        set([forward_ref('Foo')]),
    )
    self.assertEqual(
        vs.Union([
            vs.Int(),
            vs.Object('Bar'),
            vs.Union([
                vs.Float(),
                vs.Object('Foo'),
            ]).noneable(),
        ]).forward_refs,
        set([forward_ref('Bar'), forward_ref('Foo')]),
    )

  def test_type_resolved(self):
    self.assertTrue(vs.Union([vs.Int(), vs.Float()]).type_resolved)
    self.assertFalse(vs.Union([vs.Object('A'), vs.Float()]).type_resolved)

    class A:
      pass

    with simulate_forward_declaration(A):
      self.assertTrue(vs.Union([vs.Object('A'), vs.Float()]).type_resolved)

  def test_default(self):
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()]).default,
        typed_missing.MISSING_VALUE)
    self.assertIsNone(
        vs.Union([vs.Int(), vs.Bool()]).noneable().default)
    self.assertEqual(vs.Union([vs.Int(), vs.Bool()], 1).default, 1)

  def test_noneable(self):
    self.assertFalse(vs.Union([vs.Int(), vs.Bool()]).is_noneable)
    self.assertTrue(
        vs.Union([vs.Int(), vs.Bool()]).noneable().is_noneable)
    self.assertFalse(
        vs.Union([vs.Int(), vs.Bool()]).candidates[0].is_noneable)
    self.assertTrue(
        vs.Union([vs.Int(), vs.Bool()]).noneable().candidates[0].is_noneable
    )
    self.assertTrue(
        vs.Union([vs.Int().noneable(), vs.Bool()]).is_noneable)
    self.assertFalse(
        vs.Union([vs.Int().noneable(), vs.Bool()]).has_default)
    self.assertTrue(
        vs.Union([vs.Int().noneable(), vs.Bool()]).candidates[0].has_default
    )
    self.assertIsNone(
        vs.Union(
            [vs.Int(), vs.Bool()]
        ).noneable().default
    )
    self.assertFalse(
        vs.Union(
            [vs.Int(), vs.Bool()]
        ).noneable(use_none_as_default=False).has_default
    )
    self.assertTrue(
        vs.Union(
            [vs.Int(), vs.Bool()]
        ).noneable().candidates[0].is_noneable
    )
    self.assertFalse(
        vs.Union(
            [vs.Int(), vs.Bool()]
        ).noneable().candidates[0].has_default
    )
    self.assertFalse(
        vs.Union(
            [vs.Int().noneable(), vs.Bool()]
        ).noneable(False).candidates[0].is_noneable
    )
    self.assertFalse(
        vs.Union(
            [vs.Int().noneable(), vs.Bool()]
        ).noneable(False).candidates[0].has_default
    )

  def test_str(self):
    self.assertEqual(
        repr(vs.Union([vs.Int(), vs.Bool()])), 'Union([Int(), Bool()])')
    self.assertEqual(
        repr(vs.Union([vs.Int(), vs.Bool()], default=1).freeze()),
        'Union([Int(), Bool()], default=1, frozen=True)')
    self.assertEqual(
        repr(vs.Union([vs.Int(), vs.Bool()], default=1).noneable()),
        'Union([Int(noneable=True), '
        'Bool(noneable=True)], default=1, noneable=True)')

  def test_annotation(self):
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()]).annotation, typing.Union[int, bool])
    self.assertEqual(
        vs.Union([vs.Int(), vs.Union([vs.Bool(), vs.Str()])]).annotation,
        typing.Union[int, typing.Union[bool, str]])

  def test_eq(self):
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()]),
        vs.Union([vs.Int(), vs.Bool()]))
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()]),
        vs.Union([vs.Bool(), vs.Int()]))
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()], 1),
        vs.Union([vs.Bool(), vs.Int()], 1))

    self.assertNotEqual(
        vs.Union([vs.Int(), vs.Bool()]), vs.Int())
    self.assertNotEqual(
        vs.Union([vs.Int(), vs.Bool()]),
        vs.Union([vs.Int(), vs.Str()]))
    self.assertNotEqual(
        vs.Union([vs.Int(), vs.Bool(), vs.Str()]),
        vs.Union([vs.Int(), vs.Str()]))
    self.assertNotEqual(
        vs.Union([vs.Int(), vs.Bool()]),
        vs.Union([vs.Int(), vs.Bool()]).noneable())
    self.assertNotEqual(
        vs.Union([vs.Int(min_value=0), vs.Bool()]),
        vs.Union([vs.Int(), vs.Bool()]))
    self.assertNotEqual(
        vs.Union([vs.Int(), vs.Bool()], 1),
        vs.Union([vs.Int(), vs.Bool()]))
    self.assertNotEqual(
        vs.Union([vs.Int(), vs.Enum('abc', [True, 'abc'])]),
        vs.Union([vs.Int(), vs.Any(), vs.Bool()]))

  def test_bad_init(self):
    with self.assertRaisesRegex(
        ValueError,
        'Argument \'candidates\' must be a list of at least 2 elements'):
      vs.Union(1)

    with self.assertRaisesRegex(
        ValueError,
        'Argument \'candidates\' must be a list of at least 2 elements'):
      vs.Union([vs.Int()])

    with self.assertRaisesRegex(
        TypeError, 'Cannot convert 1 to `pg.typing.ValueSpec`'
    ):
      vs.Union([1, 2])

    with self.assertRaisesRegex(
        ValueError, 'Found 2 value specs of the same type '):
      vs.Union([vs.Int(min_value=1), vs.Int(max_value=2)])

  def test_get_candidate(self):
    self.assertEqual(
        vs.Union([vs.Int(), vs.Float()]).get_candidate(vs.Float()), vs.Float())

    self.assertIsNone(
        vs.Union([vs.Int(), vs.Float()]).get_candidate(vs.Float(min_value=1)))

    self.assertEqual(
        vs.Union([vs.Object(self.A), vs.Object(self.B)]).get_candidate(
            vs.Object(self.B)),
        vs.Object(self.B))

    self.assertEqual(
        vs.Union([vs.Callable(), vs.Object(self.B)]).get_candidate(
            vs.Object(self.A)),
        vs.Object(self.B))

    self.assertEqual(
        vs.Union([vs.Callable(), vs.Int()]).get_candidate(vs.Callable()),
        vs.Callable())

    self.assertEqual(
        vs.Union([vs.Union([vs.Float(), vs.Int()]), vs.Str()]).get_candidate(
            vs.Int()),
        vs.Int())

    self.assertEqual(
        vs.Union([vs.Callable(), vs.Int()]).get_candidate(vs.Any()),
        vs.Callable())

  def test_instantiate(self):
    with self.assertRaisesRegex(
        TypeError, '.* cannot be instantiated'
    ):
      vs.Union[int, str]()

  def test_apply(self):
    self.assertEqual(vs.Union([vs.Int(), vs.Str()]).apply(1), 1)
    self.assertEqual(
        vs.Union([vs.Int(), vs.Str()]).apply('abc'), 'abc')
    self.assertIsNone(
        vs.Union([vs.Int(), vs.Str()]).noneable().apply(None))
    self.assertEqual(
        vs.Union([vs.Int(), vs.Str()]).apply(
            typed_missing.MISSING_VALUE, allow_partial=True),
        typed_missing.MISSING_VALUE)

    v = vs.Union([vs.Int(), vs.Object('A')])

    # Before `A` could be resolved, `v` can accept anything.
    self.assertEqual(v.apply('foo'), 'foo')

    # After `A` is resolved, `v` can only accept subclasses of A.
    class A:
      pass

    class B(A):
      pass

    b = B()
    with simulate_forward_declaration(A):
      self.assertIs(v.apply(b), b)
      with self.assertRaisesRegex(TypeError, 'Expect .* but encountered .*'):
        _ = v.apply('foo')

    # Union with strong-type and non-strong-type candidates.
    self.assertEqual(
        vs.Union([typing.Callable[[int], int], str]).apply('foo'), 'foo'
    )
    # Union with type conversion.
    self.assertIsInstance(
        vs.Union([int, str]).apply(datetime.datetime.now()), int
    )

    # Bad cases.
    with self.assertRaisesRegex(ValueError, 'Value cannot be None'):
      vs.Union([vs.Int(), vs.Str()]).apply(None)

    with self.assertRaisesRegex(
        TypeError, 'Expect \\(.*\\) but encountered <(type|class) \'list\'>.'):
      vs.Union([vs.Int(), vs.Str()]).apply([])

    with self.assertRaisesRegex(
        TypeError, '1 does not match any candidate of .*'
    ):
      vs.Union([typing.Callable[[int], int], str]).apply(1)

  def test_is_compatible(self):
    self.assertTrue(
        vs.Union([vs.Int(), vs.Bool()]).is_compatible(
            vs.Union([vs.Bool(), vs.Int()])))

    self.assertTrue(
        vs.Union([vs.Int(), vs.Bool(), vs.Str()]).is_compatible(
            vs.Union([vs.Int(), vs.Str()])))

    self.assertTrue(
        vs.Union([vs.Object(self.A), vs.Bool()]).is_compatible(
            vs.Union([vs.Object(self.B), vs.Bool()])))

    self.assertTrue(
        vs.Union([vs.Int(), vs.Bool()]).noneable().is_compatible(
            vs.Int(min_value=1).noneable()))

    self.assertFalse(vs.Union([vs.Int(), vs.Bool()]).is_compatible(vs.Str()))

    self.assertFalse(
        vs.Union([vs.Int(min_value=1), vs.Bool()]).is_compatible(vs.Int()))

    self.assertFalse(
        vs.Union([vs.Int(min_value=1), vs.Bool()]).is_compatible(
            vs.Union([vs.Int(), vs.Bool()])))

    self.assertFalse(
        vs.Union([vs.Int(), vs.Bool()]).is_compatible(vs.Int().noneable()))

    self.assertFalse(
        vs.Union([vs.Object(self.B), vs.Bool()]).is_compatible(
            vs.Object(self.A)))

  def test_extend(self):
    # Child without constraints will inheirt constraints.
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()]).extend(
            vs.Union([vs.Bool(), vs.Int(min_value=0)])).candidates[0],
        vs.Int(min_value=0))

    # Narrow constraint.
    self.assertEqual(
        vs.Union([vs.Int(), vs.Bool()]).extend(
            vs.Union([vs.Bool(), vs.Str(), vs.Int(min_value=0)])),
        vs.Union([vs.Int(min_value=0), vs.Bool()]))

    self.assertFalse(
        vs.Union([vs.Int(), vs.Str()]).extend(
            vs.Union([vs.Int(), vs.Str()]).noneable()).is_noneable)

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type'):
      vs.Union([vs.Int(), vs.Bool()]).extend(vs.Int())

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible value spec .*'):
      vs.Union([vs.Int(), vs.Bool()]).extend(
          vs.Union([vs.Str(), vs.Bool()]))

    # Child cannot extend a non-noneable base to noneable.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: None is not allowed in base spec.'):
      vs.Union([vs.Int(), vs.Bool()]).noneable().extend(
          vs.Union([vs.Int(), vs.Bool()]))

    # Test enum of different values cannot be extended.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: 1 is not an acceptable value'):
      vs.Union([vs.Enum(1, [1, 2]), vs.Int()]).extend(
          vs.Union([vs.Enum('a', ['a', 'b']), vs.Int()]))

    # Child with larger max_size cannot extend base with smaller max_size.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: max_value is larger.'):
      vs.Union([vs.Int(max_value=100), vs.Bool()]).extend(
          vs.Union([vs.Int(max_value=0), vs.Bool()]))

    # Test vs.Object
    vs.Union([vs.Object(int), vs.Object(float)])
    with self.assertRaisesRegex(
        ValueError, 'Found 2 value specs of the same type'):
      vs.Union([vs.Object(int), vs.Object(int)])

  def test_freeze(self):
    self.assertFalse(vs.Union([vs.Int(), vs.Str()]).frozen)

    v = vs.Union([vs.Int(), vs.Str()]).freeze(1)
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 1)
    self.assertEqual(v.apply(1), 1)
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), 1)
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply(2)

    v = vs.Union([vs.Int(), vs.Str()], default='foo').freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 'foo')

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec.'):
      vs.Str().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Union([vs.Int(), vs.Str()]).freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Union([vs.Int(), vs.Str()]))
    self.assert_json_conversion(vs.Union([vs.Int(), vs.Str()]).noneable())
    self.assert_json_conversion(vs.Union([vs.Int(), vs.Str()], default=1))
    self.assert_json_conversion(vs.Union([vs.Int(), vs.Str()]).freeze(1))
    self.assert_json_conversion_key(
        vs.Union([vs.Int(), vs.Str()]), 'pyglove.typing.Union')


class GenericTypeAliasesTest(ValueSpecTest):
  """Tests for generic type aliases."""

  def test_sequence(self):
    self.assertEqual(vs.Sequence[int], vs.Union([vs.List(int), vs.Tuple(int)]))
    self.assertEqual(vs.Sequence[vs.Union[int, str]],
                     vs.Union([vs.List(vs.Union[int, str]),
                               vs.Tuple(vs.Union[int, str])]))
    with self.assertRaisesRegex(
        TypeError, 'Generic type alias .* cannot be instantiated'):
      vs.Sequence(int)

    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Sequence` requires 1 type argument'):
      _ = vs.Sequence[int, str]

  def test_optional(self):
    self.assertEqual(vs.Optional[int], vs.Int().noneable())
    self.assertEqual(vs.Optional[Exception], vs.Object(Exception).noneable())
    with self.assertRaisesRegex(
        TypeError, 'Generic type alias .* cannot be instantiated'):
      vs.Optional(int)
    with self.assertRaisesRegex(
        TypeError, '`pg.typing.Optional` requires 1 type argument'):
      _ = vs.Optional[int, str]


class AnyTest(ValueSpecTest):
  """Tests for `Any`."""

  def test_value_type(self):
    self.assertEqual(vs.Any().value_type, object)

  def test_default(self):
    self.assertEqual(vs.Any().default, typed_missing.MISSING_VALUE)
    self.assertIsNone(vs.Any().noneable().default)
    self.assertEqual(vs.Any(True).default, True)

  def test_noneable(self):
    self.assertTrue(vs.Any().is_noneable)
    self.assertFalse(vs.Any().has_default)
    self.assertTrue(vs.Any().noneable().is_noneable)
    self.assertTrue(vs.Any().noneable().has_default)
    self.assertFalse(vs.Any().noneable(False).is_noneable)
    self.assertFalse(vs.Any().noneable().noneable(False).has_default)

  def test_repr(self):
    self.assertEqual(repr(vs.Any()), 'Any()')
    self.assertEqual(repr(vs.Any(1)), 'Any(default=1)')
    self.assertEqual(repr(vs.Any(1).freeze()), 'Any(default=1, frozen=True)')

  def test_str(self):
    self.assertEqual(str(vs.Any()), 'Any()')
    self.assertEqual(str(vs.Any(1)), 'Any(\n  default=1\n)')
    self.assertEqual(
        str(vs.Any(1).freeze()), 'Any(\n  default=1,\n  frozen=True\n)'
    )

  def test_annotation(self):
    self.assertEqual(vs.Any().annotation, typed_missing.MISSING_VALUE)
    self.assertEqual(
        vs.Any().noneable().annotation, typed_missing.MISSING_VALUE
    )
    self.assertEqual(vs.Any(annotation=int).noneable().annotation, int)

  def test_eq(self):
    self.assertEqual(vs.Any(), vs.Any())
    self.assertEqual(vs.Any(True), vs.Any(True))
    self.assertNotEqual(vs.Any(), vs.Int())
    self.assertNotEqual(vs.Any(True), vs.Any())

  def test_instantiate(self):
    with self.assertRaisesRegex(TypeError, '.* cannot be instantiated'):
      vs.Any()()

  def test_apply(self):
    self.assertEqual(vs.Any().apply(True), True)
    self.assertEqual(vs.Any().apply(1), 1)
    self.assertIsNone(vs.Any().apply(None))

  def test_apply_with_transform(self):
    def _value_is_none(value):
      if value is not None:
        raise ValueError('Value should be None.')
      return value

    self.assertIsNone(vs.Any(transform=_value_is_none).apply(None))

    with self.assertRaisesRegex(
        ValueError, 'Value should be None. \\(path=\\)'):
      vs.Any(transform=_value_is_none).apply(1)

  def test_is_compatible(self):
    self.assertTrue(vs.Any().is_compatible(vs.Int()))
    self.assertTrue(vs.Any().is_compatible(vs.Int().noneable()))

  def test_extend(self):
    # Child may change default value.
    self.assertEqual(vs.Any(False).extend(vs.Any(True)).default, False)

    # Child may make a parent default value not specified.
    self.assertTrue(vs.Any().extend(vs.Any(True)).default)

    # Child cannot extend a base with different type.
    with self.assertRaisesRegex(
        TypeError, '.* cannot extend .*: incompatible type.'):
      vs.Any().extend(vs.Int())

  def test_freeze(self):
    self.assertFalse(vs.Any().frozen)

    v = vs.Any().freeze(1)
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 1)
    self.assertEqual(v.apply(1), 1)
    self.assertEqual(v.apply(typed_missing.MISSING_VALUE), 1)
    with self.assertRaisesRegex(ValueError, 'Frozen field is not assignable.'):
      v.apply(2)

    v = vs.Any(default='foo').freeze()
    self.assertTrue(v.frozen)
    self.assertEqual(v.default, 'foo')

    with self.assertRaisesRegex(
        TypeError, '.* cannot extend a frozen value spec'):
      vs.Any().extend(v)

    with self.assertRaisesRegex(
        ValueError, 'Cannot freeze .* without a default value.'):
      vs.Any().freeze()

  def test_json_conversion(self):
    self.assert_json_conversion(vs.Any())
    self.assert_json_conversion(vs.Any().noneable())
    self.assert_json_conversion(vs.Any(int))
    self.assert_json_conversion(vs.Any(typing.Any))
    self.assert_json_conversion(vs.Any(default=1))
    self.assert_json_conversion(vs.Any().freeze(1))
    self.assert_json_conversion_key(vs.Any(), 'pyglove.typing.Any')


class TransformTest(ValueSpecTest):

  def test_skip_user_transform(self):
    v = vs.List(vs.Int())
    self.assertIs(v.skip_user_transform, v)

    vs.List(vs.Int(), transform=lambda k, f, v: v)
    self.assertEqual(v.skip_user_transform, vs.List(vs.Int()))

  def test_transform_on_custom_typing(self):

    class Ref(custom_typing.CustomTyping):

      def __init__(self, value):
        self.value = value

      def custom_apply(self, root_path, value_spec, **kwargs):
        return (False, Ref(value_spec.apply(self.value, **kwargs)))

      def __eq__(self, other):
        return isinstance(other, Ref) and self.value == other.value

      def __ne__(self, other):
        return not self.__eq__(other)

    class A:
      def __init__(self, value):
        self.value = value

      def __eq__(self, other):
        return isinstance(other, A) and self.value == other.value

      def __ne__(self, other):
        return not self.__eq__(other)

    v = vs.Object(A, transform=A)
    self.assertEqual(v.apply(Ref(1)), Ref(A(1)))


@contextlib.contextmanager
def simulate_forward_declaration(*module_level_symbols):
  try:
    for symbol in module_level_symbols:
      setattr(sys.modules[__name__], symbol.__name__, symbol)
    yield
  finally:
    for symbol in module_level_symbols:
      delattr(sys.modules[__name__], symbol.__name__)


def forward_ref(name):
  return class_schema.ForwardRef(sys.modules[__name__], name)


class EnsureValueSpecTest(unittest.TestCase):
  """Tests for `ensure_value_spec`."""

  def test_basics(self):
    self.assertEqual(
        vs.ensure_value_spec(
            vs.Int(min_value=1), vs.Int()),
        vs.Int(min_value=1)
    )

    self.assertEqual(
        vs.ensure_value_spec(
            vs.Int(min_value=1), vs.Number(int)
        ),
        vs.Int(min_value=1)
    )

    with self.assertRaisesRegex(
        TypeError, 'Source spec .* is not compatible with destination spec'):
      vs.ensure_value_spec(vs.Int(min_value=1), vs.Bool())

  def test_union(self):
    self.assertEqual(
        vs.ensure_value_spec(
            vs.Union([vs.Int(), vs.Str(regex='a.*')]),
            vs.Str()), vs.Str(regex='a.*')
    )

    with self.assertRaisesRegex(
        TypeError, 'Source spec .* is not compatible with destination spec'):
      vs.ensure_value_spec(
          vs.Union([vs.Int(), vs.Str()]),
          vs.Bool()
      )

  def test_any(self):
    self.assertIsNone(vs.ensure_value_spec(vs.Any(), vs.Int()))


if __name__ == '__main__':
  unittest.main()
