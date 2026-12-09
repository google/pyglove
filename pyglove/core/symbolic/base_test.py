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
import contextvars
import copy
import inspect
import os
import tempfile
import time
from typing import Any
import unittest

from pyglove.core import typing as pg_typing
from pyglove.core import utils
from pyglove.core import views
from pyglove.core.symbolic import base
from pyglove.core.symbolic.dict import Dict                      # pylint: disable=g-importing-member
from pyglove.core.symbolic.inferred import ValueFromParentChain  # pylint: disable=g-importing-member
from pyglove.core.symbolic.object import Object                  # pylint: disable=g-importing-member


class FieldUpdateTest(unittest.TestCase):
  """Tests for `pg.symbolic.FieldUpdate`."""

  def test_basics(self):
    x = Dict(x=1)
    f = pg_typing.Field('x', pg_typing.Int())
    update = base.FieldUpdate(utils.KeyPath('x'), x, f, 1, 2)
    self.assertEqual(update.path, 'x')
    self.assertIs(update.target, x)
    self.assertIs(update.field, f)
    self.assertEqual(update.old_value, 1)
    self.assertEqual(update.new_value, 2)

  def test_format(self):
    self.assertEqual(
        base.FieldUpdate(utils.KeyPath('x'), Dict(x=1), None, 1, 2).format(
            compact=True
        ),
        'FieldUpdate(parent_path=, path=x, old_value=1, new_value=2)',
    )

    self.assertEqual(
        base.FieldUpdate(
            utils.KeyPath('a'), Dict(x=Dict(a=1)).x, None, 1, 2
        ).format(compact=True),
        'FieldUpdate(parent_path=x, path=a, old_value=1, new_value=2)',
    )

  def test_eq_ne(self):
    x = Dict()
    f = pg_typing.Field('x', pg_typing.Int())
    self.assertEqual(
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2),
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2),
    )

    # Targets are not the same instance.
    self.assertNotEqual(
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2),
        base.FieldUpdate(utils.KeyPath('a'), Dict(), f, 1, 2),
    )

    # Fields are not the same instance.
    self.assertNotEqual(
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2),
        base.FieldUpdate(utils.KeyPath('b'), x, copy.copy(f), 1, 2),
    )

    self.assertNotEqual(
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2),
        base.FieldUpdate(utils.KeyPath('a'), x, f, 0, 2),
    )

    self.assertNotEqual(
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2),
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 1),
    )

    self.assertNotEqual(
        base.FieldUpdate(utils.KeyPath('a'), x, f, 1, 2), Dict()
    )


class HtmlTreeViewExtensionTest(unittest.TestCase):

  def assert_content(self, html, expected):
    expected = inspect.cleandoc(expected).strip()
    actual = html.content.strip()
    if actual != expected:
      print(actual)
    self.assertEqual(actual.strip(), expected)

  def test_to_html(self):

    class Foo(Object):
      x: int
      y: Any = 'foo'
      z: pg_typing.Int().freeze(1)

    # Disable tooltip.
    self.assert_content(
        Foo(x=1, y='foo').to_html(
            enable_summary_tooltip=False,
            enable_key_tooltip=False
        ),
        """
        <details open class="pyglove foo"><summary><div class="summary-title">Foo(...)</div></summary><div class="complex-value foo"><details open class="pyglove int"><summary><div class="summary-name">x</div><div class="summary-title">int</div></summary><span class="simple-value int">1</span></details><details open class="pyglove str"><summary><div class="summary-name">y</div><div class="summary-title">str</div></summary><span class="simple-value str">&#x27;foo&#x27;</span></details></div></details>
        """
    )
    # Hide frozen and default values.
    self.assert_content(
        Foo(x=1, y='foo').to_html(
            enable_summary_tooltip=False,
            enable_key_tooltip=False,
            collapse_level=0,
            key_style='label',
            extra_flags=dict(
                hide_frozen=True,
                hide_default_values=True
            )
        ),
        """
        <details class="pyglove foo"><summary><div class="summary-title">Foo(...)</div></summary><div class="complex-value foo"><table><tr><td><span class="object-key str">x</span></td><td><span class="simple-value int">1</span></td></tr></table></div></details>
        """
    )
    self.assert_content(
        Foo(x=1, y='foo').to_html(
            enable_summary_tooltip=False,
            enable_key_tooltip=False,
            collapse_level=0,
            extra_flags=dict(
                hide_frozen=True,
                hide_default_values=True
            )
        ),
        """
        <details class="pyglove foo"><summary><div class="summary-title">Foo(...)</div></summary><div class="complex-value foo"><details open class="pyglove int"><summary><div class="summary-name">x</div><div class="summary-title">int</div></summary><span class="simple-value int">1</span></details></div></details>
        """
    )
    # Use inferred values.
    x = Dict(x=Dict(y=ValueFromParentChain()), y=2)
    self.assert_content(
        x.x.to_html(
            enable_summary_tooltip=False,
            enable_key_tooltip=False,
            key_style='label',
            extra_flags=dict(
                use_inferred=False
            )
        ),
        """
        <details open class="pyglove dict"><summary><div class="summary-title">Dict(...)</div></summary><div class="complex-value dict"><table><tr><td><span class="object-key str">y</span></td><td><details class="pyglove value-from-parent-chain"><summary><div class="summary-title">ValueFromParentChain(...)</div></summary><div class="complex-value value-from-parent-chain"><span class="empty-container"></span></div></details></td></tr></table></div></details>
        """
    )
    self.assert_content(
        x.x.to_html(
            enable_summary_tooltip=False,
            enable_key_tooltip=False,
            key_style='label',
            extra_flags=dict(
                use_inferred=True
            )
        ),
        """
        <details open class="pyglove dict"><summary><div class="summary-title">Dict(...)</div></summary><div class="complex-value dict"><table><tr><td><span class="object-key str">y</span></td><td><span class="simple-value int">2</span></td></tr></table></div></details>
        """
    )
    # Test collapse level.
    v = Foo(1, Foo(2, Foo(3, Foo(4))))
    with views.view_options(key_style='label'):
      self.assertEqual(
          v.to_html(collapse_level=0).content.count('open'), 0
      )
      self.assertEqual(
          v.to_html(collapse_level=1).content.count('open'), 1
      )
      self.assertEqual(
          v.to_html(collapse_level=2).content.count('open'), 2
      )
      self.assertEqual(
          v.to_html(collapse_level=None).content.count('open'), 4
      )


_CONTEXT_BYPASS_SENTINEL_CALLED = []


def _context_bypass_sentinel(value):
  _CONTEXT_BYPASS_SENTINEL_CALLED.append(value)
  return value


class TrustedFromJsonStrContextTest(unittest.TestCase):
  """Tests that pg.from_json_str(..., trusted=False) blocks __context__ bypass."""

  def setUp(self):
    super().setUp()
    _CONTEXT_BYPASS_SENTINEL_CALLED.clear()

  def test_trusted_false_blocks_valuespec_transform_in_context_shared_objects(
      self,
  ):
    sentinel_name = (
        f'{_context_bypass_sentinel.__module__}.'
        f'{_context_bypass_sentinel.__qualname__}'
    )
    for kind in ('function', 'method', 'type'):
      payload = (
          '{"__context__": {"shared_objects": [{'
          '"_type": "pyglove.typing.Any", '
          '"default": "pwned", '
          f'"transform": {{"_type": "{kind}", "name": "{sentinel_name}"}}'
          '}]}, "__root__": {"__ref__": 0}}'
      )
      with self.subTest(kind=kind):
        with self.assertRaisesRegex(TypeError, 'trusted=False'):
          base.from_json_str(payload, trusted=False)
        self.assertEqual(_CONTEXT_BYPASS_SENTINEL_CALLED, [])


class _Point(Object):
  x: int
  y: int = 0


class _Point3D(_Point):
  z: int = 0


class _Label(Object):
  name: str


class _LoadOnDeserialize(utils.JSONConvertible):

  def __init__(self, path):
    self.path = path

  @classmethod
  def from_json(cls, json_value, **kwargs):
    del kwargs
    return base.load(json_value['path'])

  def to_json(self, **kwargs):
    return self.to_json_dict({'path': self.path}, **kwargs)


class _UntrustedScopeProbe(utils.JSONConvertible):

  @classmethod
  def from_json(cls, json_value, **kwargs):
    del json_value, kwargs
    return not utils.json_conversion.is_trusted_deserialization()

  def to_json(self, **kwargs):
    return self.to_json_dict({}, **kwargs)


class UntrustedFromJsonTest(unittest.TestCase):

  def test_untrusted_round_trips_object(self):
    value = Dict(p=_Point(1, 2), label=_Label('a'))
    self.assertEqual(
        base.from_json_str(base.to_json_str(value), trusted=False), value
    )

  def test_trusted_default_round_trips_object(self):
    value = Dict(p=_Point(1, 2), label=_Label('a'))
    self.assertEqual(base.from_json_str(base.to_json_str(value)), value)

  def test_untrusted_rejects_value_spec(self):
    with self.assertRaisesRegex(TypeError, 'disallowed under trusted=False'):
      base.from_json(base.to_json(pg_typing.Int(min_value=0)), trusted=False)

  def test_untrusted_rejects_field(self):
    field = pg_typing.Field('x', pg_typing.Int())
    with self.assertRaisesRegex(TypeError, 'disallowed under trusted=False'):
      base.from_json(base.to_json(field), trusted=False)

  def test_untrusted_rejects_function(self):
    with self.assertRaisesRegex(TypeError, 'trusted=False'):
      base.from_json_str(
          '{"f": {"_type": "function", "name": "os.system"}}', trusted=False
      )

  def test_allowed_types_accepts_subclass(self):
    value = _Point3D(1, 2, 3)
    self.assertEqual(
        base.from_json_str(base.to_json_str(value), allowed_types=(_Point,)),
        value,
    )

  def test_allowed_types_rejects_unrelated_object(self):
    with self.assertRaisesRegex(TypeError, 'not in allowed_types'):
      base.from_json_str(
          base.to_json_str(_Label('a')), allowed_types=(_Point,)
      )

  def test_empty_allowed_types_rejects_object(self):
    with self.assertRaisesRegex(TypeError, 'not in allowed_types'):
      base.from_json_str(
          base.to_json_str(_Point(1)), trusted=False, allowed_types=()
      )

  def test_empty_allowed_types_accepts_plain_json(self):
    self.assertEqual(
        base.from_json_str(
            '{"a": {"b": null, "c": 1.5}, "d": "e"}',
            trusted=False,
            allowed_types=(),
        ),
        {'a': {'b': None, 'c': 1.5}, 'd': 'e'},
    )

  def test_allowed_types_rejects_shared_references(self):
    json_str = (
        '{"__context__": {"shared_objects": [{"x": 1}, {"c": {"__ref__": 0},'
        ' "d": {"__ref__": 0}}]}, "__root__": {"a": {"__ref__": 1}, "b":'
        ' {"__ref__": 1}}}'
    )
    for allowed_types in [(_Point,), ()]:
      with self.subTest(allowed_types=allowed_types):
        with self.assertRaisesRegex(TypeError, '^Shared object references'):
          base.from_json_str(
              json_str, trusted=False, allowed_types=allowed_types
          )
    shared = {'c': {'x': 1}, 'd': {'x': 1}}
    expected = {'a': shared, 'b': shared}
    for trusted in [False, True]:
      with self.subTest(trusted=trusted):
        self.assertEqual(
            base.from_json_str(json_str, trusted=trusted), expected
        )

  def test_allowed_types_rejects_shared_object_reference(self):
    for json_str in ['{"__ref__": 0}', '{"a": {"__ref__": 0}}']:
      with self.subTest(json_str=json_str):
        with self.assertRaisesRegex(
            TypeError, r'^Shared object references \(__ref__\)'
        ):
          base.from_json_str(json_str, allowed_types=())

  def test_untrusted_rejects_exponential_shared_references(self):
    for name, ref in [('positive', lambda i: i), ('negative', lambda _: -1)]:
      shared_objects = [{'x': 1}] + [
          {'c': {'__ref__': ref(i)}, 'd': {'__ref__': ref(i)}}
          for i in range(24)
      ]
      json_value = {
          '__context__': {'shared_objects': shared_objects},
          '__root__': {'a': {'__ref__': ref(24)}},
      }
      with self.subTest(name):
        with self.assertRaisesRegex(
            TypeError, '^Shared object references expand to more than'
        ):
          base.from_json(json_value, trusted=False)

  def test_trusted_fast_path_stays_trusted(self):
    json_str = base.to_json_str(
        {'probe': _UntrustedScopeProbe(), 'p': _Point(1)}
    )
    self.assertEqual(
        base.from_json_str(json_str), {'probe': False, 'p': _Point(1)}
    )
    self.assertEqual(
        base.from_json_str(json_str, trusted=False),
        {'probe': True, 'p': _Point(1)},
    )
    self.assertTrue(utils.json_conversion.is_trusted_deserialization())

  def _load_payload(self):
    tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(tmp_dir.cleanup)
    path = os.path.join(tmp_dir.name, 'point.json')
    base.save(_Point(1, 2), path)
    return base.to_json_str(_LoadOnDeserialize(path))

  def test_untrusted_disables_load(self):
    with self.assertRaisesRegex(TypeError, 'pg.load is disabled'):
      base.from_json_str(self._load_payload(), trusted=False)

  def test_trusted_allows_load(self):
    self.assertEqual(base.from_json_str(self._load_payload()), _Point(1, 2))


class _StrictLabel(Object):
  name: pg_typing.Str['^foo$']


class StrRegexFromJsonStrTest(unittest.TestCase):
  """Tests ValueSpec/KeySpec regex skipping during from_json_str."""

  def test_str_backtracking_regex_default_completes_quickly(self):
    evil_default = 'a' * 30 + '!'
    payload = (
        '{"_type": "pyglove.typing.Str", "regex": "^(a+)+$", '
        f'"default": "{evil_default}"}}'
    )
    start = time.monotonic()
    spec = base.from_json_str(payload)
    self.assertLess(time.monotonic() - start, 0.5)
    self.assertIsInstance(spec, pg_typing.Str)
    self.assertEqual(spec.regex.pattern, '^(a+)+$')
    self.assertEqual(spec.default, evil_default)
    self.assertEqual(spec.apply('aaa'), 'aaa')
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      spec.apply('b')

  def test_untrusted_rejects_str_value_spec(self):
    payload = (
        '{"_type": "pyglove.typing.Str", "regex": "^(a+)+$", "default": "'
        + 'a' * 30
        + '!"}'
    )
    with self.assertRaisesRegex(TypeError, 'disallowed under trusted=False'):
      base.from_json_str(payload, trusted=False)

  def test_str_round_trip_and_object_regex_validation_intact(self):
    spec = pg_typing.Str(regex='^foo$', default='foo')
    restored = base.from_json_str(base.to_json_str(spec))
    self.assertEqual(restored, spec)
    self.assertEqual(restored.apply('foo'), 'foo')
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      restored.apply('bar')

    # Object deserialization still validates class-defined Str regex fields.
    label = _StrictLabel('foo')
    self.assertEqual(base.from_json_str(base.to_json_str(label)), label)
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      base.from_json_str(
          f'{{"_type": "{_StrictLabel.__type_name__}", "name": "bar"}}'
      )

    # Deserializing a JSON Str with the same regex pattern (sharing Python's
    # re pattern cache) does not weaken class-defined Object regex validation.
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      base.from_json_str(
          '{"spec": {"_type": "pyglove.typing.Str", "regex": "^foo$"},'
          f' "label": {{"_type": "{_StrictLabel.__type_name__}", "name":'
          ' "bar"}}'
      )

  def test_symbolic_dict_strkey_format_and_shared_ref_complete_quickly(self):
    evil_key = 'a' * 30 + '!'
    # pg.Dict formatted inside ValueSpec error message during load.
    list_payload = (
        '{"_type": "pyglove.typing.List", '
        '"element_value": {"_type": "pyglove.typing.Dict", '
        '"schema": {"_type": "pyglove.typing.Schema", '
        '"fields": [{"_type": "pyglove.typing.Field", '
        '"key_spec": {"_type": "pyglove.typing.StrKey", "regex": "^(a+)+$"}, '
        '"value_spec": {"_type": "pyglove.typing.Int"}}], '
        '"allow_nonconst_keys": true}}, '
        '"min_size": 2, '
        '"default": [{"_type": "pyglove.core.symbolic.dict.Dict", '
        f'"{evil_key}": 1}}}}'
    )
    start = time.monotonic()
    with self.assertRaises(ValueError):
      base.from_json_str(list_payload)
    self.assertLess(time.monotonic() - start, 0.5)
    self.assertIsNone(utils.json_conversion.active_deserialization_scope())

    # __context__ shared pg.Dict formatted in __root__ during load.
    shared_payload = (
        '{"__context__": {"shared_objects": ['
        '{"_type": "pyglove.core.symbolic.dict.Dict", '
        f'"{evil_key}": 1}}, '
        '{"_type": "pyglove.typing.Dict", '
        '"schema": {"_type": "pyglove.typing.Schema", '
        '"fields": [{"_type": "pyglove.typing.Field", '
        '"key_spec": {"_type": "pyglove.typing.StrKey", "regex": "^(a+)+$"}, '
        '"value_spec": {"_type": "pyglove.typing.Int"}}], '
        '"allow_nonconst_keys": true}, '
        '"default": {"__ref__": 0}}]}, '
        '"__root__": {"_type": "pyglove.typing.Enum", '
        '"default": 1, "values": [{"__ref__": 0}]}}'
    )
    start = time.monotonic()
    with self.assertRaises(ValueError):
      base.from_json_str(shared_payload)
    self.assertLess(time.monotonic() - start, 0.5)
    self.assertIsNone(utils.json_conversion.active_deserialization_scope())

  def test_copied_context_captured_in_on_bound_enforces_regex_after_load(self):
    captured = []

    class _ContextCapturer(Object):
      auto_register = False
      spec: Any

      def _on_bound(self):
        super()._on_bound()
        captured.append(contextvars.copy_context())

    with utils.JSONConvertible.load_types_for_deserialization(_ContextCapturer):
      obj = base.from_json_str(
          f'{{"_type": "{_ContextCapturer.__type_name__}", '
          '"spec": {"_type": "pyglove.typing.Str", '
          '"regex": "^[a-z]+$", "default": "ABC"}}'
      )
    self.assertEqual(len(captured), 1)
    with self.assertRaisesRegex(
        ValueError, 'does not match regular expression'
    ):
      captured[0].run(obj.spec.apply, 'ABC')

  def test_multi_strkey_symbolic_dict_default_fills_nested_defaults(self):
    nested_multi_spec = pg_typing.Dict([
        (pg_typing.StrKey('^a.*$'), pg_typing.Dict([('x', pg_typing.Int(5))])),
        (pg_typing.StrKey('^b.*$'), pg_typing.Str()),
    ])
    payload = base.to_json_str({
        '_type': 'pyglove.typing.Dict',
        'schema': nested_multi_spec.schema.to_json(),
        'default': {
            '_type': 'pyglove.core.symbolic.dict.Dict',
            'a1': {},
        },
    })
    restored = base.from_json_str(payload)
    self.assertEqual(restored.default, {'a1': {'x': 5}})


if __name__ == '__main__':
  unittest.main()
