# Copyright 2026 The PyGlove Authors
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
"""Tests for symbolic topology after Dict removal."""

import unittest

import pyglove as pg


class DictRemovalTest(unittest.TestCase):
  """Tests for removed children and the existing removal contracts."""

  def assert_detached(self, child):
    self.assertIsNone(child.sym_parent)
    self.assertEqual(child.sym_path, pg.KeyPath())
    self.assertIs(child.sym_root, child)

  def test_popitem_detaches_and_reuses_nested_children(self):
    for child, descendant, relative_path in [
        (pg.Dict(branch=pg.Dict(value=1)), 'branch', 'branch'),
        (pg.List([pg.Dict(value=1)]), 0, '[0]'),
    ]:
      with self.subTest(child_type=type(child).__name__):
        source = pg.Dict(keep=pg.Dict(value=2), last=child)
        root = pg.Dict(container=source)
        nested_child = child[descendant]

        key, removed = source.popitem()

        self.assertEqual(key, 'last')
        self.assertIs(removed, child)
        self.assertEqual(list(source.keys()), ['keep'])
        self.assertIs(source.keep.sym_parent, source)
        self.assertEqual(str(source.keep.sym_path), 'container.keep')
        self.assertIs(source.keep.sym_root, root)
        self.assert_detached(child)
        self.assertIs(nested_child.sym_parent, child)
        self.assertEqual(str(nested_child.sym_path), relative_path)
        self.assertIs(nested_child.sym_root, child)

        destination = pg.Dict(moved=child)
        self.assertIs(destination.moved, child)
        self.assertIs(child.sym_parent, destination)
        self.assertEqual(str(child.sym_path), 'moved')
        expected_path = (
            f'moved{relative_path}' if relative_path.startswith('[')
            else f'moved.{relative_path}')
        self.assertEqual(str(nested_child.sym_path), expected_path)
        self.assertIs(nested_child.sym_root, destination)

  def test_clear_detaches_and_reuses_all_children(self):
    source = pg.Dict(
        left=pg.Dict(branch=pg.Dict(value=1)),
        right=pg.List([pg.Dict(value=2)]))
    root = pg.Dict(container=source)
    children = [source.left, source.right]
    descendants = [source.left.branch, source.right[0]]

    self.assertIsNone(source.clear())

    self.assertEqual(source, {})
    self.assertIs(source.sym_parent, root)
    self.assertEqual(str(source.sym_path), 'container')
    for child, descendant, relative_path in zip(
        children, descendants, ['branch', '[0]']):
      with self.subTest(child_type=type(child).__name__):
        self.assert_detached(child)
        self.assertIs(descendant.sym_parent, child)
        self.assertEqual(str(descendant.sym_path), relative_path)
        self.assertIs(descendant.sym_root, child)
        destination = pg.Dict(moved=child)
        self.assertIs(destination.moved, child)
        self.assertIs(child.sym_parent, destination)
        self.assertIs(descendant.sym_root, destination)

  def test_clear_detaches_old_children_when_restoring_defaults(self):
    spec = pg.typing.Dict([
        ('child', pg.typing.Dict([('value', pg.typing.Int(default=1))])),
    ])
    source = pg.Dict(child=dict(value=9), value_spec=spec)
    old_child = source.child

    source.clear()

    self.assertIs(source.value_spec, spec)
    self.assertEqual(source, dict(child=dict(value=1)))
    self.assertIsNot(source.child, old_child)
    self.assertIs(source.child.sym_parent, source)
    self.assertEqual(str(source.child.sym_path), 'child')
    self.assert_detached(old_child)
    destination = pg.Dict(moved=old_child)
    self.assertIs(destination.moved, old_child)

  def test_clear_detaches_removed_children_on_required_field_error(self):
    spec = pg.typing.Dict([
        ('required', pg.typing.Int()),
        ('child', pg.typing.Dict([('value', pg.typing.Int())])),
    ])
    source = pg.Dict(required=1, child=dict(value=2), value_spec=spec)
    old_child = source.child

    with self.assertRaisesRegex(ValueError, 'Required value is not specified'):
      source.clear()

    self.assertNotIn('child', source)
    self.assert_detached(old_child)

  def test_popitem_returns_raw_values_in_lifo_order(self):
    raw_value = pg.symbolic.ValueFromParentChain()
    source = pg.Dict(value=raw_value)
    root = pg.Dict(value=7, container=source)
    self.assertEqual(source.value, 7)
    self.assertIs(source.sym_root, root)

    key, removed = source.popitem()

    self.assertEqual(key, 'value')
    self.assertIs(removed, raw_value)
    self.assert_detached(raw_value)

    first, last = object(), object()
    source = pg.Dict({'first': first, 2: last})
    self.assertEqual(source.popitem(), (2, last))
    self.assertEqual(source.popitem(), ('first', first))
    with self.assertRaisesRegex(KeyError, 'dictionary is empty'):
      source.popitem()

  def test_clear_detaches_raw_inferential_values(self):
    raw_value = pg.symbolic.ValueFromParentChain()
    source = pg.Dict(value=raw_value)
    root = pg.Dict(value=7, container=source)
    self.assertEqual(source.value, 7)

    source.clear()

    self.assertEqual(source, {})
    self.assertIs(source.sym_parent, root)
    self.assert_detached(raw_value)
    destination = pg.Dict(value=8, container=pg.Dict(value=raw_value))
    self.assertIs(destination.container.sym_getattr('value'), raw_value)
    self.assertEqual(destination.container.value, 8)

  def test_removal_detaches_refs_without_moving_referent(self):
    for method in ('popitem', 'clear'):
      with self.subTest(method=method):
        pointee = pg.Dict(value=1)
        reference = pg.Ref(pointee)
        source = pg.Dict(child=reference)
        self.assertIs(source.child, pointee)
        self.assertIs(source.sym_getattr('child'), reference)

        result = getattr(source, method)()

        if method == 'popitem':
          self.assertEqual(result[0], 'child')
          self.assertIs(result[1], reference)
        self.assert_detached(reference)
        self.assert_detached(pointee)
        destination = pg.Dict(moved=reference)
        self.assertIs(destination.sym_getattr('moved'), reference)
        self.assertIs(destination.moved, pointee)
        self.assertIs(reference.sym_parent, destination)
        self.assert_detached(pointee)

  def test_popitem_preserves_guard_order(self):
    with self.assertRaisesRegex(KeyError, 'dictionary is empty'):
      pg.Dict().popitem()
    with self.assertRaisesRegex(
        pg.WritePermissionError, 'Cannot pop item from a sealed Dict'):
      pg.Dict(sealed=True).popitem()
    with self.assertRaisesRegex(
        ValueError, 'cannot be performed on a Dict with value spec'):
      pg.Dict(value_spec=pg.typing.Dict([]), sealed=True).popitem()

    source = pg.Dict(child=pg.Dict(value=1))
    child = source.child
    with pg.as_sealed():
      with self.assertRaisesRegex(
          pg.WritePermissionError, 'Cannot pop item from a sealed Dict'):
        source.popitem()
    self.assertIs(source.child, child)
    self.assertIs(child.sym_parent, source)
    self.assertEqual(str(child.sym_path), 'child')

  def test_clear_rejects_sealed_dict_without_detaching(self):
    source = pg.Dict(child=pg.Dict(value=1), sealed=True)
    child = source.child
    with self.assertRaisesRegex(
        pg.WritePermissionError, 'Cannot clear a sealed Dict'):
      source.clear()
    self.assertIs(source.child, child)
    self.assertIs(child.sym_parent, source)
    self.assertEqual(str(child.sym_path), 'child')
    with self.assertRaisesRegex(
        pg.WritePermissionError, 'Cannot clear a sealed Dict'):
      pg.Dict(sealed=True).clear()

  def test_removal_honors_sealed_context_override(self):
    for method in ('popitem', 'clear'):
      with self.subTest(method=method):
        source = pg.Dict(child=pg.Dict(value=1), sealed=True)
        child = source.child

        with pg.as_sealed(False):
          getattr(source, method)()

        self.assertTrue(source.is_sealed)
        self.assertEqual(source, {})
        self.assert_detached(child)

  def test_removal_preserves_accessor_and_callback_behavior(self):
    for method in ('popitem', 'clear'):
      with self.subTest(method=method):
        updates = []
        source = pg.Dict(child=pg.Dict(value=1), accessor_writable=False,
                         onchange_callback=updates.append)
        child = source.child
        with pg.allow_writable_accessors(False):
          getattr(source, method)()
        self.assertEqual(updates, [])
        self.assert_detached(child)

  def test_removed_child_changes_do_not_notify_former_parent(self):
    for method in ('popitem', 'clear'):
      with self.subTest(method=method):
        updates = []
        source = pg.Dict(child=pg.Dict(value=1),
                         onchange_callback=updates.append)
        child = source.child
        getattr(source, method)()
        self.assertEqual(updates, [])

        child.value = 2

        self.assertEqual(child.value, 2)
        self.assertEqual(updates, [])


if __name__ == '__main__':
  unittest.main()
