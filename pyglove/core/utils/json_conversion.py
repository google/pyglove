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
"""Interface and functions for JSON conversion."""

import abc
import base64
import collections
import contextlib
import contextvars
import dataclasses
import importlib
import inspect
import marshal
import pickle
import types
import typing
from typing import Any, Callable, ContextManager, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Type, TypeVar, Union


# Nestable[T] is a (maybe) nested structure of T, which could be T, a Dict
# a List or a Tuple of Nestable[T]. We use a Union to fool PyType checker to
# make Nestable[T] a valid type annotation without type check.
T = TypeVar('T')
Nestable = Union[Any, T]

# pylint: disable=invalid-name
JSONPrimitiveType = Union[int, float, bool, str]

# pytype doesn't support recursion. Use Any instead of 'JSONValueType'
# in List and Dict.
JSONListType = List[Any]
JSONDictType = Dict[Union[str, int], Any]
JSONValueType = Union[JSONPrimitiveType, JSONListType, JSONDictType]

# pylint: enable=invalid-name


class _TypeRegistry:
  """A registry for mapping a string name to type definition.

  This class is used for looking up type definition by a string identifier for
  deserialization.
  """

  def __init__(self):
    """Constructor."""
    # NOTE(daiyip): the order of keys in the dict is preserved. As a result,
    # in `pg.wrapping.apply_wrappers`, the latest registered wrapper
    # class will always be picked up when there are multiple wrapper classes
    # registered for a user class.
    self._type_to_cls_map = dict()
    self._prefix_mapping = dict()
    self._ondemand_registry_stack = []

  def register(
      self, type_name: str, cls: Type[Any], override_existing: bool = False
      ) -> None:
    """Register a ``symbolic.Object`` class with a type name.

    Args:
      type_name: String identifier for the class, which will be used as the
        value of `_type` property when deciding which class to construct object
        when converting a JSON value to object.
      cls: Class to register.
      override_existing: Whether allow to override existing value if type name
        is already registered.

    Raises:
      KeyError: If type_name is already registered and override_existing is set
        to False.
    """
    if type_name in self._type_to_cls_map and not override_existing:
      raise KeyError(
          f'Type {type_name!r} has already been registered with class '
          f'{self._type_to_cls_map[type_name].__name__}.')
    self._type_to_cls_map[type_name] = cls

  def add_module_alias(
      self,
      module: str,
      alias: Union[str, Sequence[str]]
  ) -> None:
    """Maps a module name to another name. Usually due to rename."""
    if isinstance(alias, str):
      alias = [alias]
    for name in alias:
      self._prefix_mapping[name] = module

  def is_registered(self, type_name: str) -> bool:
    """Returns whether a type name is registered."""
    return type_name in self._type_to_cls_map

  @contextlib.contextmanager
  def load_types_for_deserialization(
      self,
      *types_to_deserialize: Type[Any],
  ) -> Iterator[Dict[str, Type[Any]]]:
    """Context manager for loading unregistered types for deserialization."""
    if self._ondemand_registry_stack:
      stack_top = dict(self._ondemand_registry_stack[-1])
    else:
      stack_top = {}
    stack_top.update({t.__name__: t for t in types_to_deserialize})
    try:
      self._ondemand_registry_stack.append(stack_top)
      yield stack_top
    finally:
      self._ondemand_registry_stack.pop()

  def class_from_typename(
      self, type_name: str) -> Optional[Type[Any]]:
    """Get class from type name."""
    if self._ondemand_registry_stack:
      top_registry = self._ondemand_registry_stack[-1]
      class_name = type_name.split('.')[-1]
      if class_name in top_registry:
        return top_registry[class_name]

    cls = self._type_to_cls_map.get(type_name, None)
    if cls is None:
      # Modules could be renamed, to load legacy serialized objects, we
      # use prefix mapping to get to their latest registry.
      for k, v in self._prefix_mapping.items():
        if type_name.startswith(f'{k}.'):
          remapped_type_name = type_name.replace(k, v)
          cls = self._type_to_cls_map.get(remapped_type_name, None)
          if cls is not None:
            break
    return cls

  def iteritems(self) -> Iterable[Tuple[str, Type[Any]]]:
    """Iterate type registry."""
    return self._type_to_cls_map.items()


class JSONConvertible(metaclass=abc.ABCMeta):
  """Interface for classes whose instances are convertible from/to JSON.

  A JSON convertible object is an object that can be converted into plain Python
  objects, hence can be serialized into or deserialized from JSON.

  Subclasses of ``JSONConvertible`` should implement:

    * ``to_json``: A method that returns a plain Python dict with a `_type`
      property whose value should identify the class.
    * ``from_json``: A class method that takes a plain Python dict and returns
      an instance of the class.

  Example::

    class MyObject(pg.JSONConvertible):

      def __init__(self, x: int):
        self.x = x

      def to_json(self, **kwargs):
        return {
          '_type': 'MyObject',
          'x': self.x
        }

      @classmethod
      def from_json(cls, json_value, **kwargs):
        return cls(json_value['x'])

  All symbolic types (see :class:`pyglove.Symbolic`) are JSON convertible.
  """

  # Registry for looking up the type definition for a string identifier during
  # deserialization. One key can be used for only one type, while the same type
  # can be registered with many different string identifiers, which can be
  # useful to allow backward compatibility of existing serialized strings.
  _TYPE_REGISTRY = _TypeRegistry()

  # Key in serialized dict that represents the class to restore.
  TYPE_NAME_KEY = '_type'

  # Marker (as the first element of a list) for serializing tuples.
  TUPLE_MARKER = '__tuple__'

  # Marker (as the first element of a list or key of a dict) for symbolic
  # lists and dicts.
  SYMBOLIC_MARKER = '__symbolic__'

  # Marker for references to shared objects.
  REF_KEY = '__ref__'

  # Marker for root value when JSONConversionContext is used.
  ROOT_VALUE_KEY = '__root__'

  # Marker for JSONConversionContext.
  CONTEXT_KEY = '__context__'

  # Type converter that converts a complex type to basic JSON value type.
  # When this field is set by users, the converter will be invoked when a
  # complex value cannot be serialized by existing methods.
  TYPE_CONVERTER: Optional[
      Callable[[Type[Any]], Callable[[Any], JSONValueType]]] = None

  # Class property that indicates whether to automatically register class
  # for deserialization. Subclass can override.
  auto_register = True

  # Class property that indicates whether the class may be deserialized under
  # `trusted=False`. Subclass can override.
  allow_untrusted = True

  @classmethod
  def from_json(cls, json_value: JSONValueType, **kwargs) -> 'JSONConvertible':
    """Creates an instance of this class from a plain Python value.

    NOTE(daiyip): ``pg.Symbolic`` overrides ``from_json`` class method.

    Args:
      json_value: JSON value type.
      **kwargs: Keyword arguments as flags to control object creation.

    Returns:
      An instance of cls.
    """
    assert isinstance(json_value, dict)
    with deserialization_scope():
      init_args: Dict[str, Any] = {}
      for k, v in json_value.items():
        if k == JSONConvertible.TYPE_NAME_KEY:
          continue
        if not isinstance(k, str):
          raise TypeError(f'keywords must be strings, got {k!r}.')
        init_args[k] = from_json(v, **kwargs)
      return cls(**init_args)

  @abc.abstractmethod
  def to_json(
      self,
      *,
      context: Optional['JSONConversionContext'] = None,
      **kwargs
  ) -> JSONValueType:
    """Returns a plain Python value as a representation for this object.

    A plain Python value are basic python types that can be serialized into
    JSON, e.g: ``bool``, ``int``, ``float``, ``str``, ``dict`` (with string
    keys), ``list``, ``tuple`` where the container types should have plain
    Python values as their values.

    Args:
      context: JSON conversion context.
      **kwargs: Keyword arguments as flags to control JSON conversion.

    Returns:
      A plain Python value.
    """

  @classmethod
  def register(
      cls,
      type_name: str,
      subclass: Type['JSONConvertible'],
      override_existing: bool = False
      ) -> None:
    """Registers a class with a type name.

    The type name will be used as the key for class lookup during
    deserialization. A class can be registered with multiple type names, but
    a type name should be uesd only for one class.

    Args:
      type_name: A global unique string identifier for subclass.
      subclass: A subclass of JSONConvertible.
      override_existing: If True, override the class if the type name is
        already present in the registry. Otherwise an error will be raised.
    """
    cls._TYPE_REGISTRY.register(type_name, subclass, override_existing)

  @classmethod
  def add_module_alias(
      cls,
      module: str,
      alias: Union[str, Sequence[str]]
  ) -> None:
    """Adds a module alias so previous serialized objects could be loaded."""
    cls._TYPE_REGISTRY.add_module_alias(module, alias)

  @classmethod
  def is_registered(cls, type_name: str) -> bool:
    """Returns True if a type name is registered. Otherwise False."""
    return cls._TYPE_REGISTRY.is_registered(type_name)

  @classmethod
  def class_from_typename(
      cls, type_name: str) -> Optional[Type['JSONConvertible']]:
    """Gets the class for a registered type name.

    Args:
      type_name: A string as the global unique type identifier for requested
        class.

    Returns:
      A type object if registered, otherwise None.
    """
    return cls._TYPE_REGISTRY.class_from_typename(type_name)

  @classmethod
  def registered_types(cls) -> Iterable[Tuple[str, Type['JSONConvertible']]]:
    """Returns an iterator of registered (serialization key, class) tuples."""
    return cls._TYPE_REGISTRY.iteritems()

  @classmethod
  def load_types_for_deserialization(
      cls,
      *types_to_deserialize: Type[Any]
      ) -> ContextManager[Dict[str, Type[Any]]]:
    """Context manager for loading unregistered types for deserialization.

    Example::

      class A(pg.Object):
        auto_register = False
        x: int

      class B(A):
        y: str
      with pg.JSONConvertile.load_types_for_deserialization(A, B):
          pg.from_json_str(A(1).to_json_str())
          pg.from_json_str(B(1, 'hi').to_json_str())

    Args:
      *types_to_deserialize: A list of types to be loaded for deserialization.

    Returns:
      A context manager within which the objects of the requested types
        could be deserialized.
    """
    return cls._TYPE_REGISTRY.load_types_for_deserialization(
        *types_to_deserialize
    )

  @classmethod
  def to_json_dict(
      cls,
      fields: Dict[str, Union[Tuple[Any, Any], Any]],
      *,
      exclude_default=False,
      exclude_keys: Optional[Set[str]] = None,
      **kwargs) -> Dict[str, JSONValueType]:
    """Helper method to create JSON dict from class and field."""
    json_dict = {JSONConvertible.TYPE_NAME_KEY: _serialization_key(cls)}
    exclude_keys = exclude_keys or set()
    if exclude_default:
      for k, (v, default) in fields.items():
        if k not in exclude_keys and v != default:
          json_dict[k] = to_json(v, **kwargs)
    else:
      json_dict.update(
          {k: to_json(v, **kwargs) for k, v in fields.items()
           if k not in exclude_keys})
    return json_dict  # pyrefly: ignore[bad-return]

  def __init_subclass__(cls):
    super().__init_subclass__()
    if not inspect.isabstract(cls) and cls.auto_register:
      type_name = _serialization_key(cls)
      JSONConvertible.register(type_name, cls, override_existing=True)


def _serialization_key(
    type_or_function: Union[Type[Any], types.FunctionType]) -> str:
  """Returns the ID for a type or function."""
  serializaton_key = getattr(type_or_function, '__serialization_key__', None)
  if serializaton_key is not None:
    return serializaton_key
  return _type_name(type_or_function)


def _type_name(
    type_or_function: Union[Type[Any], types.FunctionType]) -> str:
  return f'{type_or_function.__module__}.{type_or_function.__qualname__}'


# Flag gating opaque-object pickle deserialization.
#
# Backed by a `contextvars.ContextVar` (NOT a plain module global) so the state
# is isolated per-thread and per-async-context. This is security-critical:
# `enable_opaque_pickle(False)` is used as a hardening guard by multi-threaded
# untrusted callers (e.g. the Vertex JMS server) and by the `trusted=False`
# `deserialization_guard` below. A plain module global would let a concurrent
# `enable_opaque_pickle(True)` / trusted=True deserialization on another thread
# re-enable opaque pickle mid-flight and defeat the guard (b/522141119). A
# ContextVar gives each thread/context its own value (default True for backward
# compatibility), so scopes on different threads cannot clobber each other.
_opaque_pickle_enabled: 'contextvars.ContextVar[bool]' = contextvars.ContextVar(
    '_opaque_pickle_enabled', default=True
)


def enable_opaque_pickle(enable: bool = True) -> ContextManager[None]:
  """Returns a context manager to enable or disable opaque-object pickle.

  Deserializing ``_OpaqueObject`` uses ``pickle.loads`` and deserializing a
  function from inline ``code`` uses ``marshal.loads``; both can execute
  arbitrary code.  They are enabled by default for backward compatibility.
  Security-sensitive contexts (e.g. cloud services that process untrusted
  JSON) should disable them::

    with json_conversion.enable_opaque_pickle(False):
      obj = json_conversion.from_json(untrusted_json)

  `enable_opaque_pickle` can be nested, e.g. to re-enable pickle for a trusted
  source inside a disabled scope::

    with json_conversion.enable_opaque_pickle(False):
      ...
      with json_conversion.enable_opaque_pickle(True):
        obj = json_conversion.from_json(trusted_json)

  Args:
    enable: If True, enable opaque-object pickle deserialization in the current
      scope. Otherwise, disable it.

  Returns:
    A context manager for enabling/disabling opaque-object pickle in scope.
  """
  return _opaque_pickle_scope(enable)


@contextlib.contextmanager
def _opaque_pickle_scope(enable: bool) -> Iterator[None]:
  """Context manager that sets the opaque-pickle flag within a scope.

  The flag is stored in a `contextvars.ContextVar`, so `.set()` returns a token
  that `.reset()` uses to restore the previous value. Unlike a mutable module
  global, this is thread- and coroutine-safe: concurrent scopes on different
  threads/contexts each see only their own value and cannot clobber one
  another's save/restore (b/522141119).

  Args:
    enable: If True, enable opaque-object pickle deserialization in the current
      scope. Otherwise, disable it.
  """
  token = _opaque_pickle_enabled.set(enable)
  try:
    yield
  finally:
    _opaque_pickle_enabled.reset(token)


# Flag gating trusted symbol resolution (function/method/type resolvers and
# auto_import) during JSON deserialization. Backed by a ContextVar for the same
# per-thread/per-task isolation reasons as `_opaque_pickle_enabled` above, and
# so an untrusted (`trusted=False`) scope cannot be escaped via `__context__`
# `shared_objects` or recursive `from_json` calls that omit `trusted`.
_trusted_deserialization: 'contextvars.ContextVar[bool]' = (
    contextvars.ContextVar('_trusted_deserialization', default=True)
)


def is_trusted_deserialization() -> bool:
  """Returns whether the current deserialization scope allows trusted symbols."""
  return _trusted_deserialization.get()


def is_opaque_pickle_enabled() -> bool:
  """Returns whether opaque-object pickle deserialization is enabled in scope."""
  return _opaque_pickle_enabled.get()


@contextlib.contextmanager
def untrusted_deserialization_scope() -> Iterator[None]:
  """Disables symbol resolution, auto_import, and opaque pickle in scope."""
  pickle_token = _opaque_pickle_enabled.set(False)
  trusted_token = _trusted_deserialization.set(False)
  try:
    yield
  finally:
    _trusted_deserialization.reset(trusted_token)
    _opaque_pickle_enabled.reset(pickle_token)


_allowed_deserialization_types: (
    'contextvars.ContextVar[Tuple[Tuple[Type[Any], ...], ...]]'
) = contextvars.ContextVar('_allowed_deserialization_types', default=())


class _DeserializationScope:
  """Opaque identity token representing one top-level from_json() call."""

  def __init__(self) -> None:
    self.closed = False

  def __copy__(self) -> '_DeserializationScope':
    return self

  def __deepcopy__(self, memo: Any) -> '_DeserializationScope':
    del memo
    return self


# Tracks the outermost `from_json()` call so regex specs constructed from JSON
# can skip matching against deserialized values during that same load without
# affecting class-defined regex specs or post-load `.apply()` / `.match()`.
_active_deserialization_scope: (
    'contextvars.ContextVar[Optional[_DeserializationScope]]'
) = contextvars.ContextVar('_active_deserialization_scope', default=None)


def active_deserialization_scope() -> Optional[_DeserializationScope]:
  """Returns the active top-level from_json() scope token, or None."""
  scope = _active_deserialization_scope.get()
  if scope is None or scope.closed:
    return None
  return scope


@contextlib.contextmanager
def deserialization_scope() -> Iterator[_DeserializationScope]:
  """Re-entrant context manager for a top-level from_json() call."""
  scope = _active_deserialization_scope.get()
  if scope is not None and not scope.closed:
    yield scope
    return
  scope = _DeserializationScope()
  token = _active_deserialization_scope.set(scope)
  try:
    yield scope
  finally:
    scope.closed = True
    _active_deserialization_scope.reset(token)


_binding_type_args_from_json: 'contextvars.ContextVar[bool]' = (
    contextvars.ContextVar('_binding_type_args_from_json', default=False)
)


def is_binding_type_args_from_json() -> bool:
  """Returns True while _type_from_json is binding generic type arguments."""
  return _binding_type_args_from_json.get()


@contextlib.contextmanager
def deserialization_guard(
    trusted: bool,
    allowed_types: Optional[Tuple[Type[Any], ...]],
) -> Iterator[Tuple[bool, Optional[Tuple[Type[Any], ...]]]]:
  """Context manager that enters the (un)trusted deserialization scope.

  An untrusted scope is sticky: once entered (via `trusted=False` or a non-None
  `allowed_types`), nested scopes stay untrusted, keep opaque-object pickle
  disabled and keep enforcing every active `allowed_types` group.

  Args:
    trusted: Whether the caller treats the input as trusted.
    allowed_types: An optional tuple of types that deserialized
      `pg.JSONConvertible` classes must subclass. If not None, the input is
      treated as untrusted.

  Returns:
    A context manager that yields a tuple of (effective `trusted`, effective
    `allowed_types`) for the current scope.
  """
  active_groups = _allowed_deserialization_types.get()
  if allowed_types is not None:
    group = tuple(allowed_types)
    if not active_groups or active_groups[-1] != group:
      active_groups = active_groups + (group,)
  effective_trusted = (
      trusted
      and allowed_types is None
      and _trusted_deserialization.get()
      and not active_groups
  )
  effective_allowed = active_groups[-1] if active_groups else None
  trusted_token = _trusted_deserialization.set(effective_trusted)
  allowed_token = _allowed_deserialization_types.set(active_groups)
  pickle_token = (
      _opaque_pickle_enabled.set(False) if not effective_trusted else None
  )
  try:
    yield effective_trusted, effective_allowed
  finally:
    if pickle_token is not None:
      _opaque_pickle_enabled.reset(pickle_token)
    _allowed_deserialization_types.reset(allowed_token)
    _trusted_deserialization.reset(trusted_token)


def _validate_resolved_class(
    cls: Type[Any],
    type_name: str,
    trusted: bool,
) -> None:
  """Checks that a resolved class may be deserialized in the current scope.

  Args:
    cls: The class resolved from `type_name`.
    type_name: The `_type` value that `cls` is resolved from.
    trusted: Whether the input is trusted.

  Raises:
    TypeError: If `cls` is disallowed under `trusted=False` or is not a
      subclass of every active `allowed_types` group.
  """
  if not trusted:
    if not issubclass(cls, JSONConvertible) or not cls.allow_untrusted:
      raise TypeError(
          f'Type {type_name!r} ({cls}) is disallowed under trusted=False.'
      )
  for group in _allowed_deserialization_types.get():
    if not issubclass(cls, group):
      raise TypeError(
          f'Type {type_name!r} ({cls}) is not in allowed_types under '
          'trusted=False.'
      )


def _deserialization_scope() -> Tuple[bool, Tuple[Tuple[Type[Any], ...], ...]]:
  """Returns the current (trusted, active `allowed_types` groups) scope."""
  return _trusted_deserialization.get(), _allowed_deserialization_types.get()


class _ResolvedFactory:
  """A `_type` factory resolved by `resolve_typenames`.

  It records the resolved class (if any) so the factory can be re-validated
  against the deserialization scope in which it is invoked, and the scope in
  which its whole subtree was last validated so that subtree is not re-walked.
  """

  def __init__(
      self,
      fn: Callable[..., Any],
      cls: Optional[Type[Any]],
      type_name: str,
  ) -> None:
    """Initializes the instance.

    Args:
      fn: The factory function that creates the value from a JSON dict.
      cls: The resolved class, or None for symbol (`type`, `function`,
        `method`) or unknown-object factories.
      type_name: The `_type` value that the factory is resolved from.
    """
    self.fn = fn
    self.cls = cls
    self.type_name = type_name
    self.validated_scope: Optional[
        Tuple[bool, Tuple[Tuple[Type[Any], ...], ...]]
    ] = None

  def validate(self, trusted: bool) -> None:
    """Checks that the factory may be invoked under `trusted`.

    Args:
      trusted: Whether the input is trusted.

    Raises:
      TypeError: If the factory is disallowed under `trusted`.
    """
    if self.cls is not None:
      _validate_resolved_class(self.cls, self.type_name, trusted)
    elif not trusted:
      raise TypeError(
          f'Symbol resolution of _type={self.type_name!r} is disabled under '
          'trusted=False.'
      )

  def revalidate(self) -> bool:
    """Validates the factory against the current scope unless already done.

    Returns:
      True if the factory's subtree is not yet validated for the current scope,
      in which case it needs to be re-validated as well.

    Raises:
      TypeError: If the factory is disallowed in the current scope.
    """
    scope = _deserialization_scope()
    if scope == self.validated_scope:
      return False
    self.validate(scope[0])
    return True

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    """Validates against the current scope and invokes the factory."""
    self.validate(is_trusted_deserialization())
    return self.fn(*args, **kwargs)


class _OpaqueObject(JSONConvertible):
  """An JSON converter for opaque Python objects."""

  # Do NOT auto-register: _OpaqueObject uses pickle.loads internally, which
  # enables arbitrary code execution. Keeping it out of the type registry
  # prevents attackers from crafting malicious JSON that triggers pickle
  # deserialization via pg.from_json / pg.load.
  auto_register = False
  allow_untrusted = False

  def __init__(self, value: Any, encoded: bool = False):
    if encoded:
      value = self.decode(value)
    self._value = value

  @property
  def value(self) -> Any:
    """Returns the decoded value."""
    return self._value

  def encode(self, value: Any) -> JSONValueType:
    try:
      return base64.encodebytes(pickle.dumps(value)).decode('utf-8')
    except Exception as e:
      raise ValueError(
          f'Cannot encode opaque object {value!r} with pickle.') from e

  def decode(self, json_value: JSONValueType) -> Any:
    assert isinstance(json_value, str), json_value
    try:
      return pickle.loads(base64.decodebytes(json_value.encode('utf-8')))
    except Exception as e:
      raise ValueError('Cannot decode opaque object with pickle.') from e

  def to_json(self, **kwargs) -> JSONValueType:
    return self.to_json_dict({  # pyrefly: ignore[bad-return]
        'value': self.encode(self._value)
    }, **kwargs)

  @classmethod
  def from_json(
      cls,
      json_value: JSONValueType,
      *args,
      context: Optional['JSONConversionContext'] = None,
      **kwargs
  ) -> Any:
    if not _opaque_pickle_enabled.get() or not _trusted_deserialization.get():
      raise TypeError(
          'Deserializing _OpaqueObject is disabled because it '
          'uses pickle.loads, which can execute arbitrary code. '
          'Use json_conversion.enable_opaque_pickle() to opt in.'
      )
    del args, context, kwargs
    assert isinstance(json_value, dict) and 'value' in json_value, json_value
    encoder = cls(json_value['value'], encoded=True)
    return encoder.value


def registered_types() -> Iterable[Tuple[str, Type[JSONConvertible]]]:
  """Returns an iterator of registered (serialization key, class) tuples."""
  return JSONConvertible.registered_types()


# Maximum number of JSON nodes that shared object references in an untrusted
# (`trusted=False`) input may expand to, so a small input cannot reference
# shared objects into an exponentially large value.
_MAX_UNTRUSTED_SHARED_EXPANSION = 100_000


class JSONConversionContext(JSONConvertible):
  """JSON conversion context.

  JSONConversionContext is introduced to handle serialization scenarios where
  operations cannot be performed in a single pass. For example: Serialization
  and deserialization of shared objects across different locations.

  # Shared object serialization/deserialization.

  In PyGlove, only values referenced by `pg.Ref` and non-PyGlove managed objects
  are sharable. This ensures that multiple references to the same object are
  serialized only once. During deserialization, the object is created just once
  and shared among all references.
  """

  allow_untrusted = False

  @dataclasses.dataclass
  class ObjectEntry:
    value: Any
    serialized: Optional[JSONValueType]
    ref_index: int
    ref_count: int

  def __init__(self,) -> None:
    self._shared_objects: list[JSONConversionContext.ObjectEntry] = []
    self._id_to_shared_object = {}
    self._expansion_budget: Optional[int] = None
    self._shared_sizes: list[int] = []

  def get_shared(self, ref_index: int) -> ObjectEntry:
    """Gets the shared object of a ref index."""
    shared = self._shared_objects[ref_index]
    if self._expansion_budget is not None:
      self._consume_expansion(self._shared_sizes[ref_index])
    return shared

  def _consume_expansion(self, size: int) -> None:
    """Charges `size` expanded JSON nodes against the untrusted budget."""
    assert self._expansion_budget is not None
    self._expansion_budget -= size
    if self._expansion_budget < 0:
      raise TypeError(
          'Shared object references expand to more than '
          f'{_MAX_UNTRUSTED_SHARED_EXPANSION} JSON nodes under trusted=False.'
      )

  def _expanded_size(self, json_value: JSONValueType) -> int:
    """Returns the JSON node count of `json_value` with references expanded."""
    if isinstance(json_value, dict):
      if JSONConvertible.REF_KEY in json_value:
        try:
          return self._shared_sizes[json_value[JSONConvertible.REF_KEY]]
        except (IndexError, TypeError):
          pass
      children = json_value.values()
    elif isinstance(json_value, list):
      children = json_value
    else:
      return 1
    return min(
        1 + sum(self._expanded_size(x) for x in children),
        _MAX_UNTRUSTED_SHARED_EXPANSION + 1,
    )

  def add_shared(self, shared: ObjectEntry) -> None:
    self._shared_objects.append(shared)
    self._id_to_shared_object[id(shared.value)] = shared

  def next_shared_index(self) -> int:
    """Returns the next shared index."""
    return len(self._shared_objects)

  def serialize_maybe_shared(
      self,
      value: Any,
      json_fn: Optional[Callable[..., JSONValueType]] = None,
      **kwargs
  ) -> JSONValueType:
    """Track maybe shared objects and returns their JSON representation."""
    if json_fn is None:
      json_fn = lambda **kwargs: to_json(value, **kwargs)
    kwargs.pop('context', None)
    value_id = id(value)
    shared_object = self._id_to_shared_object.get(value_id)
    if shared_object is None:
      serialized = json_fn(context=self, **kwargs)

      # It's possible that maybe_shared_json is called recursively on the same
      # object, thus we need to check for self-references explicitly.
      if (isinstance(serialized, dict)
          and JSONConvertible.REF_KEY in serialized
          and len(serialized) == 1):
        return serialized

      shared_object = self.ObjectEntry(
          value=value,
          serialized=serialized,
          ref_index=self.next_shared_index(),
          ref_count=0,
      )
      self._shared_objects.append(shared_object)
      self._id_to_shared_object[value_id] = shared_object
    shared_object.ref_count += 1
    return {
        JSONConvertible.REF_KEY: shared_object.ref_index
    }

  def _maybe_deref(self, serialized: Any, ref_index_map: dict[int, int]) -> Any:
    """In-place dereference ref-1 shared objects in an object tree.

    Args:
      serialized: The object tree to dereference.
      ref_index_map: A map from the original index of shared objects to their
        indices after the ref-1 shared objects are trimmed.

    Returns:
      The (maybe) dereferenced object tree.
    """
    if isinstance(serialized, dict):
      ref_index = serialized.get(JSONConvertible.REF_KEY)
      if ref_index is None:
        for k, x in serialized.items():
          serialized[k] = self._maybe_deref(x, ref_index_map)
      else:
        shared = self.get_shared(ref_index)
        if shared.ref_count == 1:
          ref_serialized = self._maybe_deref(shared.serialized, ref_index_map)
          if isinstance(ref_serialized, dict):
            serialized.pop(JSONConvertible.REF_KEY)
            serialized.update(ref_serialized)
            return serialized
          return ref_serialized
        else:
          serialized[JSONConvertible.REF_KEY] = ref_index_map[shared.ref_index]
    elif isinstance(serialized, list):
      for i, x in enumerate(serialized):
        serialized[i] = self._maybe_deref(x, ref_index_map)
    return serialized

  def to_json(self, *, root: Any, **kwargs) -> JSONValueType:  # pyrefly: ignore[bad-override]
    """Serializes a root node with the context to JSON value."""
    # `ref_index_map` stores the original index of shared objects to their
    # indices after the ref-1 shared objects are trimmed.
    ref_index_map = {}

    shared_objects = []
    for i, v in enumerate(self._shared_objects):
      ref_index_map[i] = len(shared_objects)
      if v.ref_count != 1:
        shared_objects.append(v.value)

    root = self._maybe_deref(root, ref_index_map)

    serialized_shared_objects = [
        v.serialized for v in self._shared_objects if v.ref_count != 1
    ]
    if not shared_objects:
      return root
    serialized = {}
    if shared_objects:
      serialized[JSONConvertible.CONTEXT_KEY] = {
          'shared_objects': [
              self._maybe_deref(x, ref_index_map)
              for x in serialized_shared_objects
          ],
      }
    serialized[JSONConvertible.ROOT_VALUE_KEY] = root
    return serialized

  @classmethod
  def from_json(
      cls, json_value: JSONValueType, **kwargs
  ) -> 'JSONConversionContext':
    """Deserializes a JSONConvertible value from JSON value."""
    with deserialization_scope():
      context = cls()
      if not (
          kwargs.get('trusted', True)
          and kwargs.get('allowed_types') is None
          and is_trusted_deserialization()
      ):
        context._expansion_budget = _MAX_UNTRUSTED_SHARED_EXPANSION
      if isinstance(json_value, dict):
        # Shared objects are serialized in a bottom-up order, thus dependent
        # shared objects must be deserialized first.
        if shared_objects_json := json_value.get('shared_objects'):
          for v in shared_objects_json:
            size = (
                context._expanded_size(v)
                if context._expansion_budget is not None
                else 0
            )
            context.add_shared(
                cls.ObjectEntry(
                    value=from_json(v, context=context, **kwargs),
                    serialized=v,
                    ref_index=context.next_shared_index(),
                    ref_count=0,
                )
            )
            context._shared_sizes.append(size)
      return context


def to_json(
    value: Any,
    *,
    context: Optional[JSONConversionContext] = None,
    **kwargs
) -> Any:
  """Serializes a (maybe) JSONConvertible value into a plain Python object.

  Args:
    value: value to serialize. Applicable value types are:

      * Builtin python types: None, bool, int, float, string;
      * JSONConvertible types;
      * List types;
      * Tuple types;
      * Dict types.

    context: JSON conversion context.
    **kwargs: Keyword arguments to pass to value.to_json if value is
      JSONConvertible.

  Returns:
    JSON value.
  """
  if context is None:
    is_root = True
    context = JSONConversionContext()
  else:
    is_root = False

  if isinstance(value, (type(None), bool, int, float, str)):
    # Primitive types serialize by values.
    v = value
  elif isinstance(value, JSONConvertible):
    # Non-symbolic objects serialize by references.
    v = context.serialize_maybe_shared(
        value,
        json_fn=getattr(value, 'sym_jsonify', value.to_json),
        **kwargs
    )
  elif isinstance(value, list):
    # Standard lists serialize by references.
    v = context.serialize_maybe_shared(
        value,
        json_fn=lambda **kwargs: [to_json(x, **kwargs) for x in value],
        **kwargs
    )
  elif isinstance(value, dict):
    # Standard dicts serialize by references.
    v = context.serialize_maybe_shared(
        value,
        json_fn=lambda **kwargs: {
            k: to_json(v, **kwargs) for k, v in value.items()
        },
        **kwargs
    )
  elif isinstance(value, tuple):
    # Tuples serialize by values.
    v = [JSONConvertible.TUPLE_MARKER] + [
        to_json(item, context=context, **kwargs) for item in value
    ]
  elif isinstance(value, (type, typing.GenericAlias)):
    v = _type_to_json(value)  # pyrefly: ignore[bad-argument-type]
  elif inspect.isbuiltin(value):
    v = _builtin_function_to_json(value)
  elif inspect.isfunction(value):
    v = _function_to_json(value)
  elif inspect.ismethod(value):
    v = _method_to_json(value)
  elif isinstance(value, typing._Final) or (  # pylint: disable=protected-access
      hasattr(types, 'UnionType') and isinstance(value, types.UnionType)
  ):
    v = _annotation_to_json(value)
  elif value is ...:
    v = {JSONConvertible.TYPE_NAME_KEY: 'type', 'name': 'builtins.Ellipsis'}
  else:
    v, converted = None, False
    if JSONConvertible.TYPE_CONVERTER is not None:
      converter = JSONConvertible.TYPE_CONVERTER(type(value))   # pylint: disable=not-callable
      if converter:
        v = to_json(converter(value), context=context, **kwargs)
        converted = True
    if not converted:
      # Opaque objects serialize by references.
      v = context.serialize_maybe_shared(
          value,
          json_fn=lambda **kwargs: _OpaqueObject(value).to_json(**kwargs),
          **kwargs
      )

  if is_root:
    return context.to_json(root=v, **kwargs)
  return v


def from_json(
    json_value: JSONValueType,
    *,
    context: Optional[JSONConversionContext] = None,
    auto_import: bool = True,
    convert_unknown: bool = False,
    trusted: bool = True,
    allowed_types: Optional[Tuple[Type[Any], ...]] = None,
    **kwargs,
) -> Any:
  """Deserializes a (maybe) JSONConvertible value from JSON value.

  Args:
    json_value: Input JSON value.
    context: Serialization context.
    auto_import: If True, when a '_type' is not registered, PyGlove will
      identify its parent module and automatically import it. For example, if
      the type is 'foo.bar.A', PyGlove will try to import 'foo.bar' and find the
      class 'A' within the imported module.
    convert_unknown: If True, when a '_type' is not registered and cannot be
      imported, PyGlove will create objects of: - `pg.symbolic.UnknownType` for
      unknown types; - `pg.symbolic.UnknownTypedObject` for objects of unknown
      types; - `pg.symbolic.UnknownFunction` for unknown functions; -
      `pg.symbolic.UnknownMethod` for unknown methods. If False, TypeError will
      be raised.
    trusted: If True (default, backward-compatible), the input JSON is treated
      as coming from a trusted source and arbitrary symbol resolution
      (`function`/`method`/`type` gadgets, `auto_import` via `_load_symbol`, and
      opaque-object pickle) is allowed. As defense-in-depth, regex matching on
      JSON-deserialized `Str` and `StrKey` specs is skipped during the load call
      itself, but subsequent operations on loaded objects (such as `clone()`,
      `copy.deepcopy()`, `rebind()`, `apply()`, `freeze()`, or passing a
      previously loaded schema as `value_spec`) still evaluate regexes, and
      marshalled functions/callables can still execute during load. If False,
      the input is treated as untrusted so symbol resolution is restricted to
      the registry allowlist only (blocking `ValueSpec`, `KeySpec`, `Field`, and
      `Schema`) and opaque-object pickle is disabled; `trusted=False` remains
      the security boundary for untrusted JSON. See b/522141119.
    allowed_types: An optional tuple of types. If not None, the input is treated
      as untrusted (as with `trusted=False`) and every deserialized
      `pg.JSONConvertible` class must be a subclass of one of these types.
      Shared object references (`__context__` and `__ref__`) are rejected with
      TypeError.
    **kwargs: Keyword arguments that will be passed to JSONConvertible.__init__.

  Returns:
    Deserialized value.
  """
  scope = None
  scope_token = None
  current_scope = _active_deserialization_scope.get()
  if current_scope is None or current_scope.closed:
    scope = _DeserializationScope()
    scope_token = _active_deserialization_scope.set(scope)
  try:
    if trusted and allowed_types is None and _trusted_deserialization.get():
      return _from_json(
          json_value,
          context=context,
          auto_import=auto_import,
          convert_unknown=convert_unknown,
          trusted=True,
          allowed_types=None,
          **kwargs,
      )
    # Security umbrella (b/522141119): under `trusted=False`, restrict symbol
    # resolution to the registry allowlist only (force `auto_import=False`,
    # which blocks the `_load_symbol` fallback) and disable opaque-object
    # pickle. The `deserialization_guard` scope is inherited by nested calls
    # (together with any `allowed_types`), so it spans the whole recursive
    # deserialization.
    with deserialization_guard(trusted, allowed_types) as (
        trusted,
        allowed_types,
    ):
      return _from_json(
          json_value,
          context=context,
          auto_import=auto_import,
          convert_unknown=convert_unknown,
          trusted=trusted,
          allowed_types=allowed_types,
          **kwargs,
      )
  finally:
    if scope is not None and scope_token is not None:
      scope.closed = True
      _active_deserialization_scope.reset(scope_token)


def _from_json(
    json_value: JSONValueType,
    *,
    context: Optional[JSONConversionContext],
    auto_import: bool,
    convert_unknown: bool,
    trusted: bool,
    allowed_types: Optional[Tuple[Type[Any], ...]],
    **kwargs,
) -> Any:
  """Implements `from_json` within an entered `deserialization_guard` scope."""
  if not trusted:
    auto_import = False
  if allowed_types is not None and isinstance(json_value, dict):
    for key in (JSONConvertible.CONTEXT_KEY, JSONConvertible.REF_KEY):
      if key in json_value:
        raise TypeError(
            f'Shared object references ({key}) are disallowed when '
            'allowed_types is set.'
        )
  if context is None:
    if (isinstance(json_value, dict)
        and (context_node := json_value.get(JSONConvertible.CONTEXT_KEY))):
      context = JSONConversionContext.from_json(
          context_node,
          auto_import=auto_import,
          convert_unknown=convert_unknown,
          trusted=trusted,
          allowed_types=allowed_types,
          **kwargs
      )
      json_value = json_value[JSONConvertible.ROOT_VALUE_KEY]
    else:
      context = JSONConversionContext()

  typename_resolved = kwargs.pop('_typename_resolved', False)
  if not typename_resolved:
    json_value = resolve_typenames(
        json_value,
        auto_import=auto_import,
        convert_unknown=convert_unknown,
        trusted=trusted,
        allowed_types=allowed_types,
    )

  def child_from(v):
    return from_json(
        v,
        context=context,
        trusted=trusted,
        allowed_types=allowed_types,
        _typename_resolved=True,
        **kwargs,
    )

  if isinstance(json_value, list):
    if json_value and json_value[0] == JSONConvertible.TUPLE_MARKER:
      if len(json_value) < 2:
        raise ValueError(
            f'Tuple should have at least one element '
            f'besides \'{JSONConvertible.TUPLE_MARKER}\'. '
            f'Encountered: {json_value}.')
      return tuple([child_from(v) for v in json_value[1:]])
    return [child_from(v) for v in json_value]
  elif isinstance(json_value, dict):
    if JSONConvertible.REF_KEY in json_value:
      v = context.get_shared(json_value[JSONConvertible.REF_KEY]).value
      return v
    if JSONConvertible.TYPE_NAME_KEY not in json_value:
      return {k: child_from(v) for k, v in json_value.items()}
    factory_fn = json_value.pop(JSONConvertible.TYPE_NAME_KEY)
    if not trusted and not isinstance(factory_fn, _ResolvedFactory):
      raise TypeError(
          'Unresolved _type factory is disallowed under trusted=False.'
      )
    assert factory_fn is not None
    return factory_fn(json_value, context=context, **kwargs)
  return json_value


def _resolve_shared_refs(
    json_value: Any, context: Optional[JSONConversionContext]
) -> Any:
  """Returns `json_value` with its shared references replaced by their values.

  Left as is, for the caller to handle as before: values that are already
  deserialized (e.g. symbolic ones), nested documents with their own
  `__context__`, and references that `context` cannot resolve.

  Args:
    json_value: A JSON tree whose `_type` keys may already be resolved.
    context: The context that the references index into. If it is None or holds
      no shared object, `json_value` is returned as is.

  Returns:
    `json_value` itself if no reference is replaced, otherwise a copy in which
    only the lists and dicts on the way to a replaced reference are new.
  """
  if context is None or not context.next_shared_index():
    return json_value
  if isinstance(json_value, JSONConvertible):
    return json_value
  if isinstance(json_value, dict):
    if json_value.get(JSONConvertible.CONTEXT_KEY):
      return json_value
    if JSONConvertible.REF_KEY in json_value:
      try:
        return context.get_shared(json_value[JSONConvertible.REF_KEY]).value
      except (IndexError, TypeError):
        return json_value
    resolved = {
        k: _resolve_shared_refs(v, context) for k, v in json_value.items()
    }
    if all(resolved[k] is v for k, v in json_value.items()):
      return json_value
    return resolved
  if isinstance(json_value, list):
    resolved = [_resolve_shared_refs(v, context) for v in json_value]
    if all(r is v for r, v in zip(resolved, json_value)):
      return json_value
    return resolved
  return json_value


def resolve_typenames(
    json_value: JSONValueType,
    auto_import: bool = True,
    convert_unknown: bool = False,
    trusted: bool = True,
    allowed_types: Optional[Tuple[Type[Any], ...]] = None,
) -> JSONValueType:
  """Inplace resolves the "_type" keys with their factories in a JSON tree.

  Args:
    json_value: The JSON tree to resolve in place.
    auto_import: If True, unregistered `_type` names are resolved by importing
      their module (`_load_symbol`). Forced to False when `trusted` is False.
    convert_unknown: If True, unresolvable types are converted to `Unknown*`
      placeholders instead of raising.
    trusted: If False (untrusted input), the `function`/`method`/`type` symbol
      resolvers are rejected and `auto_import` is forced off so only the
      registry allowlist is used. See b/522141119.
    allowed_types: An optional tuple of types. If not None, the input is treated
      as untrusted (as with `trusted=False`) and every resolved
      `pg.JSONConvertible` class must be a subclass of one of these types.

  Returns:
    The resolved JSON tree.
  """
  with deserialization_guard(trusted, allowed_types) as (trusted, _):
    return _resolve_typenames(
        json_value,
        auto_import=auto_import,
        convert_unknown=convert_unknown,
        trusted=trusted,
    )


def _resolve_typenames(
    json_value: JSONValueType,
    *,
    auto_import: bool,
    convert_unknown: bool,
    trusted: bool,
) -> JSONValueType:
  """Implements `resolve_typenames` within a `deserialization_guard` scope."""
  if not trusted:
    # Untrusted input: never import arbitrary modules/symbols; registry only.
    auto_import = False
    convert_unknown = False

  def _resolve_typename(v: Dict[str, Any]) -> bool:
    """Returns True if the subtree is resolved for the first time."""
    if JSONConvertible.TYPE_NAME_KEY not in v:
      return True
    raw_type = v[JSONConvertible.TYPE_NAME_KEY]
    if isinstance(raw_type, _ResolvedFactory):
      return raw_type.revalidate()
    if not isinstance(raw_type, str):
      if callable(raw_type) and trusted:
        return False
      raise TypeError(f'Invalid _type {raw_type!r} under trusted={trusted}.')
    type_name = v[JSONConvertible.TYPE_NAME_KEY]
    if type_name in ('type', 'function', 'method') and not trusted:
      raise TypeError(
          f'Symbol resolution of _type={type_name!r} is disabled under '
          'trusted=False.'
      )
    cls = None
    if type_name == 'type':
      factory_fn = _type_from_json(convert_unknown, trusted=trusted)
    elif type_name == 'function':
      factory_fn = _function_from_json(convert_unknown, trusted=trusted)
    elif type_name == 'method':
      factory_fn = _method_from_json(convert_unknown, trusted=trusted)
    else:
      cls = JSONConvertible.class_from_typename(type_name)
      if cls is None:
        if auto_import:
          try:
            cls = _load_symbol(type_name)
            assert inspect.isclass(cls), cls
          except (ModuleNotFoundError, AttributeError) as e:
            if not convert_unknown:
              raise TypeError(
                  f'Cannot load class {type_name!r}.\n'
                  'Try pass `convert_unknown=True` to load the object into '
                  '`pg.symbolic.UnknownObject` without depending on the type.'
              ) from e
        elif not convert_unknown:
          raise TypeError(
              f'Type name \'{type_name}\' is not registered '
              'with a `pg.JSONConvertible` subclass.\n'
              'Try pass `auto_import=True` to load the type from its module.'
          )

      factory_fn = getattr(cls, 'from_json', None)
      if cls is not None and factory_fn is None and not convert_unknown:
        raise TypeError(
            f'{cls} is not a `pg.JSONConvertible` subclass.'
            'Try pass `convert_unknown=True` to load the object into a '
            '`pg.symbolic.UnknownObject` without depending on the type.'
        )

      if factory_fn is None and convert_unknown:
        type_name = v[JSONConvertible.TYPE_NAME_KEY]
        def _factory_fn(json_value: Dict[str, Any], **kwargs):
          # See `pg.symbolic.UnknownObject` for details.
          unknown_object_cls = JSONConvertible.class_from_typename(
              'unknown_object'
          )
          # The constructor converts the fields without the caller's context,
          # so their shared references are resolved against it here.
          json_value = _resolve_shared_refs(json_value, kwargs.get('context'))
          return unknown_object_cls(type_name=type_name, **json_value)  # pyrefly: ignore[not-callable, unexpected-keyword]

        v[JSONConvertible.TYPE_NAME_KEY] = _ResolvedFactory(
            _factory_fn, None, type_name
        )
        return True
      assert cls is not None and factory_fn is not None
      _validate_resolved_class(cls, type_name, trusted)

    v[JSONConvertible.TYPE_NAME_KEY] = _ResolvedFactory(
        factory_fn, cls, type_name
    )
    return True

  def _visit(v) -> None:
    if isinstance(v, (tuple, list)):
      for x in v:
        _visit(x)
    elif isinstance(v, dict):
      if _resolve_typename(v):
        # Only resolve children when _types in this tree is not resolved
        # previously
        for x in getattr(v, 'sym_values', v.values)():
          _visit(x)
        factory = v.get(JSONConvertible.TYPE_NAME_KEY)
        if isinstance(factory, _ResolvedFactory):
          factory.validated_scope = _deserialization_scope()

  _visit(json_value)
  return json_value


#
# Helper methods for loading/saving Python types and functions.
#


def _type_to_json(t: Type[Any]) -> Dict[str, str]:
  """Converts a type to a JSON dict."""
  type_name = _type_name(t)
  origin = typing.get_origin(t) or t
  if '<locals>' not in type_name and origin is _load_symbol(type_name):
    result = {
        JSONConvertible.TYPE_NAME_KEY: 'type',
        'name': type_name,
    }
    args = typing.get_args(t)
    if args:
      result['args'] = to_json(args)
    return result
  else:
    raise ValueError(f'Cannot convert local class {type_name!r} to JSON.')


def _builtin_function_to_json(f: Any) -> Dict[str, str]:
  return {
      JSONConvertible.TYPE_NAME_KEY: 'function',
      'name': f'builtins.{f.__name__}'
  }


def _function_to_json(f: types.FunctionType) -> Dict[str, str]:
  """Converts a function to a JSON dict."""
  if ('<lambda>' == f.__name__                       # lambda functions.
      or (f.__code__.co_flags & inspect.CO_NESTED)   # local functions.
      ):
    return {
        JSONConvertible.TYPE_NAME_KEY: 'function',
        'name': _type_name(f),
        'code': base64.encodebytes(marshal.dumps(f.__code__)).decode('utf-8'),
        'defaults': to_json(f.__defaults__),
    }

  return {
      JSONConvertible.TYPE_NAME_KEY: 'function',
      'name': _type_name(f)
  }


def _method_to_json(f: types.MethodType) -> Dict[str, str]:
  """Converts a method to a JSON dict."""
  type_name = _type_name(f)  # pyrefly: ignore[bad-argument-type]
  if isinstance(f.__self__, type):
    return {
        JSONConvertible.TYPE_NAME_KEY: 'method',
        'name': type_name
    }
  raise ValueError(f'Cannot convert instance method {type_name!r} to JSON.')


_SUPPORTED_ANNOTATIONS = {
    typing.Annotated: 'typing.Annotated',
    typing.Any: 'typing.Any',
    typing.Sequence: 'typing.Sequence',
    collections.abc.Sequence: 'typing.Sequence',
    typing.List: 'typing.List',
    list: 'typing.List',
    typing.Tuple: 'typing.Tuple',
    typing.Mapping: 'typing.Mapping',
    collections.abc.Mapping: 'typing.Mapping',
    typing.MutableMapping: 'typing.MutableMapping',
    collections.abc.MutableMapping: 'typing.MutableMapping',
    typing.Dict: 'typing.Dict',
    dict: 'typing.Dict',
    typing.Union: 'typing.Union',
    typing.Optional: 'typing.Optional',
    typing.Callable: 'typing.Callable',
    collections.abc.Callable: 'typing.Callable',
    typing.Set: 'typing.Set',
    set: 'typing.Set',
    typing.FrozenSet: 'typing.FrozenSet',
    frozenset: 'typing.FrozenSet',
}

if hasattr(types, 'UnionType'):
  _SUPPORTED_ANNOTATIONS[types.UnionType] = 'typing.Union'  # pyrefly: ignore[unsupported-operation]


def _annotation_to_json(annotation) -> Dict[str, str]:
  """Converts a typing annotation to a JSON dict."""
  origin = typing.get_origin(annotation) or annotation
  if origin in _SUPPORTED_ANNOTATIONS:
    name = _SUPPORTED_ANNOTATIONS[origin]
  elif isinstance(origin, type):
    name = _type_name(origin)
  else:
    raise ValueError(f'Annotation cannot be converted to JSON: {annotation}.')

  result = {JSONConvertible.TYPE_NAME_KEY: 'type', 'name': name}
  args = typing.get_args(annotation)
  if args:
    if len(args) > 4:
      raise NotImplementedError(
          'Cannot convert generic type with more than 4 type arguments '
          f'into JSON. Encountered: {annotation}.'
      )
    result['args'] = to_json(args)
  return result


# A symbol cache allows a symbol to be resolved just once upon multiple
# serializations/deserializations.

_LOADED_SYMBOLS = {}

# Special builtin symbols which cannot be accessed from the `builtins` module.

_SPECIAL_BUILTIN_SYMBOLS = {
    'builtins.NoneType': type(None),
    'builtins.Ellipsis': ...,
}


def _load_symbol(type_name: str) -> Any:
  """Loads a symbol from its type name."""
  symbol = _LOADED_SYMBOLS.get(type_name, None)
  if symbol is not None:
    return symbol

  symbol = _SPECIAL_BUILTIN_SYMBOLS.get(type_name, None)
  if symbol is not None:
    _LOADED_SYMBOLS[type_name] = symbol
    return symbol

  # Import symbol based on the module and symbol name.
  *maybe_modules, symbol_name = type_name.split('.')
  module_end_pos = None

  # NOTE(daiyip): symbols could be nested within classes, for example::
  #
  #  class A:
  #    class B:
  #      @classmethod
  #      def x(cls):
  #        pass
  #
  # In such case, class A will have type name `<module>.A`;
  # class B will have type name `module.A.B` and class method `x`
  # will have `module.A.B.x` as its type name.
  #
  # To support nesting, we need to infer the module names from type names
  # correctly. This is done by detecting the first token in the module path
  # whose first letter is capitalized, assuming class names always start
  # with capital letters.
  for i, name in enumerate(maybe_modules):
    if name[0].isupper():
      module_end_pos = i
      break

  # Figure out module path and parent symbol names.
  if module_end_pos is None:
    module_name = '.'.join(maybe_modules)
    parent_symbols = []
  else:
    module_name = '.'.join(maybe_modules[:module_end_pos])
    parent_symbols = maybe_modules[module_end_pos:]

  if not module_name:
    raise ModuleNotFoundError(f'Cannot load symbol {type_name!r}.')

  # Import module and lookup parent symbols.
  module = importlib.import_module(module_name)
  parent = module
  for name in parent_symbols:
    parent = getattr(parent, name)

  # Lookup the final symbol.
  symbol = getattr(parent, symbol_name)
  _LOADED_SYMBOLS[type_name] = symbol
  return symbol


def _type_from_json(
    convert_unknown: bool, trusted: bool = True
) -> Callable[..., Any]:
  """Loads a type from a JSON dict."""
  def _fn(json_value: Dict[str, str], **kwargs) -> Type[Any]:
    del kwargs
    if not (trusted and _trusted_deserialization.get()):
      raise TypeError(
          "Symbol resolution of _type='type' "
          f'(name={json_value.get("name")!r}) is disabled under '
          'trusted=False because it imports and can execute arbitrary code '
          'during deserialization; pass trusted=True to opt in for trusted '
          'input. See b/522141119.'
      )
    try:
      t = _load_symbol(json_value['name'])
      if 'args' in json_value:
        args = from_json(json_value['args'], _typename_resolved=True)
        token = _binding_type_args_from_json.set(True)
        try:
          return _bind_type_args(t, args)
        finally:
          _binding_type_args_from_json.reset(token)
      return t
    except (ModuleNotFoundError, AttributeError) as e:
      if not convert_unknown:
        raise TypeError(
            f'Cannot load type {json_value["name"]!r}.\n'
            'Try pass `convert_unknown=True` to load the object '
            'into `pg.UnknownType` without depending on the type.'
        ) from e
      # See `pg.symbolic.UnknownType` for details.
      json_value[JSONConvertible.TYPE_NAME_KEY] = 'unknown_type'
      return from_json(json_value)  # pyrefly: ignore[bad-argument-type]
  return _fn


def _function_from_json(
    convert_unknown: bool, trusted: bool = True
) -> Callable[..., types.FunctionType]:
  """Loads a function from a JSON dict."""
  def _fn(json_value: Dict[str, str], **kwargs) -> types.FunctionType:
    del kwargs
    if not (trusted and _trusted_deserialization.get()):
      # Blocks both the `_load_symbol` branch and the `marshal.loads`/'code'
      # bytecode branch below (the raise precedes both).
      raise TypeError(
          "Symbol resolution of _type='function' "
          f'(name={json_value.get("name")!r}) is disabled under '
          'trusted=False because it imports/materializes and can execute '
          'arbitrary code during deserialization; pass trusted=True to opt '
          'in for trusted input. See b/522141119.'
      )
    function_name = json_value['name']
    if 'code' in json_value:
      if not _opaque_pickle_enabled:
        raise TypeError(
            'Deserializing a function from inline code is disabled because it '
            'uses `marshal.loads`, which can execute arbitrary code when the '
            'JSON comes from an untrusted source. '
            'Use json_conversion.enable_opaque_pickle() to opt in.'
        )
      code = marshal.loads(
          base64.decodebytes(json_value['code'].encode('utf-8')))
      defaults = from_json(json_value['defaults'], _typename_resolved=True)
      return types.FunctionType(
          code=code,
          globals=globals(),
          argdefs=defaults,
      )
    else:
      try:
        return _load_symbol(function_name)
      except (ModuleNotFoundError, AttributeError) as e:
        if not convert_unknown:
          raise TypeError(
              f'Cannot load function {function_name!r}.\n'
              'Try pass `convert_unknown=True` to load the object into '
              '`pg.UnknownFunction` without depending on the type.'
          ) from e
        json_value[JSONConvertible.TYPE_NAME_KEY] = 'unknown_function'
        return from_json(json_value)  # pyrefly: ignore[bad-argument-type]
  return _fn


def _method_from_json(
    convert_unknown: bool, trusted: bool = True
) -> Callable[..., types.MethodType]:
  """Loads a class method from a JSON dict."""
  def _fn(json_value: Dict[str, str], **kwargs) -> types.MethodType:
    del kwargs
    if not (trusted and _trusted_deserialization.get()):
      raise TypeError(
          "Symbol resolution of _type='method' "
          f'(name={json_value.get("name")!r}) is disabled under '
          'trusted=False because it imports and can execute arbitrary code '
          'during deserialization; pass trusted=True to opt in for trusted '
          'input. See b/522141119.'
      )
    try:
      return _load_symbol(json_value['name'])
    except (ModuleNotFoundError, AttributeError) as e:
      if not convert_unknown:
        raise TypeError(
            f'Cannot load method {json_value["name"]!r}.\n'
            'Try pass `convert_unknown=True` to load the object '
            'into `pg.UnknownMethod` without depending on the type.'
        ) from e
      json_value[JSONConvertible.TYPE_NAME_KEY] = 'unknown_method'
      return from_json(json_value)  # pyrefly: ignore[bad-argument-type]
  return _fn


def _bind_type_args(t, args):
  """Bind type args to a type."""
  # NOTE(daiyip): Haven't found an equivalence for expressing `t[**args]`,
  # thus we hard code the logic based on the number of type args. May change
  # if future when we find better ways of expressing this.
  assert args and len(args) <= 4, args
  if len(args) == 1:
    return t[args[0]]
  elif len(args) == 2:
    return t[args[0], args[1]]
  elif len(args) == 3:
    return t[args[0], args[1], args[2]]
  else:
    return t[args[0], args[1], args[2], args[3]]
