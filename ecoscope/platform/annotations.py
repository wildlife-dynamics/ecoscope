import functools
from typing import Annotated, Any, Callable, ParamSpec, TypeVar, Union, get_args, get_origin

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pandera.pandas as pa
import pandera.typing as pa_typing
from geopandas.array import GeometryArray, GeometryDtype  # type: ignore[import-untyped]
from pandera.errors import SchemaError, SchemaInitError
from pydantic import Field, GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaValue, WithJsonSchema
from pydantic_core import core_schema as cs
from wt_contracts import CodecRef, ModelDumpCacheable

FP = ParamSpec("FP")


def create_custom_field(
    field_name: str,
    always_set: dict,
    require_default: bool,
    *,
    __f: Callable[FP, FieldInfo] = Field,  # type: ignore[assignment]
) -> Callable[FP, FieldInfo]:
    """A factory function which creates a custom Field with `always_set` kwargs always set.
    Note that the `always_set` kwargs will not be omitted from the signature of the returned
    custom Field as understood by static type checkers, but they will raise `ValueError` at
    runtime if overridden. If `require_default` is `True`, the user must provide a default when
    calling the custom Field.

    Args:
        always_set (dict): The keyword arguments to always set on Field.
        require_default (bool): If True, the user must provide a default when calling
            the custom Field.
        __f (Callable[FP, FR], optional): Defaults to Field. This is included in the signature
            for editor support only; the default should not be overridden.
    """
    if not __f == Field:
        raise ValueError(
            "This factory only supports `pydantic.Field` as the value for `__f`; `__f` "
            "is included in the signature for editor support only; the default should "
            "not be overridden."
        )

    def wrapper(*args, **kwargs):
        # Take a copy of always_set since we may want to mutate it
        fixed_kwargs = always_set.copy()
        if require_default and (not args and "default" not in kwargs):
            raise ValueError(f"A default is required for fields constructed with '{field_name}'.")
        # In the specific case of json_schema_extra, we want to merge anything in
        # always_set into the user provided kwargs, and raise on any conflicts
        if always_json_schema_extra := always_set.get("json_schema_extra", False):
            user_json_schema_extra = kwargs.pop("json_schema_extra", {})
            if any(key in user_json_schema_extra for key in always_json_schema_extra):
                raise ValueError(
                    f"Fields constructed with '{field_name}' cannot override "
                    f"json_schema_extra: {always_json_schema_extra.keys()}"
                )
            fixed_kwargs["json_schema_extra"] = user_json_schema_extra | always_json_schema_extra
        if any(key in kwargs for key in always_set):
            raise ValueError(f"Fields constructed with '{field_name}' cannot override: {always_set.keys()}")
        kwargs.update(fixed_kwargs)
        return __f(*args, **kwargs)

    return wrapper


AdvancedField = create_custom_field(  # type: ignore[var-annotated]
    "AdvancedField",
    always_set={"json_schema_extra": {"ecoscope:advanced": True}},
    require_default=True,
)


class CacheableModel(ModelDumpCacheable):
    """Mixin declaring `codecs.model_codec`: `class Thing(BaseModel, CacheableModel)`.

    Here rather than in `codecs.py` so that a model module can declare its
    codec without importing pandas, and so that the import path is a string
    nothing has to resolve until a step is actually cached.
    """

    __wt_codec__ = "ecoscope.platform.codecs:model_codec"


class JsonSerializableDataFrameModel(pa.DataFrameModel):
    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: cs.CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return cls.to_json_schema()


class EmptyDataFrameModel(JsonSerializableDataFrameModel):
    @pa.dataframe_check
    def is_empty(cls, df: pd.DataFrame):  # type: ignore[misc]
        return df.empty


DataFrameSchema = TypeVar("DataFrameSchema", bound=JsonSerializableDataFrameModel)


def _validate_frame(obj: Any, schema_model: type[pa.DataFrameModel]) -> pd.DataFrame:
    # pandera's pydantic hook, except it validates in place on a shallow copy instead of deep-copying.
    try:
        schema = schema_model.to_schema()
    except SchemaInitError as exc:
        raise ValueError(f"{schema_model.__name__} cannot be converted to a DataFrameSchema:\n{exc}") from exc
    data = pa_typing.DataFrame.from_format(obj, schema_model.__config__).copy(deep=False)
    if isinstance(data, gpd.GeoDataFrame):
        # The CRS lives on the GeometryArray, which a shallow copy shares; a fresh array over
        # the same buffer keeps set_crs/.crs on the output off the caller.
        for col in data.columns[data.dtypes == GeometryDtype()]:
            arr = data[col].values
            data[col] = GeometryArray(arr.to_numpy(), crs=arr.crs)
    try:
        valid = schema.validate(data, inplace=True)
    except SchemaError as exc:
        raise ValueError(str(exc)) from exc
    return pa_typing.DataFrame.to_format(valid, schema_model.__config__)


class _ShallowCopyValidation:
    """Replaces pandera's pydantic validation of `pa_typing.DataFrame[Schema]`.

    A shallow copy is enough: pandera's defaults, coercion and missing columns replace whole
    columns, copy-on-write (turned on in `ecoscope.platform`) keeps in-place writes off the caller,
    and each geometry column gets its own GeometryArray so CRS changes stay off it too.
    """

    def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> cs.CoreSchema:
        (schema_model,) = get_args(source)
        if isinstance(schema_model, TypeVar):
            return handler(source)
        return cs.no_info_plain_validator_function(functools.partial(_validate_frame, schema_model=schema_model))


DataFrame = Annotated[
    pa_typing.DataFrame[DataFrameSchema],
    _ShallowCopyValidation(),
    # pa.typing.DataFrame is very hard to meaningfully serialize to JSON. Pandera itself
    # does not yet support this, see: https://github.com/unionai-oss/pandera/issues/421.
    # The "ideal" workaround I think involves overriding `__get_pydantic_json_schema__`,
    # as worked for `JsonSerializableDataFrameModel` above, however the meaningful data
    # we would want to access within that classmethod is the subscripted `DataframeSchema`
    # type passed by the user. This *is* accessible outside classmethods (in the context
    # in which the subscription happens) with `typing.get_args`. However, that does not work
    # on the `cls` object we have in the classmethod. It *feels* like this SO post somehow
    # points towards a solution: https://stackoverflow.com/a/65064882, but I really struggled
    # to make it work. So in the interim, we will just always use the generic schema declared
    # below, which will not contain any schema-specific information. This *will not* affect
    # validation behavior, only JSON Schema generation.
    WithJsonSchema({"type": "ecoscope.platform.annotations.DataFrame"}),
    CodecRef("ecoscope.platform.codecs:FRAME"),
]


class GeoDataFrameBaseSchema(JsonSerializableDataFrameModel):
    # pandera does support geopandas types (https://pandera.readthedocs.io/en/stable/geopandas.html)
    # but this would require this module depending on geopandas, which we are trying to avoid. so
    # unless we come up with another solution, for now we are letting `geometry` contain anything.
    geometry: pa_typing.Series[Any] = pa.Field(nullable=True)


class StrictGeoDataFrameBaseSchema(JsonSerializableDataFrameModel):
    geometry: pa_typing.Series[Any] = pa.Field(nullable=False)


AnyDataFrame = DataFrame[JsonSerializableDataFrameModel]
AnyGeoDataFrame = DataFrame[GeoDataFrameBaseSchema]
EmptyDataFrame = DataFrame[EmptyDataFrameModel]
AnyDataFrameOrEmpty = Union[AnyDataFrame, EmptyDataFrame]
AnyGeoDataFrameOrEmpty = Union[AnyGeoDataFrame, EmptyDataFrame]


def is_subscripted_pandera_dataframe(obj):
    if hasattr(obj, "__origin__") and hasattr(obj, "__args__"):
        if get_origin(obj) == pa_typing.DataFrame:
            return True
    return False
