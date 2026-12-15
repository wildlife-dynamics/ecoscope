import sys
from dataclasses import dataclass
from typing import Annotated

import geopandas as gpd
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pandera.typing as pa_typing
import pytest
from geopandas.array import GeometryArray
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from shapely.geometry import Point
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.annotations import (
    AdvancedField,
    AnyGeoDataFrame,
    DataFrame,
    EmptyDataFrameModel,
    JsonSerializableDataFrameModel,
)


def test_advanced_field_task_annotation():
    def f(
        basic_field: Annotated[str, Field()],
        advanced_field: Annotated[str, AdvancedField(default=None)],
    ):
        pass

    schema = jsonschema_from_task_func(f)
    assert set(schema["properties"]) == {"basic_field", "advanced_field"}
    assert set(schema["required"]) == {"basic_field"}
    assert schema["properties"]["advanced_field"]["ecoscope:advanced"]


def test_advanced_field_nested_basemodel_annotated():
    class NestedModel(BaseModel):
        basic_field: Annotated[str, Field()]
        advanced_field: Annotated[str, AdvancedField(default=None)]

    def f(nested_model: Annotated[NestedModel, Field()]):
        pass

    schema = jsonschema_from_task_func(f)
    nested_model_def = schema["$defs"]["NestedModel"]
    assert set(nested_model_def["properties"]) == {"basic_field", "advanced_field"}
    assert set(nested_model_def["required"]) == {"basic_field"}


def test_advanced_field_nested_basemodel_not_annotated():
    class NestedModel(BaseModel):
        basic_field: str = Field()
        advanced_field: str = AdvancedField(default=None)

    def f(nested_model: Annotated[NestedModel, Field()]):
        pass

    schema = jsonschema_from_task_func(f)
    nested_model_def = schema["$defs"]["NestedModel"]
    assert set(nested_model_def["properties"]) == {"basic_field", "advanced_field"}
    assert set(nested_model_def["required"]) == {"basic_field"}


def test_advanced_field_nested_dataclass_annotated():
    @dataclass
    class NestedModel:
        basic_field: Annotated[str, Field()]
        advanced_field: Annotated[str, AdvancedField(default=None)]

    def f(nested_model: Annotated[NestedModel, Field()]):
        pass

    schema = jsonschema_from_task_func(f)
    nested_model_def = schema["$defs"]["NestedModel"]
    assert set(nested_model_def["properties"]) == {"basic_field", "advanced_field"}
    assert set(nested_model_def["required"]) == {"basic_field"}


def test_advanced_field_nested_dataclass_not_annotated():
    @dataclass
    class NestedModel:
        basic_field: str = Field()
        advanced_field: str = AdvancedField(default=None)

    def f(nested_model: Annotated[NestedModel, Field()]):
        pass

    schema = jsonschema_from_task_func(f)
    nested_model_def = schema["$defs"]["NestedModel"]
    assert set(nested_model_def["properties"]) == {"basic_field", "advanced_field"}
    assert set(nested_model_def["required"]) == {"basic_field"}


def test_advanced_field_task_annotation_without_default_raises():
    expected_error_message = "A default is required for fields constructed with 'AdvancedField'."

    with pytest.raises(ValueError, match=expected_error_message):
        AdvancedField()

    with pytest.raises(ValueError, match=expected_error_message):

        def f(advanced_field: Annotated[str, AdvancedField()]):
            pass


def test_advanced_field_default_can_be_arg_or_kw():
    does_not_raise = AdvancedField(1)
    assert does_not_raise.default == 1

    also_does_not_raise = AdvancedField(default=1)
    assert also_does_not_raise.default == 1


def test_advanced_field_json_schema_extra():
    def f(
        basic_field: Annotated[str, Field()],
        advanced_field: Annotated[str, AdvancedField(default=None)],
        with_extra: Annotated[
            str,
            AdvancedField(default=None, json_schema_extra={"arbitrary:field": True}),
        ],
    ):
        pass

    schema = jsonschema_from_task_func(f)
    assert set(schema["properties"]) == {"basic_field", "advanced_field", "with_extra"}
    assert set(schema["required"]) == {"basic_field"}
    assert schema["properties"]["advanced_field"]["ecoscope:advanced"]
    assert schema["properties"]["with_extra"]["ecoscope:advanced"]
    assert schema["properties"]["with_extra"]["arbitrary:field"]


def test_advanced_field_json_schema_extra_raises_on_conflict():
    expected_error_message = (
        "Fields constructed with 'AdvancedField' cannot override "
        r"json_schema_extra: dict_keys\(\['ecoscope:advanced'\]\)"
    )
    with pytest.raises(ValueError, match=expected_error_message):
        AdvancedField(default=None, json_schema_extra={"ecoscope:advanced": False})


def test_dataframe_type():
    df = pd.DataFrame(data={"col1": [1, 2]})

    class ValidSchema(JsonSerializableDataFrameModel):
        col1: pa_typing.Series[int] = pa.Field(unique=True)

    class ValidModel(BaseModel):
        df: DataFrame[ValidSchema]

    ValidModel(df=df)

    class InvalidSchema(JsonSerializableDataFrameModel):
        # Invalid because col1 elements are ints, not strings
        col1: pa_typing.Series[str] = pa.Field(unique=True)

    class InvalidModel(BaseModel):
        df: DataFrame[InvalidSchema]

    with pytest.raises(ValidationError):
        InvalidModel(df=df)

    class EmptyModel(BaseModel):
        df: DataFrame[EmptyDataFrameModel]

    EmptyModel(df=pd.DataFrame())

    with pytest.raises(ValidationError):
        EmptyModel(df=df)


class _DefaultsSchema(JsonSerializableDataFrameModel):
    a: pa_typing.Series[int] = pa.Field(coerce=True)
    b: pa_typing.Series[str] = pa.Field(default="x")
    c: pa_typing.Series[float] = pa.Field(default=0.0)

    class Config:
        add_missing_columns = True


class _NullableSchema(JsonSerializableDataFrameModel):
    col: pa_typing.Series[float] = pa.Field(nullable=True)


def _defaults_input() -> pd.DataFrame:
    return pd.DataFrame({"a": ["1", "2"], "b": ["y", None]})


def test_dataframe_validation_leaves_caller_unchanged():
    df = _defaults_input()
    snapshot = df.copy(deep=True)
    out = TypeAdapter(DataFrame[_DefaultsSchema]).validate_python(df)
    pd.testing.assert_frame_equal(df, snapshot)
    assert out is not df


def test_dataframe_validation_matches_pandera():
    df = _defaults_input()
    expected = _DefaultsSchema.validate(df.copy(deep=True))
    out = TypeAdapter(DataFrame[_DefaultsSchema]).validate_python(df)
    pd.testing.assert_frame_equal(out, expected)
    assert out.b.tolist() == ["y", "x"]
    assert out.c.tolist() == [0.0, 0.0]
    assert out.a.dtype == "int64"


def test_dataframe_validation_does_not_deep_copy(mocker):
    class ValidSchema(JsonSerializableDataFrameModel):
        col1: pa_typing.Series[int] = pa.Field(unique=True)

    df = pd.DataFrame(data={"col1": [1, 2]})
    adapter = TypeAdapter(DataFrame[ValidSchema])
    spy = mocker.spy(pd.DataFrame, "copy")
    adapter.validate_python(df)
    deep_flags = [c.kwargs.get("deep", c.args[1] if len(c.args) > 1 else True) for c in spy.call_args_list]
    assert not any(deep_flags)


def test_inplace_edit_on_validated_frame_does_not_reach_caller():
    df = pd.DataFrame({"col": [1.0, np.nan]})
    snapshot = df.copy(deep=True)
    out = TypeAdapter(DataFrame[_NullableSchema]).validate_python(df)
    out.fillna({"col": 0.0}, inplace=True)
    assert out.col.tolist() == [1.0, 0.0]
    pd.testing.assert_frame_equal(df, snapshot)


def test_dataframe_non_frame_inputs_match_pandera_hook():
    class S(JsonSerializableDataFrameModel):
        col1: pa_typing.Series[int] = pa.Field()

    out = TypeAdapter(DataFrame[S]).validate_python({"col1": [1, 2]})
    assert isinstance(out, pd.DataFrame)
    assert out.col1.tolist() == [1, 2]
    with pytest.raises(ValidationError):
        TypeAdapter(DataFrame[S]).validate_python(3)
    assert TypeAdapter(DataFrame[S] | None).validate_python(None) is None


def test_geodataframe_keeps_type_crs_and_attrs():
    df = gpd.GeoDataFrame({"v": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326")
    df.attrs = {"k": "v"}
    snapshot = df.copy(deep=True)
    out = TypeAdapter(AnyGeoDataFrame).validate_python(df)
    assert isinstance(out, gpd.GeoDataFrame)
    assert out.crs == df.crs
    assert out.attrs == {"k": "v"}
    pd.testing.assert_frame_equal(df, snapshot)

    out.set_crs(3857, allow_override=True, inplace=True)
    assert df.crs == "EPSG:4326"
    out = TypeAdapter(AnyGeoDataFrame).validate_python(df)
    # The warning class differs between geopandas versions.
    with pytest.warns((FutureWarning, DeprecationWarning), match="Overriding the CRS"):
        out.crs = "EPSG:3857"
    assert df.crs == "EPSG:4326"


def test_geodataframe_validation_avoids_geopandas_private_attrs(monkeypatch):
    # A geopandas rename of GeometryArray._data must not break validation of every GeoDataFrame.
    real_getattribute = GeometryArray.__getattribute__

    def getattribute(self, name):
        if name == "_data" and sys._getframe(1).f_globals.get("__name__") == "ecoscope.platform.annotations":
            raise AttributeError(name)
        return real_getattribute(self, name)

    monkeypatch.setattr(GeometryArray, "__getattribute__", getattribute)
    df = gpd.GeoDataFrame({"v": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    out = TypeAdapter(AnyGeoDataFrame).validate_python(df)
    assert out.crs == df.crs
