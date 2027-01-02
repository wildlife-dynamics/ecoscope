import numpy as np
import pandas as pd
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.column_roles import COLUMN_KINDS_KEYWORD
from ecoscope.platform.indexes import AllGrouper, ValueGrouper
from ecoscope.platform.tasks.data_sets._steps import processing_step_schemas
from ecoscope.platform.tasks.transformation import explode, explode_for_groupers


def test_explode():
    df = pd.DataFrame(
        {
            "id": ["id1", "id2", "id3", "id4"],
            "column": [["a", "b", "c"], ["a"], [], ["c", "d", "d", "f"]],
        }
    )

    exploded_df = explode(df, "column", ignore_index=True)
    expected_df = pd.DataFrame(
        {
            "id": ["id1", "id1", "id1", "id2", "id3", "id4", "id4", "id4", "id4"],
            "column": ["a", "b", "c", "a", None, "c", "d", "d", "f"],
        }
    )
    pd.testing.assert_frame_equal(exploded_df, expected_df)


def test_explode_keeps_the_index_by_default():
    df = pd.DataFrame({"column": [["a", "b"], ["c"]]}, index=pd.Index(["x", "y"], name="key"))

    exploded_df = explode(df, "column")
    assert exploded_df.index.tolist() == ["x", "x", "y"] and exploded_df.index.name == "key"
    assert exploded_df["column"].tolist() == ["a", "b", "c"]


def test_explode_lists_the_kinds_of_column_that_hold_lists():
    assert COLUMN_KINDS_KEYWORD == "ecoscope:column_kinds"
    for schema in (jsonschema_from_task_func(explode), processing_step_schemas()["explode"]):
        assert schema["properties"]["column_name"][COLUMN_KINDS_KEYWORD] == ["multi_category", "other"]


def test_explode_stores_numbers_as_numbers():
    df = pd.DataFrame({"column": [[1, 2], [3], []]}, index=[0, 0, 1])

    exploded_df = explode(df, "column")
    assert exploded_df["column"].dtype == "float64"
    assert exploded_df.index.tolist() == [0, 0, 0, 1]
    assert exploded_df["column"].tolist()[:3] == [1.0, 2.0, 3.0]


def test_explode_numbering_the_rows_keeps_a_named_index_level_as_a_column():
    df = pd.DataFrame({"column": [["a", "b"], ["c"]]}, index=pd.Index(["x", "y"], name="site"))

    exploded_df = explode(df, "column", ignore_index=True)
    expected_df = pd.DataFrame({"site": ["x", "x", "y"], "column": ["a", "b", "c"]})
    pd.testing.assert_frame_equal(exploded_df, expected_df)


def test_explode_for_groupers_explodes_only_selected_list_columns():
    df = pd.DataFrame(
        {
            "patrol_member_names": [["Asha", "Ben"], ["Chidi"]],
            "patrol_asset_names": [["LC"], ["LC"]],
            "dist_meters": [12000.0, 5000.0],
        }
    )
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_member_names")])
    assert out["patrol_member_names"].tolist() == ["Asha", "Ben", "Chidi"]
    assert out["dist_meters"].tolist() == [12000.0, 12000.0, 5000.0]
    assert out["patrol_asset_names"].tolist() == [["LC"], ["LC"], ["LC"]]


def test_explode_for_groupers_empty_list_keeps_one_row():
    df = pd.DataFrame({"patrol_member_names": [[]], "dist_meters": [1.0]})
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_member_names")])
    assert len(out) == 1 and out["patrol_member_names"].tolist() == ["None"]


def test_explode_for_groupers_is_noop_for_all_grouper_scalar_and_absent_columns():
    df = pd.DataFrame({"patrol_type": ["a", "b"], "patrol_member_names": [["x"], ["y", "z"]]})
    assert explode_for_groupers(df, AllGrouper()).equals(df)
    assert explode_for_groupers(df, [ValueGrouper(index_name="patrol_type")]).equals(df)
    assert explode_for_groupers(df, [ValueGrouper(index_name="missing")]).equals(df)


def test_explode_for_groupers_preserves_multiindex_levels():
    df = pd.DataFrame({"patrol_member_names": [["a", "b"]], "v": [1]}).set_index(
        pd.Index(["2026-01"], name="TemporalGrouper_%Y-%m"), append=True
    )
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_member_names")])
    assert out.index.names == df.index.names and len(out) == 2


def test_explode_for_groupers_handles_ndarray_cells():
    df = pd.DataFrame({"patrol_member_names": [np.array(["a", "b"]), np.array([], dtype=object)], "v": [1, 2]})
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_member_names")])
    assert out["patrol_member_names"].tolist() == ["a", "b", "None"]


def test_explode_for_groupers_splits_member_days_across_members():
    df = pd.DataFrame(
        {
            "patrol_member_names": [["Asha", "Ben", "Chidi"], []],
            "leg_member_days": [3.0, 0.0],
            "leg_active_seconds": [3600.0, 1800.0],
        }
    )
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_member_names")])
    assert out["patrol_member_names"].tolist() == ["Asha", "Ben", "Chidi", "None"]
    assert out["leg_member_days"].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert out["leg_active_seconds"].tolist() == [3600.0, 3600.0, 3600.0, 1800.0]
    assert df["leg_member_days"].tolist() == [3.0, 0.0]


def test_explode_for_groupers_asset_explode_keeps_member_days():
    df = pd.DataFrame({"patrol_asset_names": [["LC", "Truck"]], "leg_member_days": [3.0]})
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_asset_names")])
    assert out["patrol_asset_names"].tolist() == ["LC", "Truck"]
    assert out["leg_member_days"].tolist() == [3.0, 3.0]


def test_explode_for_groupers_splits_member_days_across_member_ids_too():
    df = pd.DataFrame({"patrol_members": [["s1", "s2"], ["s3"]], "leg_member_days": [4.0, 1.0]})
    out = explode_for_groupers(df, [ValueGrouper(index_name="patrol_members")])
    assert out["patrol_members"].tolist() == ["s1", "s2", "s3"]
    assert out["leg_member_days"].tolist() == [2.0, 2.0, 1.0]


def test_explode_for_groupers_gives_each_member_one_day_for_a_patrol_split_into_legs():
    from ecoscope.io.earthranger_utils import patrol_segments_from_patrols_df

    segments = [
        {
            "id": f"seg{i}",
            "time_range": {"start_time": f"2026-01-05T0{i}:00:00Z", "end_time": f"2026-01-05T0{i}:30:00Z"},
            "members": ["s1", "s2"],
        }
        for i in range(1, 6)
    ]
    legs = patrol_segments_from_patrols_df(
        pd.DataFrame([{"id": "p1", "serial_number": 1, "patrol_segments": segments}])
    )
    legs["patrol_members"] = [s["members"] for s in segments]
    out = explode_for_groupers(legs, [ValueGrouper(index_name="patrol_members")])
    assert out.groupby("patrol_members")["leg_member_days"].sum().to_dict() == {"s1": 1.0, "s2": 1.0}
