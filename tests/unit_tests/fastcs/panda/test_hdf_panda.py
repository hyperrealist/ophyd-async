from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from unittest.mock import ANY, call

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
import pytest
from scanspec.core import Path
from scanspec.specs import Fly, Line

from ophyd_async.core import (
    DetectorTrigger,
    DeviceVector,
    StaticFilenameProvider,
    StaticPathProvider,
    TriggerInfo,
    callback_on_mock_put,
    init_devices,
    set_mock_value,
)
from ophyd_async.epics.motor import Motor
from ophyd_async.fastcs.panda import (
    DatasetTable,
    HDFPanda,
    InencBlock,
    PandaBitMux,
    PandaCaptureMode,
    PandaHdf5DatasetType,
    PosOutScaleOffset,
    ScanSpecInfo,
    ScanSpecSeqTableFlyableLogic,
)
from ophyd_async.testing import (
    assert_configuration,
    assert_has_calls,
    wait_for_pending_wakeups,
)

PANDA_DETECTOR_NAME = "mock_panda"

TABLES = [
    DatasetTable(
        name=[],
        dtype=[],
    ),
    DatasetTable(
        name=["x"],
        dtype=[PandaHdf5DatasetType.UINT_32],
    ),
    DatasetTable(
        name=[
            "x",
            "y",
            "y_min",
            "y_max",
        ],
        dtype=[
            PandaHdf5DatasetType.UINT_32,
            PandaHdf5DatasetType.FLOAT_64,
            PandaHdf5DatasetType.FLOAT_64,
            PandaHdf5DatasetType.FLOAT_64,
        ],
    ),
]


@pytest.fixture
async def hdf_panda(tmp_path) -> HDFPanda:
    path_provider = StaticPathProvider(StaticFilenameProvider("test-panda"), tmp_path)

    async with init_devices(mock=True):
        panda = HDFPanda("HDFPANDA:", path_provider=path_provider)

    def set_active(value: bool, wait: bool = True):
        set_mock_value(panda.pcap.active, value)

    callback_on_mock_put(panda.pcap.arm, set_active)
    set_mock_value(panda.data.directory_exists, True)
    set_mock_value(
        panda.data.datasets,
        DatasetTable(
            name=["x", "y"],
            dtype=[PandaHdf5DatasetType.UINT_32, PandaHdf5DatasetType.FLOAT_64],
        ),
    )

    return panda


@pytest.mark.parametrize("table", TABLES)
async def test_open_returns_correct_descriptors_and_resources(
    hdf_panda: HDFPanda, table: DatasetTable, caplog, tmp_path
):
    set_mock_value(hdf_panda.data.datasets, table)
    with caplog.at_level(logging.WARNING):
        await hdf_panda.prepare(TriggerInfo(trigger=DetectorTrigger.EXTERNAL_LEVEL))
        description = await hdf_panda.describe()

        # Check if empty datasets table leads to warning log message
        if len(table) == 0:
            assert "DATASETS table is empty!" in caplog.text

    uri = f"file://localhost/{tmp_path.as_posix().lstrip('/')}/test-panda.h5"
    for key, entry, expected_key in zip(
        description.keys(), description.values(), table.name, strict=True
    ):
        assert key == expected_key
        assert entry == {
            "source": uri,
            "shape": [1],
            "dtype": "number",
            "dtype_numpy": "<f8",
            "external": "STREAM:",
        }

    set_mock_value(hdf_panda.data.num_captured, 7)
    docs = [doc async for doc in hdf_panda.collect_asset_docs()]
    sr = docs[: len(table)]
    sd = docs[len(table) :]

    # Expect an SR and SD for each row of the table
    assert len(sr) == len(sd) == len(table)

    for i, name in enumerate(table.name):
        assert sr[i] == (
            "stream_resource",
            {
                "data_key": name,
                "mimetype": "application/x-hdf5",
                "parameters": {
                    "chunk_shape": (1024,),
                    "dataset": f"/{name}",
                },
                "uid": ANY,
                "uri": uri,
            },
        )
        assert sd[i] == (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 0, "stop": 7},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[i][1]["uid"],
                "uid": ANY,
            },
        )


async def test_open_sets_correct_signals(hdf_panda: HDFPanda, tmp_path):
    await hdf_panda.prepare(TriggerInfo(trigger=DetectorTrigger.EXTERNAL_LEVEL))
    assert_has_calls(
        hdf_panda,
        [
            call.data.create_directory.put(0),
            call.data.flush_period.put(0),
            call.data.hdf_directory.put(str(tmp_path)),
            call.data.hdf_file_name.put("test-panda.h5"),
            call.data.capture_mode.put(PandaCaptureMode.FOREVER),
            call.data.capture.put(True),
            call.pcap.arm.put(True),
        ],
    )


async def test_close_sets_correct_signals(hdf_panda: HDFPanda):
    await hdf_panda.unstage()
    assert_has_calls(hdf_panda.pcap, [call.arm.put(False)])
    assert_has_calls(hdf_panda.data, [call.capture.put(False)])


async def test_flyscan_documents(hdf_panda: HDFPanda, tmp_path):
    # Check there are no config sigs
    config_description = await hdf_panda.describe_configuration()
    assert config_description == {}
    await assert_configuration(hdf_panda, {})
    # Prepare for N frames
    await hdf_panda.prepare(
        TriggerInfo(
            trigger=DetectorTrigger.EXTERNAL_LEVEL,
            collections_per_event=3,
            number_of_events=5,
        )
    )
    # Check it is making 3 collections in each event
    description = await hdf_panda.describe()
    uri = f"file://localhost/{tmp_path.as_posix().lstrip('/')}/test-panda.h5"
    assert description == {
        "x": {
            "dtype": "array",
            "dtype_numpy": "<f8",
            "external": "STREAM:",
            "shape": [3],
            "source": uri,
        },
        "y": {
            "dtype": "array",
            "dtype_numpy": "<f8",
            "external": "STREAM:",
            "shape": [3],
            "source": uri,
        },
    }
    assert hdf_panda.hints == {"fields": []}
    # Kick it off and start it completing
    await hdf_panda.kickoff()
    status = hdf_panda.complete()
    # Check it makes nothing
    docs = [doc async for doc in hdf_panda.collect_asset_docs()]
    assert docs == []
    # Make 2 and 1/3 events and check they are produced
    set_mock_value(hdf_panda.data.num_captured, 7)
    docs = [doc async for doc in hdf_panda.collect_asset_docs()]
    sr = docs[:2]
    sd = docs[2:]
    assert sr == [
        (
            "stream_resource",
            {
                "data_key": "x",
                "mimetype": "application/x-hdf5",
                "parameters": {"chunk_shape": (1024,), "dataset": "/x"},
                "uid": ANY,
                "uri": uri,
            },
        ),
        (
            "stream_resource",
            {
                "data_key": "y",
                "mimetype": "application/x-hdf5",
                "parameters": {"chunk_shape": (1024,), "dataset": "/y"},
                "uid": ANY,
                "uri": uri,
            },
        ),
    ]
    assert sd == [
        (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 0, "stop": 2},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[0][1]["uid"],
                "uid": ANY,
            },
        ),
        (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 0, "stop": 2},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[1][1]["uid"],
                "uid": ANY,
            },
        ),
    ]
    assert not status.done
    # Update and check it completes
    set_mock_value(hdf_panda.data.num_captured, 15)
    set_mock_value(hdf_panda.pcap.active, False)
    docs = [doc async for doc in hdf_panda.collect_asset_docs()]
    assert docs == [
        (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 2, "stop": 5},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[0][1]["uid"],
                "uid": ANY,
            },
        ),
        (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 2, "stop": 5},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[1][1]["uid"],
                "uid": ANY,
            },
        ),
    ]
    await wait_for_pending_wakeups()
    assert status.done
    # Check that another kickoff without prepare is not allowed
    with pytest.raises(
        RuntimeError,
        match="Kickoff requested 15:30, but detector was only prepared up to 15",
    ):
        await hdf_panda.kickoff()
    # But preparing again is ok
    await hdf_panda.prepare(
        TriggerInfo(
            collections_per_event=3,
            number_of_events=3,
            trigger=DetectorTrigger.EXTERNAL_LEVEL,
        )
    )
    await hdf_panda.kickoff()
    # Completing adds indexes to the same resource
    status = hdf_panda.complete()
    set_mock_value(hdf_panda.data.num_captured, 24)
    set_mock_value(hdf_panda.pcap.active, False)
    docs = [doc async for doc in hdf_panda.collect_asset_docs()]
    assert docs == [
        (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 5, "stop": 8},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[0][1]["uid"],
                "uid": ANY,
            },
        ),
        (
            "stream_datum",
            {
                "descriptor": "",
                "indices": {"start": 5, "stop": 8},
                "seq_nums": {"start": 0, "stop": 0},
                "stream_resource": sr[1][1]["uid"],
                "uid": ANY,
            },
        ),
    ]
    await wait_for_pending_wakeups()
    assert status.done


async def test_get_indices_written(hdf_panda: HDFPanda):
    await hdf_panda.prepare(
        TriggerInfo(
            trigger=DetectorTrigger.EXTERNAL_LEVEL,
            collections_per_event=3,
            number_of_events=5,
        )
    )
    set_mock_value(hdf_panda.data.num_captured, 4)
    assert await hdf_panda.get_index() == 1  # 4 // collections_per_event
    set_mock_value(hdf_panda.data.num_captured, 12)
    assert await hdf_panda.get_index() == 4  # 12 // collections_per_event


async def test_oserror_when_hdf_dir_does_not_exist(hdf_panda: HDFPanda):
    set_mock_value(hdf_panda.data.directory_exists, False)
    with pytest.raises(OSError):
        await hdf_panda.prepare(TriggerInfo(trigger=DetectorTrigger.EXTERNAL_LEVEL))


async def test_deadtime(hdf_panda: HDFPanda):
    supported_triggers, deadtime = await hdf_panda.get_trigger_deadtime()
    assert deadtime == 8e-9
    assert supported_triggers == {DetectorTrigger.EXTERNAL_LEVEL}


class _HDFPandaWithInenc(HDFPanda):
    inenc: DeviceVector[InencBlock]


@pytest.fixture
async def fly_panda(tmp_path) -> _HDFPandaWithInenc:
    path_provider = StaticPathProvider(StaticFilenameProvider("test-panda"), tmp_path)
    async with init_devices(mock=True):
        panda = _HDFPandaWithInenc("HDFPANDA:", path_provider=path_provider)
    set_mock_value(panda.data.directory_exists, True)
    set_mock_value(
        panda.data.datasets,
        DatasetTable(
            name=["SampleX", "SampleY"],
            dtype=[PandaHdf5DatasetType.FLOAT_64, PandaHdf5DatasetType.FLOAT_64],
        ),
    )
    for number, (scale, offset, dataset) in {
        1: (0.02, 0.5, "SampleX"),
        2: (0.2, -1.0, "SampleY"),
    }.items():
        inenc = panda.inenc[number]
        set_mock_value(inenc.val_scale, scale)
        set_mock_value(inenc.val_offset, offset)
        set_mock_value(not_none(inenc.val_units), "mm")
        set_mock_value(not_none(inenc.val_dataset), dataset)
    callback_on_mock_put(
        panda.pcap.arm, lambda v, wait=True: set_mock_value(panda.pcap.active, v)
    )
    return panda


def not_none(signal):
    assert signal is not None
    return signal


@pytest.fixture
async def xy_motors():
    async with init_devices(mock=True):
        x = Motor("BLxxI-MO-STAGE-01:X", name="sample_stage-x")
        y = Motor("BLxxI-MO-STAGE-01:Y", name="sample_stage-y")
    return x, y


def _serialized_axes(serialized):
    if isinstance(serialized, dict):
        if "axis" in serialized:
            yield serialized["axis"]
        for value in serialized.values():
            yield from _serialized_axes(value)


def _fly_with_seq_table(panda: _HDFPandaWithInenc, logic, info: ScanSpecInfo):
    flyer = logic.with_device("seq_flyer")
    seq = panda.seq[1]
    num_points = len(Path(info.spec.calculate()).consume())

    def run_seq(value, wait=True):
        # The sequencer runs, the PandA captures every point, and it stops
        if value == PandaBitMux.ONE:
            set_mock_value(seq.active, True)
            loop = asyncio.get_running_loop()
            loop.call_later(0.01, set_mock_value, panda.data.num_captured, num_points)
            loop.call_later(0.02, set_mock_value, seq.active, False)

    callback_on_mock_put(seq.enable, run_seq)

    @bpp.stage_decorator([panda, flyer])
    @bpp.run_decorator()
    def fly():
        yield from bps.prepare(flyer, info, wait=True)
        yield from bps.prepare(
            panda,
            TriggerInfo(
                number_of_events=num_points, trigger=DetectorTrigger.EXTERNAL_LEVEL
            ),
            wait=True,
        )
        yield from bps.declare_stream(panda, name="primary", collect=True)
        yield from bps.kickoff_all(panda, flyer, wait=True)
        yield from bps.collect_while_completing(
            flyers=[panda, flyer], dets=[panda], flush_period=0.01
        )

    return fly()


async def test_fly_scan_records_motor_pos_outs_in_panda_data_keys(
    RE, fly_panda: _HDFPandaWithInenc, xy_motors
):
    x, y = xy_motors
    spec = Fly(1.0 @ (Line(y, 1, 2, 3) * ~Line(x, 1, 5, 5)))
    logic = ScanSpecSeqTableFlyableLogic(
        fly_panda.seq[1],
        {
            x: PosOutScaleOffset.from_inenc(fly_panda, 1),
            y: PosOutScaleOffset.from_inenc(fly_panda, 2),
        },
    )
    docs = defaultdict(list)
    RE(
        _fly_with_seq_table(fly_panda, logic, ScanSpecInfo(spec=spec, deadtime=0.1)),
        lambda name, doc: docs[name].append(doc),
    )
    [descriptor] = docs["descriptor"]
    data_keys = descriptor["data_keys"]
    # Each scanned motor maps to the data key that captures its position, with
    # the scale and offset that convert its counts to motor units
    assert data_keys["SampleX"]["units"] == "mm"
    assert data_keys["SampleX"]["motor_pos_out"] == {
        "motor": "sample_stage-x",
        "pos_out": "INENC1.VAL",
        "scale": 0.02,
        "offset": 0.5,
        "units": "mm",
    }
    assert data_keys["SampleY"]["motor_pos_out"] == {
        "motor": "sample_stage-y",
        "pos_out": "INENC2.VAL",
        "scale": 0.2,
        "offset": -1.0,
        "units": "mm",
    }
    # The recorded motors are the axes of the serialized spec
    assert set(_serialized_axes(spec.serialize())) == {
        "sample_stage-x",
        "sample_stage-y",
    }
    assert [d["data_key"] for d in docs["stream_resource"]] == ["SampleX", "SampleY"]
    # The trigger is compared against the fast axis as before
    assert await fly_panda.seq[1].posa.get_value() == "INENC1.VAL"
    # Unstaging forgets them, so the next run records its own
    assert fly_panda.pos_out_captures == {}


async def test_fly_scan_without_dataset_name_does_not_record_motor(
    RE, fly_panda: _HDFPandaWithInenc, xy_motors, caplog
):
    x, _ = xy_motors
    set_mock_value(not_none(fly_panda.inenc[1].val_dataset), "")
    logic = ScanSpecSeqTableFlyableLogic(
        fly_panda.seq[1], {x: PosOutScaleOffset.from_inenc(fly_panda, 1)}
    )
    spec = Fly(1.0 @ Line(x, 1, 5, 5))
    docs = defaultdict(list)
    with caplog.at_level(logging.WARNING):
        RE(
            _fly_with_seq_table(
                fly_panda, logic, ScanSpecInfo(spec=spec, deadtime=0.1)
            ),
            lambda name, doc: docs[name].append(doc),
        )
    assert "INENC1.VAL has no dataset name" in caplog.text
    [descriptor] = docs["descriptor"]
    assert "motor_pos_out" not in descriptor["data_keys"]["SampleX"]
    assert "units" not in descriptor["data_keys"]["SampleX"]
