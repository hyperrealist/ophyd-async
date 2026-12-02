import asyncio
import logging
from collections.abc import MutableMapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from event_model import DataKey

from ophyd_async.core import (
    DetectorDataLogic,
    PathProvider,
    SignalR,
    StreamableDataProvider,
    StreamResourceDataProvider,
    StreamResourceInfo,
)

from ._block import DataBlock, PandaCaptureMode

logger = logging.getLogger("ophyd_async")


@dataclass(frozen=True)
class PosOutCapture:
    """Which motor a captured PandA position output measures, and how.

    Recorded by a fly logic that compares against the position output, and added
    to the `DataKey` of the dataset that captures it.
    """

    motor: str
    """Name of the motor the position output measures"""
    pos_out: str
    """PandA position bus field, e.g. `INENC1.VAL`"""
    scale: float
    """Motor units per encoder count, the `VAL_SCALE` of the field"""
    offset: float
    """Motor position at zero counts, the `VAL_OFFSET` of the field"""
    units: str = ""
    """Motor units, the `VAL_UNITS` of the field, blank if unknown"""


#: `PosOutCapture`s of the next fly scan, keyed by the dataset that captures them
PosOutCaptures = MutableMapping[str, PosOutCapture]


class _PandaStreamResourceDataProvider(StreamResourceDataProvider):
    def __init__(
        self,
        uri: str,
        resources: Sequence[StreamResourceInfo],
        mimetype: str,
        collections_written_signal: SignalR[int],
        pos_out_captures: PosOutCaptures,
    ) -> None:
        super().__init__(uri, resources, mimetype, collections_written_signal)
        self.pos_out_captures = pos_out_captures

    async def make_datakeys(self, collections_per_event: int) -> dict[str, DataKey]:
        describe = await super().make_datakeys(collections_per_event)
        for dataset_name, datakey in describe.items():
            if capture := self.pos_out_captures.get(dataset_name):
                if capture.units:
                    datakey["units"] = capture.units
                # DataKey allows extra keys, this one maps the dataset to its motor
                datakey["motor_pos_out"] = asdict(capture)  # type: ignore
        return describe


class PandaHDFDataLogic(DetectorDataLogic):
    def __init__(
        self,
        path_provider: PathProvider,
        data_block: DataBlock,
        pos_out_captures: PosOutCaptures | None = None,
    ):
        self.path_provider = path_provider
        self.data_block = data_block
        # Filled in by a fly logic, read when the DataKeys are made
        self.pos_out_captures: PosOutCaptures = (
            {} if pos_out_captures is None else pos_out_captures
        )

    async def prepare_unbounded(self, datakey_name: str) -> StreamableDataProvider:
        # Work out where to write
        path_info = self.path_provider(datakey_name)
        # Set create dir depth first to guarantee that callback when setting
        # directory path has correct value
        await self.data_block.create_directory.set(path_info.create_dir_depth)
        # Setup the HDF writer
        await asyncio.gather(
            self.data_block.flush_period.set(0),
            self.data_block.hdf_directory.set(str(path_info.directory_path)),
            self.data_block.hdf_file_name.set(
                f"{path_info.filename}.h5",
            ),
            self.data_block.capture_mode.set(PandaCaptureMode.FOREVER),
        )
        # Make sure that directory exists or has been created.
        if not await self.data_block.directory_exists.get_value() == 1:
            raise OSError(
                f"Directory {path_info.directory_path} does not exist or "
                "is not writable by the PandABlocks-ioc!"
            )
        # Start capturing
        await self.data_block.capture.set(True)
        # Load data from the datasets PV on the panda, update internal
        # representation of datasets that the panda will write.
        capture_table = await self.data_block.datasets.get_value()
        if len(capture_table) == 0:
            logger.warning(
                f"PandA {datakey_name} DATASETS table is empty! "
                "No stream resource docs will be generated. "
                "Make sure captured positions have their corresponding "
                "*:DATASET PV set to a scientifically relevant name."
            )
        resources = [
            StreamResourceInfo(
                data_key=dataset_name,
                shape=(),
                dtype_numpy=np.dtype(np.float64).str,
                # TODO: Update chunk size to read signal once available in IOC
                # Currently PandA IOC sets chunk size to 1024 points per chunk
                chunk_shape=(1024,),
                parameters={"dataset": f"/{dataset_name}"},
            )
            for dataset_name in capture_table.name
        ]
        return _PandaStreamResourceDataProvider(
            uri=f"{path_info.directory_uri}{path_info.filename}.h5",
            resources=resources,
            mimetype="application/x-hdf5",
            collections_written_signal=self.data_block.num_captured,
            pos_out_captures=self.pos_out_captures,
        )

    async def stop(self) -> None:
        # The next run records its own
        self.pos_out_captures.clear()
        await self.data_block.capture.set(False)
