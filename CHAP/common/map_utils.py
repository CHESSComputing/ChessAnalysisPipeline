#!/usr/bin/env python
#-*- coding: utf-8 -*-
"""Common map data model functions and classes."""

# System modules
import os
from typing import (
    Annotated,
    Literal,
    Optional,
    Union,
)

# Third party modules
from annotated_types import MinLen
from pydantic import (
    Field,
    FilePath,
    conint,
    conlist,
    constr,
    field_validator,
    model_validator,
)
from pyspec.file.spec import FileSpec

# Local modules
from CHAP.common.models.common import IndexSliceConfig
from CHAP.common.models.map import (
    DetectorConfig,
    MapConfig,
)
from CHAP.processor import Processor

def get_axes(nxdata, skip_axes=None):
    """Get the axes of a NeXus style
    `NXdata <https://manual.nexusformat.org/classes/base_classes/NXdata.html#index-0>`__
    object.

    :param nxdata: Input data.
    :type nxdata: nexusformat.nexus.NXdata
    :param skip_axes: Axes to skip.
    :type skip_axes: list[str], optional
    :return: The axes of the NXdata object excluding those in the
        optional `skip_axes` parameter.
    :rtype: list[str]
    """
    if skip_axes is None:
        skip_axes = []
    if 'unstructured_axes' in nxdata.attrs:
        axes = nxdata.attrs['unstructured_axes']
    elif 'axes' in nxdata.attrs:
        axes = nxdata.attrs['axes']
    else:
        return []
    if isinstance(axes, str):
        axes = [axes]
    return [str(a) for a in axes if a not in skip_axes]


class MapSliceProcessor(Processor):
    """Proccessor for getting partial map data for filling in a NeXus
    structure created by :class:`~CHAP.common.processor.MapProcessor`
    with `fill_data=False`. Good for parallelizing workflows across
    multiple pipelines or processing data live when a scan is still
    incomplete. Returned data is suitable for writing to an existing
    map structure with :class:`~CHAP.common.writer.NexusValuesWriter`
    or :class:`~CHAP.common.writer.ZarrValuesWriter`.

    :ivar map_config: Map configuration.
    :vartype map_config: MapConfig
    :ivar detector_config: Detector configurations.
    :vartype detector_config: CHAP.common.models.map.DetectorConfig
    :ivar spec_file: SPEC file containing scan from which to read a
        slice of raw data.
    :vartype spec_file: str
    :ivar scan_numbers: Scan numbers from which to read slices of raw
        data.
    :vartype scan_numbers: int or list[int] or str
    :ivar idx_slice: Parameters for the slice of each scan to process
        Defaults to `IndexSliceConfig()`.
    :vartype idx_slice: CHAP.common.models.common.IndexSliceConfig,
        optional
    """

    pipeline_fields: dict = Field(
        default={
            'map_config': 'common.models.map.MapConfig',
            'detector_config': 'common.models.map.DetectorConfig'
        },
        init_var=True)
    map_config: MapConfig
    detector_config: DetectorConfig
    spec_file: FilePath
    scan_numbers: Union[
        constr(min_length=1), conlist(item_type=conint(gt=0))]
    idx_slice: Optional[IndexSliceConfig] = IndexSliceConfig()

    @model_validator(mode='before')
    @classmethod
    def validate_mapsliceprocessor_before(cls, data):
        """Allow using `scan_number` instead of `scan_numbers` to be
        backward compatible.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if 'scan_number' in data:
            if 'scan_numbers' in data:
                raise ValueError(
                    'Specifying both scan_number and scan_numbers not allowed')
            data['scan_numbers'] = data['scan_number']
        return data

    @field_validator('spec_file')
    @classmethod
    def validate_spec_file(cls, spec_file):
        """Validate the specified SPEC file.

        :param spec_file: Path to the SPEC file.
        :type spec_file: str
        :raises ValueError: If the SPEC file is invalid.
        :return: Validated absolute path to the SPEC file.
        :rtype: str
        """
        spec_file = os.path.abspath(spec_file)
        try:
            spec_file = os.path.abspath(spec_file)
            FileSpec(spec_file)
        except Exception as exc:
            raise ValueError(f'Invalid SPEC file {spec_file}') from exc
        return spec_file

    @field_validator('scan_numbers', mode='before')
    @classmethod
    def validate_scan_numbers(cls, scan_numbers, info):
        """Validate the specified list of scan numbers.

        :param scan_numbers: Scan numbers.
        :type scan_numbers: int or list[int] or str
        :param info: Model parameter validation information.
        :type info: pydantic.ValidationInfo
        :raises ValueError: If a specified scan number is not found in
            the SPEC file.
        :return: Validated scan numbers.
        :rtype: list[int]
        """
        if isinstance(scan_numbers, int):
            scan_numbers = [scan_numbers]
        elif isinstance(scan_numbers, str):
            # Local modules
            from CHAP.utils.general import string_to_list

            scan_numbers = string_to_list(scan_numbers)

        spec_file = info.data.get('spec_file')
        if spec_file is not None:
            spec_scans = FileSpec(spec_file)
            for scan_number in scan_numbers:
                scan = spec_scans.get_scan_by_number(scan_number)
                if scan is None:
                    raise ValueError(
                        f'No scan number {scan_number} in {spec_file}')
        return scan_numbers

    def process(self, data):

        """Aggregate partial spec and detector data from one or more
        scans in a map, returning results in a format suitable for
        writing to the full map container with
        :class:`~CHAP.common.writer.NexusValuesWriter` or
        :class:`~CHAP.common.writer.ZarrValuesWriter`.

        When all scans are adjacent in the map and `idx_slice` covers
        each scan in full, data_points entries for the same path are
        consolidated into a single array + slice, avoiding redundant
        write calls.

        :param data: Result of `Reader.read` where at least one item
            has the value `'common.models.map.MapConfig'` for the
            `'schema'` key.
        :type data: list[PipelineData]
        :return: Slice of map data, ready to be written to a map
             container.
        :rtype: list[dict[str, Any]]
        """
        # System modules
        import os

        # Third party modules
        import numpy as np

        # Local modules
        from CHAP.common.models.map import SpecScans

        scans_obj = SpecScans(
            spec_file=self.spec_file, scan_numbers=self.scan_numbers)
        self_spec_file_abs = os.path.abspath(str(self.spec_file))

        if self.map_config.experiment_type == 'EDD':
            def get_detector_data(scan, detector, index):
                return scan.get_detector_data(detector.get_id(), index)[0][0]
        else:
            def get_detector_data(scan, detector, index):
                return scan.get_detector_data(detector.get_id(), index)

        # Build flat ordered list of (abs_spec_file, scan_number) for
        # all scans in the map to determine each scan's map position
        map_scan_order = []
        for spec_scans_item in self.map_config.spec_scans:
            sf_abs = os.path.abspath(str(spec_scans_item.spec_file))
            for sn in spec_scans_item.scan_numbers:
                map_scan_order.append((sf_abs, sn))
        scan_positions = {}
        for sn in self.scan_numbers:
            for pos, (sf, n) in enumerate(map_scan_order):
                if sf == self_spec_file_abs and n == sn:
                    scan_positions[sn] = pos
                    break

        # Process scans in map order
        sorted_scan_numbers = sorted(
            self.scan_numbers, key=lambda sn: scan_positions[sn])

        slice_start = self.idx_slice._slice.start
        slice_step = self.idx_slice._slice.step

        # Collect per-scan metadata; assumes uniform npts across scans
        # for index_offset calculation (index_offset = map_pos * npts)
        per_scan = []
        for sn in sorted_scan_numbers:
            scan = scans_obj.get_scanparser(sn)
            npts_scan = int(scan.spec_scan_npts)
            index_offset = scan_positions[sn] * npts_scan
            # Cap stop at npts_scan so map_indices and data stay in sync
            slice_stop = min(self.idx_slice._slice.stop, npts_scan) \
                if self.idx_slice._slice.stop > 0 else npts_scan
            scan_indices = range(npts_scan)[
                slice(slice_start, slice_stop, slice_step)]
            map_indices = slice(
                slice_start + index_offset,
                slice_stop + index_offset,
                slice_step,
            )
            per_scan.append({
                'sn': sn, 'scan': scan, 'npts_scan': npts_scan,
                'index_offset': index_offset,
                'scan_indices': scan_indices,
                'map_indices': map_indices,
                'full': (slice_start == 0
                         and slice_step == 1
                         and slice_stop == npts_scan),
            })

        # Consolidate into single data_points entries when all scans
        # are adjacent in the map and idx_slice covers each scan fully
        sorted_positions = [scan_positions[sn] for sn in sorted_scan_numbers]
        scans_are_adjacent = all(
            sorted_positions[i + 1] == sorted_positions[i] + 1
            for i in range(len(sorted_positions) - 1)
        )
        can_consolidate = (
            len(per_scan) > 1
            and scans_are_adjacent
            and all(ps['full'] for ps in per_scan)
        )

        if can_consolidate:
            first, last = per_scan[0], per_scan[-1]
            merged_idx = slice(
                first['index_offset'],
                last['index_offset'] + last['npts_scan'],
                1,
            )
            data_points = [{
                'path': (f'{self.map_config.title}'
                         f'/independent_dimensions/index'),
                'data': np.arange(
                    first['index_offset'],
                    last['index_offset'] + last['npts_scan'],
                ),
                'idx': merged_idx,
            }]
            for s_d in self.map_config.all_scalar_data:
                data_points.append({
                    'path': (f'{self.map_config.title}'
                             f'/scalar_data/{s_d.label}'),
                    'data': np.concatenate([
                        np.asarray([
                            s_d.get_value(
                                scans_obj, ps['sn'], i,
                                scalar_data=self.map_config.scalar_data)
                            for i in ps['scan_indices']
                        ])
                        for ps in per_scan
                    ]),
                    'idx': merged_idx,
                })
            for dim in self.map_config.independent_dimensions:
                data_points.append({
                    'path': (f'{self.map_config.title}'
                             f'/independent_dimensions/{dim.label}'),
                    'data': np.concatenate([
                        np.asarray([
                            dim.get_value(
                                scans_obj, ps['sn'], i,
                                scalar_data=self.map_config.scalar_data)
                            for i in ps['scan_indices']
                        ])
                        for ps in per_scan
                    ]),
                    'idx': merged_idx,
                })
            for det in self.detector_config.detectors:
                data_points.append({
                    'path': (f'{self.map_config.title}'
                             f'/data/{det.get_id()}'),
                    'data': np.concatenate([
                        np.asarray([
                            get_detector_data(ps['scan'], det, i)
                            for i in ps['scan_indices']
                        ])
                        for ps in per_scan
                    ]),
                    'idx': merged_idx,
                })
        else:
            data_points = []
            for ps in per_scan:
                data_points.append({
                    'path': (f'{self.map_config.title}'
                             f'/independent_dimensions/index'),
                    'data': np.asarray(
                        [ps['index_offset'] + i for i in ps['scan_indices']]
                    ),
                    'idx': ps['map_indices'],
                })
                data_points.extend([{
                    'path': (f'{self.map_config.title}'
                             f'/scalar_data/{s_d.label}'),
                    'data': np.asarray([
                        s_d.get_value(
                            scans_obj, ps['sn'], i,
                            scalar_data=self.map_config.scalar_data)
                        for i in ps['scan_indices']
                    ]),
                    'idx': ps['map_indices'],
                } for s_d in self.map_config.all_scalar_data])
                data_points.extend([{
                    'path': (f'{self.map_config.title}'
                             f'/independent_dimensions/{dim.label}'),
                    'data': np.asarray([
                        dim.get_value(
                            scans_obj, ps['sn'], i,
                            scalar_data=self.map_config.scalar_data)
                        for i in ps['scan_indices']
                    ]),
                    'idx': ps['map_indices'],
                } for dim in self.map_config.independent_dimensions])
                data_points.extend([{
                    'path': (f'{self.map_config.title}'
                             f'/data/{det.get_id()}'),
                    'data': np.asarray([
                        get_detector_data(ps['scan'], det, i)
                        for i in ps['scan_indices']
                    ]),
                    'idx': ps['map_indices'],
                } for det in self.detector_config.detectors])
        return data_points


class SetupMapProcessor(Processor):
    """Processor to create an output container for raw data described by
    a :class:`~CHAP.common.models.map.MapConfig`, organized as a
    hierarchical tree structure.

    :ivar map_config: Map configuration.
    :vartype map_config: MapConfig
    :ivar detector_config: Detector configurations.
    :vartype detector_config: :class:`~CHAP.common.models.map.DetectorConfig`
    :ivar dataset_shape: Shape of the completed dataset that will be
        processed later on (shape of the measurement itself, *not*
        including the dimensions of any signals collected at each point
        in that measurement). Defaults to ``[0]``.
    :vartype dataset_shape: list[int], optional
    :ivar dataset_maxshape: Maximum shape of the dataset along each
        dimension.  Use ``None`` for a given axis to leave it
        unlimited (resizable).  Defaults to ``None``.
    :vartype dataset_maxshape: tuple[int or None, ...], optional
    :ivar dataset_chunks: Extent of chunks along each dimension of the
        completed dataset / measurement. Choose this according to how
        you will process your data -- for example, if your
        ``dataset_shape`` is ``[m, n]``, and you are planning to
        process each of the ``m`` rows as chunks, ``dataset_chunks``
        should be ``[1, n]``; if you plan to process each of the ``n``
        columns as chunks, ``dataset_chunks`` should be ``[m, 1]``.
        Defaults to ``"auto"``.
    :vartype dataset_chunks: list[int] or Literal["auto"], optional
    :ivar return_type: Format of the output container.  ``"zarr"``
        writes a ``.zarr`` store; ``"nxs"`` writes a NeXus file.
        Defaults to ``"zarr"``.
    :vartype return_type: Literal["zarr", "nxs"], optional
    """

    pipeline_fields: dict = Field(
        default={
            'map_config': 'common.models.map.MapConfig',
            'detector_config': 'common.models.map.DetectorConfig'
        },
        init_var=True)
    map_config: MapConfig
    detector_config: DetectorConfig
    dataset_shape: Optional[
        Annotated[tuple[conint(ge=0), ...], MinLen(1)]] = [0]
    dataset_maxshape: Optional[
        Annotated[tuple[Optional[conint(ge=0)], ...], MinLen(1)]] = (None)
    dataset_chunks: Optional[
        Union[
            Literal['auto'],
            Annotated[tuple[conint(gt=0), ...], MinLen(1)],
        ]] = 'auto'
    return_type: Optional[Literal['zarr', 'nxs']] = 'zarr'

    def process(self, data):
        """Create and return an output container for the map described
        by this processor's configuration.

        Builds the hierarchical tree for the
        :class:`~CHAP.common.models.map.MapConfig` and writes it to
        either a ``.zarr`` store or a NeXus file depending on
        :attr:`return_type`.

        :param data: Unused; present for pipeline interface
            compatibility.
        :returns: The newly created output container.
        :rtype: zarr.Group or nexusformat.nexus.NXentry
        """
        from CHAP.saxswaxs.utils import (
            dict_to_zarr, dict_to_nexus
        )
        func = dict_to_zarr if self.return_type == 'zarr' else dict_to_nexus
        r = func(
            self.map_config.tree(
                self.dataset_shape, self.dataset_maxshape, self.dataset_chunks,
                nxlinks=None,
                detector_config=self.detector_config
            ),
            logger=self.logger,
        )
        return r


class SpecScanToMapConfigProcessor(Processor):
    """Processor to get the
    :class:`~CHAP.common.models.map.MapConfig` dictionary
    configuration representation of a single CHESS SPEC scan.

    :ivar spec_file: Path to the SPEC file.
    :vartype spec_file: pydantic.FilePath
    :ivar scan_number: Scan number within the SPEC file.
    :vartype scan_number: int
    :ivar station: Name of the station at which the data was collected.
    :vartype station: Literal["id1a3", "id3a", "id3b", "id4b"]
    :ivar experiment: Experiment type.
    :vartype experiment: Literal[
        'EDD', 'GIWAXS', 'HDRM', 'SAXSWAXS', 'TOMO', 'XRF']
    :ivar dwell_time_actual_counter_name: Name of the counter used to
        record the actual dwell time at time of data collection.
    :vartype dwell_time_actual_counter_name: str
    :ivar presample_intensity_counter_name: Name of the counter used to
        record the incident beam intensity at time of data collection.
    :vartype presample_intensity_counter_name: str
    :ivar postsample_intensity_counter_name: Name of the counter used to
        record the post-sample beam intensity at time of data collection.
        Defaults to ``None``.
    :vartype postsample_intensity_counter_name: str, optional
    :ivar validate_data_present: Whether to include a
        ``validate_data_present`` key in the output map configuration.
        Defaults to ``True``.
    :vartype validate_data_present: bool
    """

    spec_file: FilePath
    scan_number: int
    station: str
    experiment: str
    dwell_time_actual_counter_name: str
    presample_intensity_counter_name: str
    postsample_intensity_counter_name: Optional[str] = None
    validate_data_present: bool = True

    def process(self, data):
        """Return a dictionary representing a valid
        :class:`~CHAP.common.models.map.MapConfig` object that
        contains only the single given scan.

        :param data: Unused; present for pipeline interface compatibility.
        :returns: Single-scan map configuration.
        :rtype: dict
        """
        # System modules
        import os

        # Local modules
        from chess_scanparsers import choose_scanparser

        SP = choose_scanparser(self.station, self.experiment)
        sp = SP(str(self.spec_file), self.scan_number)

        def get_independent_dimensions(_scanparser):
            """Return a value for the `independent_dimensions` field of
            a :class:`~CHAP.common.models.map.MapConfig` object
            containing just one SPEC scan -- the one represented by the
            given `_scanparser`.

            :param _scanparser: The instance of
                `ScanParser <https://github.com/CHESSComputing/chess-scanparsers?tab=readme-ov-file>`__
                to get `independent_dimensions` for.
            :type _scanparser: chess_scanparsers.ScanParser
            :returns: Value to use for the `independent_dimensions`
                field in the
                :class:`~CHAP.common.models.map.MapConfig` object
                associated with this scan.
            :rtype: list[dict[str, str]]
            """
            # System modules
            import re

            match = re.match(r'a(\d+)scan', _scanparser.spec_macro)
            if match:
                # Use only the first motor as the independent dim. All
                # others, even though they are also scanned, are scalar
                # data
                return (
                    [{'label': _scanparser.spec_scan_motor_mnes[0],
                      'units': 'unknown',
                      'data_type': 'spec_motor',
                      'name': _scanparser.spec_scan_motor_mnes[0]}],
                    [{'label': mne,
                      'units': 'unknown units',
                      'data_type': 'spec_motor',
                      'name': mne}
                     for mne in _scanparser.spec_scan_motor_mnes[1:]]
                )
            if _scanparser.spec_macro in ('tseries', 'loopscan'):
                return (
                    [
                        {
                            'label': 'Epoch',
                            'units': 'seconds',
                            'data_type': 'expression',
                            'name': 'Start_Epoch + Delta_Epoch',
                        },
                    ],
                    [
                        {
                            'label': 'Delta_Epoch',
                            'units': 'seconds',
                            'data_type': 'scan_column',
                            'name': 'Epoch',
                        },
                        {
                            'label': 'Start_Epoch',
                            'units': 'seconds',
                            'data_type': 'spec_epoch',
                            'name': 'Start_Epoch',
                        },
                    ]
                )
            if _scanparser.spec_macro == 'flyscan' and \
                 not len(_scanparser.spec_args) == 5:
                return (
                    [{'label': 'Time',
                      'units': 'seconds',
                      'data_type': 'scan_column',
                      'name': 'Time'}],
                    [])
            return (
                [{'label': mne,
                  'units': 'unknown units',
                  'data_type': 'scan_column',
                  'ndigits': 4,
                  'name': list(_scanparser.spec_scan_data.keys())[i]}
                 for i, mne in enumerate(
                         _scanparser.spec_scan_motor_mnes)],
                []
            )

        normalized_spec_file = os.path.realpath(self.spec_file).replace(
            '/daq/', '/raw/')
        independent_dimensions, scalar_data = get_independent_dimensions(sp)
        mapconfig_dict = {
            'validate_data_present': self.validate_data_present,
            'title': sp.scan_title,
            'station': self.station,
            'experiment_type': self.experiment.upper(),
            'sample': {
                'name': sp.scan_name
            },
            'spec_scans': [
                {
                    'spec_file': normalized_spec_file,
                    'scan_numbers': [self.scan_number]
                }
            ],
            'independent_dimensions': independent_dimensions,
            'dwell_time_actual': {
                'data_type': 'scan_column',
                'name': self.dwell_time_actual_counter_name},
            'presample_intensity': {
                'data_type': 'scan_column',
                'name': self.presample_intensity_counter_name},
            'scalar_data': scalar_data,
        }
        if self.postsample_intensity_counter_name:
            mapconfig_dict['postsample_intensity'] = {
                'data_type': 'scan_column',
                'name': self.postsample_intensity_counter_name,
            }
        return mapconfig_dict
