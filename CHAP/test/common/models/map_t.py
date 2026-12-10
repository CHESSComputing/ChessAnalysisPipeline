#!/usr/bin/env python
"""
File       : common/models/map_t.py
Description: Unit tests for common/models/map.py code
"""

# System modules
import os
import unittest

# Third party modules
import numpy as np
from pydantic import ValidationError

# Local modules
from CHAP.common.models.map import (
    CHAPSlice,
    CorrectionsData,
    Detector,
    DetectorConfig,
    MapConfig,
    PointByPointScanData,
    Sample,
    SpecScans,
    get_scan_start_time,
    get_scanparser,
    get_smb_par_value,
    get_spec_counter_value,
    get_spec_epoch,
    get_spec_motor_value,
    import_scanparser,
)

test_data_dir = os.path.abspath(os.path.join(
    os.path.dirname(  # test/
        os.path.dirname(  # test/common/
            os.path.dirname(__file__)  # test/common/models/
        )
    ),
    'data', 'common'
))
SPEC_FILE = os.path.join(test_data_dir, 'test_scan.spec')
PAR_FILE  = os.path.join(test_data_dir, 'test_par.par')


# ---------------------------------------------------------------------------
# CHAPSlice
# ---------------------------------------------------------------------------

class CHAPSliceTest(unittest.TestCase):
    """Unit tests for CHAP.common.models.map.CHAPSlice"""

    # (kwargs, expected_tolist) — shared by testTolist and testToslice
    cases = [
        ({},                                  [0, None, 1]),
        ({'start': 2, 'end': 10, 'step': 2}, [2, 10, 2]),
        ({'start': 0, 'end': 5},              [0, 5, 1]),
        ({'end': 20},                         [0, 20, 1]),
    ]

    def testTolist(self):
        """Table-driven test for CHAPSlice.tolist"""
        for kwargs, expected in self.cases:
            with self.subTest(kwargs=kwargs):
                self.assertEqual(CHAPSlice(**kwargs).tolist(), expected)

    def testToslice(self):
        """Table-driven test for CHAPSlice.toslice"""
        for kwargs, _ in self.cases:
            with self.subTest(kwargs=kwargs):
                s = CHAPSlice(**kwargs)
                self.assertEqual(
                    s.toslice(), slice(s.start, s.end, s.step))


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class DetectorTest(unittest.TestCase):
    """Unit tests for CHAP.common.models.map.Detector"""

    id_coercion_cases = [
        # (input_id, expected_string)
        (0,       '0'),
        (5,       '5'),
        ('det',   'det'),
        ('saxs',  'saxs'),
    ]

    def testIdCoercion(self):
        """Integer IDs are coerced to strings by validate_id"""
        for input_id, expected in self.id_coercion_cases:
            with self.subTest(input_id=input_id):
                d = Detector(id=input_id)
                self.assertEqual(d.get_id(), expected)

    shape_coercion_cases = [
        # (input_shape, expected_shape)
        (None,        None),
        (4,           (4,)),
        ((512, 512),  (512, 512)),
        ((100,),      (100,)),
    ]

    def testShapeCoercion(self):
        """Integer shapes are coerced to 1-tuples by validate_shape"""
        for input_shape, expected in self.shape_coercion_cases:
            with self.subTest(input_shape=input_shape):
                d = Detector(id='det', shape=input_shape)
                self.assertEqual(d.shape, expected)

    def testAttrsNameIntCoercedToString(self):
        """An integer attrs['name'] is coerced to str by
        validate_detector_after"""
        d = Detector(id='det', attrs={'name': 1})
        self.assertIsInstance(d.attrs['name'], str)
        self.assertEqual(d.attrs['name'], '1')

    def testAttrsNameInvalidRaisesValidationError(self):
        """A non-int, non-str attrs['name'] raises ValidationError via
        validate_detector_after"""
        with self.assertRaises(ValidationError):
            Detector(id='det', attrs={'name': []})

    tree_cases = [
        # (dataset_shape, dataset_maxshape, dataset_chunks, detector_kwargs)
        ((10,),   (None,),      [10],   {'id': 'det', 'shape': (512, 512)}),
        ((3, 4),  (None, None), [3, 4], {'id': 'saxs', 'shape': (100,)}),
    ]

    def testTree(self):
        """tree() output has the correct keys and combined shapes"""
        for ds, dm, dc, kwargs in self.tree_cases:
            with self.subTest(kwargs=kwargs):
                d = Detector(**kwargs)
                result = d.tree(ds, dm, dc)
                self.assertIn('attributes', result)
                self.assertEqual(
                    result['attributes']['NX_class'], 'NXfield')
                self.assertEqual(result['shape'],    (*ds, *d.shape))
                self.assertEqual(result['maxshape'], (*dm, *d.shape))
                self.assertIn('dtype',      result)
                self.assertIn('fill_value', result)

    def testTreeNoneShapeRaisesValueError(self):
        """tree() raises ValueError when shape is None"""
        d = Detector(id='det')
        with self.assertRaises(ValueError):
            d.tree((10,), (None,), [10])


# ---------------------------------------------------------------------------
# DetectorConfig
# ---------------------------------------------------------------------------

class DetectorConfigTest(unittest.TestCase):
    """Unit tests for CHAP.common.models.map.DetectorConfig"""

    def _make_config(self, roi):
        return DetectorConfig(detectors=[{'id': 'det'}], roi=roi)

    tolist_cases = [
        # (roi, expected_tolist)
        (
            [{'start': 0,  'end': 100, 'step': 1},
             {'start': 10, 'end': 200, 'step': 2}],
            [[0, 100, 1], [10, 200, 2]],
        ),
        (
            [None, None],
            [[0, None, 1], [0, None, 1]],
        ),
    ]

    def testTolist(self):
        """Table-driven test for DetectorConfig.tolist"""
        for roi, expected in self.tolist_cases:
            with self.subTest(roi=roi):
                self.assertEqual(self._make_config(roi).tolist(), expected)

    def testRoitoslice(self):
        """roitoslice returns the ROI as a pair of slice objects"""
        roi = [{'start': 2, 'end': 50, 'step': 3},
               {'start': 0, 'end': 10, 'step': 1}]
        result = self._make_config(roi).roitoslice()
        self.assertEqual(result[0], slice(2, 50, 3))
        self.assertEqual(result[1], slice(0, 10, 1))


# ---------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------

class SampleTest(unittest.TestCase):
    """Unit tests for CHAP.common.models.map.Sample"""

    def testTree(self):
        """tree() returns NXsample group with a description NXfield child"""
        s = Sample(name='test_sample', description='A test sample')
        result = s.tree()
        self.assertEqual(result['attributes']['NX_class'], 'NXsample')
        self.assertIn('description', result['children'])
        self.assertEqual(
            result['children']['description']['data'], 'A test sample'
        )

    def testTreeDefaultDescription(self):
        """tree() with no description produces an empty description field"""
        s = Sample(name='test_sample')
        result = s.tree()
        self.assertEqual(result['children']['description']['data'], '')


# ---------------------------------------------------------------------------
# PointByPointScanData (no SPEC file needed)
# ---------------------------------------------------------------------------

class PointByPointScanDataTest(unittest.TestCase):
    """Unit tests for CHAP.common.models.map.PointByPointScanData
    that do not require a SPEC file.
    """

    def testReservedLabelRaisesValidationError(self):
        """validate_label rejects each reserved label on the base class"""
        for label in CorrectionsData.reserved_labels():
            with self.subTest(label=label):
                with self.assertRaises(ValidationError):
                    PointByPointScanData(
                        label=label, units='mm',
                        data_type='scan_column', name='n'
                    )

    def testValidateForScalarDataValid(self):
        """validate_for_scalar_data passes when all expression variables
        are present in scalar_data"""
        expr = PointByPointScanData(
            label='result', units='mm',
            data_type='expression', name='x_val + y_val'
        )
        x = PointByPointScanData(
            label='x_val', units='mm',
            data_type='scan_column', name='x')
        y = PointByPointScanData(
            label='y_val', units='mm',
            data_type='scan_column', name='y')
        expr.validate_for_scalar_data([x, y])  # should not raise

    def testValidateForScalarDataMissingLabelRaisesValueError(self):
        """validate_for_scalar_data raises ValueError when an expression
        variable is not in scalar_data"""
        expr = PointByPointScanData(
            label='result', units='mm',
            data_type='expression', name='x_val + missing'
        )
        x = PointByPointScanData(
            label='x_val', units='mm',
            data_type='scan_column', name='x')
        with self.assertRaises(ValueError):
            expr.validate_for_scalar_data([x])

    def testTree(self):
        """tree() returns the expected NXfield dict structure"""
        pbpsd = PointByPointScanData(
            label='my_label', units='mm',
            data_type='scan_column', name='col'
        )
        result = pbpsd.tree((10,), (None,), [10])
        self.assertEqual(result['attributes']['NX_class'], 'NXfield')
        self.assertIn('long_name', result['attributes'])
        self.assertIn('my_label', result['attributes']['long_name'])
        self.assertIn('mm',       result['attributes']['long_name'])
        self.assertEqual(result['shape'],    (10,))
        self.assertEqual(result['maxshape'], (None,))
        self.assertIn('dtype',      result)
        self.assertIn('fill_value', result)


# ---------------------------------------------------------------------------
# SpecScans  (requires SPEC fixture file)
# ---------------------------------------------------------------------------

class SpecScansTest(unittest.TestCase):
    """Unit tests for CHAP.common.models.map.SpecScans"""

    @classmethod
    def setUpClass(cls):
        import_scanparser('id3b', 'SAXSWAXS')

    scan_number_coercion_cases = [
        # (input, expected_list)
        (1,     [1]),
        (2,     [2]),
        ([1],   [1]),
        ([1,2], [1, 2]),
        ('1',   [1]),
        ('1-2', [1, 2]),
    ]

    def testScanNumberCoercion(self):
        """validate_scan_numbers accepts int, list, and string inputs"""
        for input_val, expected in self.scan_number_coercion_cases:
            with self.subTest(input_val=input_val):
                ss = SpecScans(
                    spec_file=SPEC_FILE, scan_numbers=input_val)
                self.assertEqual(ss.scan_numbers, expected)

    def testMissingScanNumberRaisesValidationError(self):
        """validate_scan_numbers raises ValidationError when a scan
        number is not found in the SPEC file"""
        with self.assertRaises(ValidationError):
            SpecScans(spec_file=SPEC_FILE, scan_numbers=[999])

    tree_cases = [
        [1],
        [2],
        [1, 2],
    ]

    def testTree(self):
        """tree() returns NXfield dict with spec_file attr and scan data"""
        for scan_numbers in self.tree_cases:
            with self.subTest(scan_numbers=scan_numbers):
                ss = SpecScans(
                    spec_file=SPEC_FILE, scan_numbers=scan_numbers)
                result = ss.tree()
                self.assertEqual(
                    result['attributes']['NX_class'], 'NXfield')
                self.assertEqual(
                    result['attributes']['spec_file'],
                    os.path.abspath(SPEC_FILE),
                )
                np.testing.assert_array_equal(
                    result['data'],
                    np.array(scan_numbers, dtype='uint16'),
                )


# ---------------------------------------------------------------------------
# PointByPointScanData.get_value  (requires SPEC fixture file)
#
# Module-level PointByPointScanData instances shared across test rows, and
# the list of all valid (station, experiment_type) combinations.
# ---------------------------------------------------------------------------

_det_col = PointByPointScanData(
    label='det', units='counts', data_type='scan_column', name='det',
)
_clock_col = PointByPointScanData(
    label='clock', units='s', data_type='scan_column', name='clock',
)
_samx_motor = PointByPointScanData(
    label='motor', units='mm', data_type='spec_motor', name='samx',
)
_samx_abs = PointByPointScanData(
    label='motor', units='mm',
    data_type='spec_motor_absolute', name='samx',
)
_samx_stat = PointByPointScanData(
    label='motor', units='mm',
    data_type='spec_motor_static', name='samx',
)
_samy_pos = PointByPointScanData(
    label='pos', units='mm', data_type='spec_motor', name='samy',
)
_scan_no = PointByPointScanData(
    label='sn', units='unitless', data_type='scan_number', name='sn',
)
_step_idx = PointByPointScanData(
    label='si', units='unitless', data_type='scan_step_index', name='si',
)
_epoch = PointByPointScanData(
    label='epoch', units='s', data_type='spec_epoch', name='epoch',
)
_start_time = PointByPointScanData(
    label='t0', units='s', data_type='scan_start_time', name='t0',
)
_expr_sum = PointByPointScanData(
    label='result', units='au',
    data_type='expression', name='det + clock',
)
# scalar_data list used in expression test rows
_expr_scalar_data = [_det_col, _clock_col]

# smb_par instances — column names come from test_par.json
_labx_par = PointByPointScanData(
    label='labx', units='mm', data_type='smb_par', name='labx',
)
_laby_par = PointByPointScanData(
    label='laby', units='mm', data_type='smb_par', name='laby',
)

# All valid (station, experiment_type, par_file) combinations.
# par_file is the SMB-style par file fixture for stations that support
# smb_par (id1a3, id3a); None for all other stations.
#
# EDD, TOMO, and XRF parsers require additional idiosyncratic data files
# (detector frames, .mca files, etc.) that are not present in the minimal
# test fixture.  Those combinations are commented out until dedicated
# fixtures are added.
_COMBOS = [
    ('id3b',  'SAXSWAXS', None),
    ('id3b',  'GIWAXS',   None),
    # ('id3b', 'TOMO',     None),     # TODO: requires CT detector frames
    # ('id3b', 'XRF',      None),     # TODO: requires XRF detector data
    # ('id1a3', 'EDD',     PAR_FILE), # TODO: requires .mca detector files
    ('id1a3', 'SAXSWAXS', PAR_FILE),
    # ('id1a3', 'TOMO',    PAR_FILE), # TODO: requires TOMO detector frames
    # ('id3a',  'EDD',     PAR_FILE), # TODO: requires .mca detector files
    # ('id3a',  'TOMO',    PAR_FILE), # TODO: requires TOMO detector frames
    ('id4b',  'HDRM',     None),
]


class PointByPointScanDataGetValueTest(unittest.TestCase):
    """Tests for PointByPointScanData.get_value requiring a SPEC file.

    get_value_cases covers every valid (station, experiment_type)
    combination and every applicable data_type. Each row:
        (station, experiment_type, par_file, data_source, scan_number,
         step_index, scalar_data, expected)
    par_file is the SMB-style par file for the combo (None when the
    station does not support smb_par).  expected=None means the test
    only verifies the call succeeds and returns a non-None value (used
    where the result is parser- or locale-dependent).

    Note: detector_log_timestamps (id3b only) is not covered here;
    it requires detector log files which are not included in the
    current test fixtures.
    """

    @classmethod
    def setUpClass(cls):
        import_scanparser('id3b', 'SAXSWAXS')
        cls.spec_scans_by_par = {
            None:     SpecScans(spec_file=SPEC_FILE, scan_numbers=[1, 2]),
            PAR_FILE: SpecScans(
                spec_file=SPEC_FILE, scan_numbers=[1, 2],
                par_file=PAR_FILE),
        }

    get_value_cases = (
        # --- scan_column ---
        # Values come directly from SPEC #L data lines; parser-independent.
        [(st, ex, pf, _det_col, 1,  0, None, [10.0])
         for st, ex, pf in _COMBOS] +
        [(st, ex, pf, _det_col, 1, -1, None, [10.0, 20.0])
         for st, ex, pf in _COMBOS] +

        # --- scan_number ---
        # Returned directly from the scan_number argument; parser-independent.
        [(st, ex, pf, _scan_no, 1,  0, None, [1])
         for st, ex, pf in _COMBOS] +
        [(st, ex, pf, _scan_no, 1, -1, None, [1, 1])
         for st, ex, pf in _COMBOS] +

        # --- scan_step_index ---
        [(st, ex, pf, _step_idx, 1,  0, None, [0])
         for st, ex, pf in _COMBOS] +
        [(st, ex, pf, _step_idx, 1, -1, None, [0, 1])
         for st, ex, pf in _COMBOS] +

        # --- spec_epoch ---
        # Value comes from SPEC #E header; parser-independent.
        [(st, ex, pf, _epoch, 1, 0, None, [1700000000])
         for st, ex, pf in _COMBOS] +

        # --- scan_start_time ---
        # Timestamp is locale-dependent; only verified to be non-None.
        [(st, ex, pf, _start_time, 1, 0, None, None)
         for st, ex, pf in _COMBOS] +

        # --- spec_motor (scan axis) ---
        # Relative calc may differ by parser; only verified non-None.
        [(st, ex, pf, _samx_motor, 1, 0, None, None)
         for st, ex, pf in _COMBOS] +

        # --- spec_motor_absolute (scan axis) ---
        # Absolute positions come from SPEC scan data; parser-independent.
        [(st, ex, pf, _samx_abs, 1, 0, None, [0.0])
         for st, ex, pf in _COMBOS] +
        [(st, ex, pf, _samx_abs, 1, 1, None, [1.0])
         for st, ex, pf in _COMBOS] +

        # --- spec_motor_static (scan axis) ---
        # Always the first scan position; parser-independent.
        [(st, ex, pf, _samx_stat, 1, 0, None, [0.0])
         for st, ex, pf in _COMBOS] +

        # --- spec_motor (positioner, non-scanned axis) ---
        # Read from #P0 via pyspec; parser-independent.
        [(st, ex, pf, _samy_pos, 1, 0, None, [5.0])
         for st, ex, pf in _COMBOS] +

        # --- expression ---
        # Evaluated from scan_column values; parser-independent.
        [(st, ex, pf, _expr_sum, 1, 0, _expr_scalar_data, [11.0])
         for st, ex, pf in _COMBOS] +

        # --- smb_par ---
        # Values come directly from test_par.par; parser-independent
        # once the par file is provided.  Only valid for id1a3/id3a
        # (pf is not None for those combos).
        [(st, ex, pf, _labx_par, 1,  0, None, [-70.059800])
         for st, ex, pf in _COMBOS if pf is not None] +
        [(st, ex, pf, _labx_par, 2,  0, None, [-69.030070])
         for st, ex, pf in _COMBOS if pf is not None] +
        [(st, ex, pf, _laby_par, 1,  0, None, [-5.755057])
         for st, ex, pf in _COMBOS if pf is not None] +
        [(st, ex, pf, _laby_par, 2,  0, None, [-5.755229])
         for st, ex, pf in _COMBOS if pf is not None] +
        # scan_step_index=-1: scalar par value broadcast to all npts.
        # Scan 1 in test_scan.spec has 2 data points.
        [(st, ex, pf, _labx_par, 1, -1, None, [-70.059800, -70.059800])
         for st, ex, pf in _COMBOS if pf is not None] +
        [(st, ex, pf, _laby_par, 1, -1, None, [-5.755057, -5.755057])
         for st, ex, pf in _COMBOS if pf is not None]
    )

    def testGetValue(self):
        """Covers every valid (station, experiment_type, data_type) combo.

        import_scanparser and all cached get_* helpers are cleared before
        each row so that each combo exercises the full code path with the
        correct ScanParser subclass rather than returning a stale cached
        result from a previous combo (the cache keys for those helpers do
        not include station or experiment type).
        """
        for (station, experiment_type, par_file, data_source, scan_number,
                step_idx, scalar_data, expected) in self.get_value_cases:
            with self.subTest(
                    station=station,
                    experiment_type=experiment_type,
                    data_type=data_source.data_type,
                    name=data_source.name,
                    step_idx=step_idx):
                import_scanparser(station, experiment_type)
                get_scanparser.cache_clear()
                get_scan_start_time.cache_clear()
                get_smb_par_value.cache_clear()
                get_spec_counter_value.cache_clear()
                get_spec_epoch.cache_clear()
                get_spec_motor_value.cache_clear()
                spec_scans = self.spec_scans_by_par[par_file]
                result = data_source.get_value(
                    spec_scans, scan_number, step_idx,
                    scalar_data=scalar_data,
                )
                if expected is not None:
                    np.testing.assert_allclose(result, expected)
                else:
                    self.assertIsNotNone(result)


# ---------------------------------------------------------------------------
# MapConfig — functional tests  (requires SPEC fixture file)
# ---------------------------------------------------------------------------

class MapConfigTest(unittest.TestCase):
    """Functional unit tests for CHAP.common.models.map.MapConfig"""

    @classmethod
    def setUpClass(cls):
        import_scanparser('id3b', 'SAXSWAXS')

    def setUp(self):
        # Restore SAXSWAXS parser in case a prior test changed it
        import_scanparser('id3b', 'SAXSWAXS')
        self._base_kwargs = {
            'title':           'test_map',
            'station':         'id3b',
            'experiment_type': 'SAXSWAXS',
            'sample':          {'name': 'test_sample'},
            'spec_scans': [
                {'spec_file': SPEC_FILE, 'scan_numbers': [1]},
            ],
            'independent_dimensions': [{
                'label':     'samx',
                'units':     'mm',
                'data_type': 'scan_column',
                'name':      'samx',
            }],
            'validate_data_present': False,
        }

    def _make(self, **overrides):
        return MapConfig(**{**self._base_kwargs, **overrides})

    # --- dims property ---

    dims_cases = [
        # (independent_dimensions list, expected dims)
        (
            [{'label': 'samx', 'units': 'mm',
              'data_type': 'scan_column', 'name': 'samx'}],
            ['samx'],
        ),
        (
            [{'label': 'samx', 'units': 'mm',
              'data_type': 'scan_column', 'name': 'samx'},
             {'label': 'samy', 'units': 'mm',
              'data_type': 'scan_column', 'name': 'samy'}],
            ['samx', 'samy'],
        ),
    ]

    def testDims(self):
        """dims returns the ordered list of independent dimension labels"""
        for ind_dims, expected in self.dims_cases:
            with self.subTest(expected=expected):
                mc = self._make(independent_dimensions=ind_dims)
                self.assertEqual(mc.dims, expected)

    # --- all_scalar_data property ---

    def testAllScalarDataEmpty(self):
        """all_scalar_data is empty when no corrections fields or
        scalar_data are set"""
        mc = self._make()
        self.assertEqual(mc.all_scalar_data, [])

    def testAllScalarDataWithScalarData(self):
        """all_scalar_data contains items from scalar_data"""
        mc = self._make(scalar_data=[{
            'label':     'my_det',
            'units':     'counts',
            'data_type': 'scan_column',
            'name':      'det',
        }])
        self.assertEqual(len(mc.all_scalar_data), 1)
        self.assertEqual(mc.all_scalar_data[0].label, 'my_det')

    def testAllScalarDataPresampleIntensityLeadsList(self):
        """presample_intensity appears at the front of all_scalar_data"""
        mc = self._make(
            presample_intensity={
                'data_type': 'scan_column',
                'name':      'det',
            },
            scalar_data=[{
                'label':     'extra',
                'units':     'au',
                'data_type': 'scan_column',
                'name':      'clock',
            }],
        )
        labels = [d.label for d in mc.all_scalar_data]
        self.assertIn('presample_intensity', labels)
        self.assertEqual(labels[0], 'presample_intensity')
        self.assertIn('extra', labels)

    def testAllScalarDataAllCorrectionsFields(self):
        """All three corrections fields appear in all_scalar_data"""
        mc = self._make(
            presample_intensity={
                'data_type': 'scan_column', 'name': 'det'},
            postsample_intensity={
                'data_type': 'scan_column', 'name': 'det'},
            dwell_time_actual={
                'data_type': 'scan_column', 'name': 'clock'},
        )
        labels = [d.label for d in mc.all_scalar_data]
        self.assertIn('presample_intensity',  labels)
        self.assertIn('postsample_intensity', labels)
        self.assertIn('dwell_time_actual',    labels)

    # --- spec_file / scan_numbers shorthand ---

    def testSpecFileShorthand(self):
        """validate_mapconfig_before folds top-level spec_file +
        scan_numbers into spec_scans"""
        kwargs = {k: v for k, v in self._base_kwargs.items()
                  if k != 'spec_scans'}
        kwargs['spec_file']    = SPEC_FILE
        kwargs['scan_numbers'] = [1]
        mc = MapConfig(**kwargs)
        self.assertEqual(len(mc.spec_scans), 1)
        self.assertEqual(mc.spec_scans[0].scan_numbers, [1])

    def testSpecFileAndSpecScansTogetherRaisesValidationError(self):
        """validate_mapconfig_before raises ValidationError when both
        spec_file and spec_scans are provided"""
        kwargs = dict(self._base_kwargs)
        kwargs['spec_file']    = SPEC_FILE
        kwargs['scan_numbers'] = [1]
        with self.assertRaises(ValidationError):
            MapConfig(**kwargs)

    # --- tree structure ---

    def testTreeTopLevelStructure(self):
        """tree() returns NXroot with the map title as an NXentry child"""
        mc = self._make()
        result = mc.tree((2,), (None,), [2])
        self.assertEqual(result['attributes']['NX_class'], 'NXroot')
        self.assertIn(mc.title, result['children'])
        entry = result['children'][mc.title]
        self.assertEqual(entry['attributes']['NX_class'], 'NXentry')
        self.assertEqual(entry['attributes']['station'], 'id3b')

    def testTreeEntryChildren(self):
        """tree() NXentry contains all required standard children"""
        mc = self._make()
        result = mc.tree((2,), (None,), [2])
        children = result['children'][mc.title]['children']
        for key in ('map_config', 'independent_dimensions',
                    'scalar_data', 'data', 'spec_scans'):
            with self.subTest(key=key):
                self.assertIn(key, children)
        self.assertIn(mc.sample.name, children)

    def testTreeIndependentDimensionIsPresent(self):
        """The independent dimension appears in the
        independent_dimensions group"""
        mc = self._make()
        result = mc.tree((2,), (None,), [2])
        children = result['children'][mc.title]['children']
        self.assertIn(
            'samx', children['independent_dimensions']['children'])

    def testTreeWithDetectorConfig(self):
        """Providing a detector_config adds the detector to data
        children and sets the signal attribute"""
        mc = self._make()
        dc = DetectorConfig(
            detectors=[{'id': 'det', 'shape': (512, 512)}])
        result = mc.tree((2,), (None,), [2], detector_config=dc)
        entry_children = result['children'][mc.title]['children']
        data = entry_children['data']
        self.assertIn('det', data['children'])
        self.assertEqual(data['attributes']['signal'], 'det')
        self.assertIn('detector_config', entry_children)
        self.assertIn('detector_ids',    entry_children)

    def testTreeNxlinks(self):
        """Passing nxlinks adds an __nxlinks__ entry to data attributes"""
        mc = self._make()
        result = mc.tree(
            (2,), (None,), [2], nxlinks='/test_map/data/det')
        data_attrs = (
            result['children'][mc.title]['children']['data']['attributes']
        )
        self.assertIn('__nxlinks__', data_attrs)
        self.assertIn('det', data_attrs['__nxlinks__'])

    # --- validate_data_present ---

    def testValidateDataAbsentSkipsDataChecks(self):
        """validate_data_present=False allows independent_dimensions
        that reference data not present in the SPEC file"""
        # _base_kwargs already has validate_data_present=False; override
        # with a column that does not exist in the fixture SPEC file.
        mc = self._make(independent_dimensions=[{
            'label':     'nonexistent',
            'units':     'mm',
            'data_type': 'scan_column',
            'name':      'nonexistent',
        }])
        self.assertEqual(mc.dims, ['nonexistent'])

    def testValidateDataPresent(self):
        """MapConfig with validate_data_present=True passes for a
        known-good scan_column"""
        mc = MapConfig(
            **{**self._base_kwargs, 'validate_data_present': True})
        self.assertEqual(mc.dims, ['samx'])

    def testValidateDataPresentMissingColumnRaisesRuntimeError(self):
        """validate_data_present=True raises RuntimeError when a
        scan_column does not exist in the SPEC file"""
        with self.assertRaises(RuntimeError):
            MapConfig(**{
                **self._base_kwargs,
                'validate_data_present': True,
                'independent_dimensions': [{
                    'label':     'nonexistent_col',
                    'units':     'mm',
                    'data_type': 'scan_column',
                    'name':      'nonexistent_col',
                }],
            })


if __name__ == '__main__':
    unittest.main()
