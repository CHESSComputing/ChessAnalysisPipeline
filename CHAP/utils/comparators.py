#!/usr/bin/env python
#-*- coding: utf-8 -*-
"""Functions to compare objects for some commonly used data formats."""

# Third party modules
import numpy as np


def nxs_match(
        nxobject_a, nxobject_b, rtol=1e-05, atol=1e-08, equal_nan=True,
        skip_attrs=None, skip_fields=None):
    """Return true if the two NeXus style
    `NXobject <https://manual.nexusformat.org/classes/base_classes/NXobject.html#index-0>`__
    objects "match" -- they must be exactly identical or within the
    rtol and atol limits for floats, with one exception: any attributes
    or fields related to code version or file datetime may differ and
    still be considered a "match". List-like fields are compared with
    :class:`~CHAP.utiles.comparators`.

    :param nxobject_a, nxobject_b: Input NXobjects to compare.
    :type nxobject_a, nxobject_b: nexus.nexusformat.NXobject
    :param rtol: Relative tolerance parameter for float comparisons,
        defaults to `1e-05`.
    :type rtol: float, optional
    :param atol: Absolute tolerance parameter for float comparisons,
        defaults to `1e-08`.
    :type atol: float, optional
    :param equal_nan: If True, NaNs will compare as equal in
        :class:`~CHAP.utiles.comparators`, defaults to `True`.
    :type equal_nan: bool, optional
    :param skip_attrs: Any attributes in addition to the default ones
        that have to be skipped when comparing the NeXus objects.
    :type skip_attrs: set['str'], optional
    :param skip_fields: Any fields in addition to the default ones that
        have to be skipped when comparing the NeXus objects.
    :type skip_fields: set['str'], optional
    :return: Whether nxobject_a matches nxobject_b or not and the error
        message (`''` upon success).
    :rtype: tuple[bool, str]
    """
    _SKIP_ATTRS = frozenset({
        'date', 'datetime', 'timestamp',
        'file_name','file_time', 'file_update_time',
        'version', 'program_version', 'CHAP_version',
        'HDF5_Version', 'h5py_version',
        'creator', 'creator_version',
        'target',
    })
    _SKIP_FIELDS = frozenset({
        'date', 'start_time', 'end_time', 'duration', 'timestamp',
        'program_name', 'program_version', 'configuration',
    })

    def _filtered_attrs(obj):
        return {k: v for k, v in obj.attrs.items()
                if k not in _ALL_SKIP_ATTRS}

    def _match(a, b):
        from nexusformat.nexus import (
            NXfield,
            NXgroup,
            NXobject,
        )

        if type(a) != type(b):
            raise AssertionError(
                f'Type mismatch {a.nxname}: {type(a)} vs {type(b)}')
        a_attrs = _filtered_attrs(a)
        b_attrs = _filtered_attrs(b)
        if set(a_attrs) != set(b_attrs):
            raise AssertionError(
                f'Attributes mismatch {a.nxname}:\n{a_attrs}\n{b_attrs}')
        for k in a_attrs.keys():
            va = a_attrs[k].nxdata
            vb = b_attrs[k].nxdata
            if (isinstance(va, np.ndarray) or isinstance(vb, np.ndarray)
                    or isinstance(va, float) or isinstance(vb, float)):
                match = dict_or_listlike_match(
                    va, vb, rtol=rtol, atol=atol, equal_nan=equal_nan,
                    name=f'{a.nxname}')
                if not match[0]:
                    raise AssertionError(match[1])
            elif va != vb:
                raise AssertionError(
                    f'Value mismatch {a.nxname}:\n{type(va)}: {va}\n'
                    f'{type(vb)}: {vb}')
        if isinstance(a, NXfield) and a.nxname not in _ALL_SKIP_FIELDS:
            if (isinstance(a.nxdata, (str, bytes))
                    or isinstance(b.nxdata, (str, bytes))):
                a_str = a.nxdata
                b_str = b.nxdata
                error = False
                if isinstance(a_str, bytes):
                    a_str = a_str.decode("utf-8")
                elif not isinstance(a_str, str):
                    error = True
                if isinstance(b_str, bytes):
                    b_str = b_str.decode("utf-8")
                elif not isinstance(b_str, str):
                    error = True
                if error or a_str != b_str:
                    raise AssertionError(
                        f'NXfield mismatch {a.nxname}:\n{type(a.nxdata)}: '
                        f'{a.nxdata}\n{type(b.nxdata)}: {b.nxdata}')
                return
            if a.shape != b.shape or a.dtype != b.dtype:
                raise AssertionError(
                    f'NXfield mismatch {a.nxname}: {a.shape} {a.dtype} != '
                    f'{b.shape} {b.dtype}')
            match = dict_or_listlike_match(
                a.nxdata, b.nxdata, rtol=rtol, atol=atol, equal_nan=equal_nan,
                name=f'{a.nxname}')
            if not match[0]:
                raise AssertionError(match[1])
        elif isinstance(a, NXgroup):
            a_keys = {k for k in a.keys() if k not in _ALL_SKIP_FIELDS}
            b_keys = {k for k in b.keys() if k not in _ALL_SKIP_FIELDS}
            if a_keys != b_keys:
                raise AssertionError(
                    f'Key mismatch {a.nxname}:\n{list(a.keys())}\n'
                    f'{list(b.keys())}')
            for k in a_keys:
                _match(a[k], b[k])

    if skip_attrs is None:
        _ALL_SKIP_ATTRS = _SKIP_ATTRS
    else:
       _ALL_SKIP_ATTRS =  _SKIP_ATTRS | skip_attrs
    if skip_fields is None:
        _ALL_SKIP_FIELDS = _SKIP_FIELDS
    else:
       _ALL_SKIP_FIELDS =  _SKIP_FIELDS | skip_fields

    try:
        _match(nxobject_a, nxobject_b)
    except AssertionError as e:
        return False, str(e)
    return True, ''


def dict_or_listlike_match(
        object_a, object_b, rtol=1e-05, atol=1e-08, equal_nan=True, name=''):
    """Return true if the two dictionary or list-like style objects
    "match" -- they must be exactly identical or within the rtol and
    atol limits for floats. List-like fields are compared with
    [`np.testing.assert_allclose`](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html).

    :param object_a, object_b: Input objects to compare.
    :type object_a, object_b: dict or list or tuple or numpy.ndarray
    :param rtol: Relative tolerance parameter for float comparisons,
        defaults to `1e-05`.
    :type rtol: float, optional
    :param atol: Absolute tolerance parameter for float comparisons,
        defaults to `1e-08`.
    :type atol: float, optional
    :param equal_nan: If True, NaNs will compare as equal in
        `np.testing.assert_allclose`, defaults to `True`.
    :type equal_nan: bool, optional
    :param name: Name to display in error message.
    :type name: str, optional
    :return: Whether object_a matches object_b or not and the error
        message (`''` upon success).
    :rtype: tuple[bool, str]
    """
    def _match(a, b, skip_numpy=False, key=''):
        if (not skip_numpy and isinstance(a, (list, tuple, np.ndarray))
                and isinstance(b, (list, tuple, np.ndarray))):
            try:
                va = np.asarray(a)
                vb = np.asarray(b)
            except (TypeError, ValueError):
                _match(a, b, skip_numpy=True, key=key)
                return
            if va.dtype == np.object_ or vb.dtype == np.object_:
                # Older versions of Numpy don't throw a ValueError
                _match(a, b, skip_numpy=True, key=key)
                return
            if va.shape != vb.shape:
                raise AssertionError(
                    f'Shape mismatch {key}: {va.shape} vs {vb.shape}')
            if ((np.isdtype(va.dtype, 'numeric') or va.dtype == np.bool_)
                    and (np.issubdtype(vb.dtype, np.number)
                        or vb.dtype == np.bool_)):
                np.testing.assert_allclose(
                    va, vb, rtol=rtol, atol=atol, equal_nan=equal_nan,
                    err_msg=f'Failed for {name}, key: {key}')
            else:
                np.testing.assert_array_equal(
                    va, vb, err_msg=f'Failed for {name}, key: {key}')
            return
        if isinstance(a, bytes):
            a = a.decode("utf-8")
        if isinstance(b, bytes):
            b = b.decode("utf-8")
        if type(a) is not type(b):
            raise AssertionError(
                f'Type mismatch {key}: {type(a)} vs {type(b)}')
        elif (isinstance(a, (list, tuple, np.ndarray))
                and isinstance(b, (list, tuple, np.ndarray))):
            for i, (va, vb) in enumerate(zip(a, b)):
                next_key = f'{key}[{i}]' if key else f'[{i}]'
                _match(va, vb, key=next_key)
        elif isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                raise AssertionError(
                    f'Key mismatch {key}:\n{list(a.keys())}\n{list(b.keys())}')
            for k in a:
                next_key = f'{key}["{k}"]' if key else f'["{k}"]'
                _match(a[k], b[k], key=next_key)
        elif isinstance(a, float) or isinstance(b, float):
            np.testing.assert_allclose(
                a, b, rtol=rtol, atol=atol, equal_nan=equal_nan,
                err_msg=f'Failed for {name}, key: {key}')
        elif a != b:
            raise AssertionError(
                    f'Value mismatch:\n{type(a)}: {a}\n{type(b)}: {b}')

    try:
        _match(object_a, object_b)
    except AssertionError as e:
        return False, str(e)
    return True, ''

#from numba import njit
#
#@njit(parallel=False)
#def numba_allclose(a, b, rtol=1e-5, atol=1e-8):
#    """Compiled element-by-element comparison that exits instantly on failure."""
#    # Ensure shapes match
#    if a.shape != b.shape:
#        return False
#        
#    a_flat = a.ravel()
#    b_flat = b.ravel()
#    
#    for i in range(a_flat.size):
#        # Standard allclose formula
#        if abs(a_flat[i] - b_flat[i]) > (atol + rtol * abs(b_flat[i])):
#            return False  # Stops instantly at C-speed
#            
#    return True
