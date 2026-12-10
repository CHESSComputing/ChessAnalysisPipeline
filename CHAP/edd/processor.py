#!/usr/bin/env python
#-*- coding: utf-8 -*-
"""Module for Processors unique to the EDD workflow.

Add discription of EDD
"""

# System modules
from copy import deepcopy
import os
from sys import float_info
from time import time
from typing import Optional

# Third party modules
import numpy as np
from pydantic import (
    Field,
    PrivateAttr,
    confloat,
    model_validator,
)

# Local modules
from CHAP.common.models.map import DetectorConfig
from CHAP.edd.models import (
    DiffractionVolumeLengthConfig,
    MCACalibrationConfig,
    MCADetectorCalibration,
    MCADetectorConfig,
    MCADetectorDiffractionVolumeLength,
    MCADetectorStrainAnalysis,
    MCAEnergyCalibrationConfig,
    MCATthCalibrationConfig,
    StrainAnalysisConfig,
    EddSimConfig,
)
from CHAP.pipeline import PipelineData
from CHAP.processor import Processor
from CHAP.utils.general import fig_to_iobuf

FLOAT_MIN = float_info.min

# Current good detector channels for the 23 channel EDD detector:
#    0, 2, 3, 5, 6, 7, 8, 10, 13, 14, 16, 17, 18, 19, 21, 22


class _BaseEddProcessor(Processor):
    """Base processor for the EDD processors.

    :ivar save_figures: Save .pngs of plots for checking inputs and
        outputs of this Processor, defaults to `False`.
    :vartype save_figures: bool, optional
    """

    save_figures: Optional[bool] = False

    _energies: list = PrivateAttr(default=[])
    _figures: list = PrivateAttr(default=[])
    _masks: list = PrivateAttr(default=[])
    _mask_index_ranges: list = PrivateAttr(default=[])
    _mean_data: list = PrivateAttr(default=[])
    _nxdata_detectors: list = PrivateAttr(default=[])
    _peak_fit_info: list = PrivateAttr(default=[])

    def _apply_combined_mask(self, calibration_method=None):
        """Apply the combined mask over the combined included energy
        ranges.
        """
        for index, (energies, mean_data, nxdata, detector) in enumerate(
                zip(self._energies, self._mean_data, self._nxdata_detectors,
                    self.detector_config.detectors)):
            # Add the mask for the fluorescence peaks from the
            # energy calibration for certain tth calibrations
            if calibration_method == 'direct_fit_tth_ecc':
                energy_calibration_mask_ranges = \
                    detector.energy_calibration_mask_ranges
                if energy_calibration_mask_ranges is not None:
                    detector.mask_ranges = deepcopy(
                        energy_calibration_mask_ranges +
                        detector.get_mask_ranges())

            mask = detector.mask
            low, upp = np.argmax(mask), mask.size - np.argmax(mask[::-1])
            self._energies[index] = energies[low:upp]
            self._masks.append(mask[low:upp])
            self._mask_index_ranges.append((low, upp))
            self._mean_data[index] = mean_data[low:upp]
            self._nxdata_detectors[index].nxsignal = nxdata.nxsignal[:,low:upp]

    def _apply_energy_mask(self, lower_cutoff=25, upper_cutoff=200):
        """Apply an energy mask by blanking out data below and/or
        above a certain threshold.
        """
        dtype = self._nxdata_detectors[0].nxsignal.dtype
        for index, (energies, _) in enumerate(
                zip(self._energies, self.detector_config.detectors)):
            energy_mask = np.where(energies >= lower_cutoff, 1, 0)
            energy_mask = np.where(energies <= upper_cutoff, energy_mask, 0)
            # Also blank out the last channel, which has shown to be
            # troublesome
            energy_mask[-1] = 0
            self._mean_data[index] *= energy_mask
            self._nxdata_detectors[index].nxsignal.nxdata *= \
                energy_mask.astype(dtype)

    def _get_mask_hkls(self):
        """Get the mask and HKLs used in the current processor."""
        # Local modules
        from CHAP.edd.utils import (
            get_unique_hkls_ds_amps,
            select_mask_and_hkls,
        )

        if self.save_figures:
            if self.__name__ == 'MCATthCalibrationProcessor':
                basename = 'tth_calibration_mask_hkls'
            elif self.__name__ == 'StrainAnalysisProcessor':
                basename = 'strainanalysis_mask_hkls'
            elif self.__name__ == 'LatticeParameterRefinementProcessor':
                basename = 'lp_refinement_mask_hkls'
            else:
                basename = f'{self.__name__}_mask_hkls'

        for energies, mean_data, nxdata, detector in zip(
                self._energies, self._mean_data, self._nxdata_detectors,
                self.detector_config.detectors):

            # Get the unique HKLs and lattice spacings used in the
            # curent proessor
            hkls, ds, _, _ = get_unique_hkls_ds_amps(
                self.config.materials, tth_max=detector.tth_max,
                tth_tol=detector.tth_tol)

            # Interactively adjust the mask and HKLs used in the
            # current processor
            #if isinstance(detector, MCADetectorStrainAnalysis):
            calibration_bin_ranges = detector.energy_calibration_mask_ranges \
                if detector.processor_type == 'strainanalysis' else None
            tth = detector.tth_initial_guess \
                if detector.tth_calibrated is None else detector.tth_calibrated
            detector.mask_ranges, detector.hkl_indices, buf = \
                select_mask_and_hkls(
                    energies, mean_data, hkls, ds, tth,
                    preselected_bin_ranges=detector.get_mask_ranges(),
                    preselected_hkl_indices=detector.hkl_indices,
                    detector_id=detector.get_id(),
                    ref_map=nxdata.nxsignal.nxdata,
                    calibration_bin_ranges=calibration_bin_ranges,
                    label='Sum of the spectra in the map',
                    interactive=self.interactive,
                    return_buf=self.save_figures)
            detector.get_energy_mask_ranges()
            self.logger.debug(
                f'hkl_indices for detector {detector.get_id()}:'
                f' {detector.hkl_indices}')
            if not detector.hkl_indices:
                raise ValueError(
                    'No value provided for hkl_indices. Provide them in '
                    'the tth calibration configuration, or re-run the '
                    'pipeline with the interactive flag set.')
            self.logger.debug(
                f'energy mask_ranges for detector {detector.get_id()}:'
                f' {detector.energy_mask_ranges}')
            self.logger.debug(
                f'mask_ranges for detector {detector.get_id()}:'
                f' {detector.mask_ranges}')
            if detector.mask_ranges is None:
                raise ValueError(
                    'No value provided for mask_ranges. Provide '
                    'them in the tth calibration configuration, or re-run the '
                    'pipeline with the interactive flag set.')
            if self.save_figures:
                self._figures.append((buf, f'{detector.get_id()}_{basename}'))

    def _setup_detector_data(self, nxobject, **kwargs):
        """Load the raw MCA data from the SpecReader output and compute
        the detector bin energies and the mean spectra.
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )

        available_detector_ids = kwargs['available_detector_ids']
        max_energy_kev = kwargs.get('max_energy_kev')

        scans = []
        raw_data = []
        for scan_name in nxobject.spec_scans:
            spec_scan = nxobject.spec_scans[scan_name]
            for scan_number, scan_data in spec_scan.items():
                scans.append(f'{scan_name}_{scan_number}')
                data = scan_data.data.data.nxdata
                if data.ndim != 3:
                    raise ValueError(
                        f'Illegal raw detector data shape ({data.shape})')
                if self.__name__ == 'DiffractionVolumeLengthProcessor':
                    raw_data.append(data)
                else:
                    raw_data.append(data.sum(axis=0))
        if self.__name__ == 'DiffractionVolumeLengthProcessor':
            raw_data = np.sum(raw_data, axis=0)
        else:
            raw_data = np.asarray(raw_data)
        num_bins = raw_data.shape[-1]

        for detector in self.detector_config.detectors:
            if detector.num_bins is None:
                detector.num_bins = num_bins
            elif detector.num_bins != num_bins:
                raise ValueError(
                    'Inconsistent number of MCA detector channels between '
                    'the raw data and the detector configuration '
                    f'({num_bins} vs {detector.num_bins})')
            if detector.energy_calibration_coeffs is None:
                if max_energy_kev is None:
                    raise ValueError(
                            'Missing parameter "max_energy_kev"')
                detector.energy_calibration_coeffs = [
                    0.0, max_energy_kev/(num_bins-1.0), 0.0]
            self._energies.append(detector.energies)
            index = int(available_detector_ids.index(detector.get_id()))
            nxdata_det = NXdata(
                NXfield(raw_data[:,index,:], 'detector_data'),
                (NXfield(scans, 'scans')))
            self._nxdata_detectors.append(nxdata_det)
        self._mean_data = [
            np.mean(
                nxdata.nxsignal.nxdata[
                    [i for i in range(0, nxdata.nxsignal.shape[0])
                     if nxdata.nxsignal.nxdata[i].sum()]],
                axis=tuple(i for i in range(0, nxdata.nxsignal.ndim-1)))
            for nxdata in self._nxdata_detectors]
        self.logger.debug(
            f'data shape: {self._nxdata_detectors[0].nxsignal.shape}')
        self.logger.debug(
            f'mean_data shape: {np.asarray(self._mean_data).shape}')

    def _subtract_baselines(self):
        """Get and subtract the detector baselines."""
        # Third party modules
        from nexusformat.nexus import NXfield

        if self.save_figures:
            if self.__name__ == 'LatticeParameterRefinementProcessor':
                basename = 'lp_refinement_baseline'
            elif self.__name__ == 'DiffractionVolumeLengthProcessor':
                basename = 'dvl_baseline'
            elif self.__name__ == 'MCAEnergyCalibrationProcessor':
                basename = 'energy_calibration_baseline'
            elif self.__name__ == 'MCATthCalibrationProcessor':
                basename = 'tth_calibration_baseline'
            elif self.__name__ == 'StrainAnalysisProcessor':
                basename = 'strainanalysis_baseline'
            else:
                basename = f'{self.__name__}_baseline'
        else:
            basename = None

        for i, (energies, mean_data, (low, _), nxdata, detector) in enumerate(
                zip(self._energies, self._mean_data, self._mask_index_ranges,
                    self._nxdata_detectors, self.detector_config.detectors)):
            if detector.baseline:
                if detector.baseline_type == 'mean':
                    self._subtract_baseline_mean(
                        energies, mean_data, low, nxdata, detector, basename)
                else:
                    data = self._subtract_baseline_spectrum(
                        energies, low, nxdata.nxsignal.nxdata.astype(float),
                        detector)
                    self._nxdata_detectors[i].nxsignal = NXfield(
                        data, self._nxdata_detectors[i].signal)
                    self._mean_data[i] = data.mean(axis=0)

    def _subtract_baseline_mean(
            self, energies, mean_data, low, nxdata, detector, basename):
        """Get and subtract the detector baseline for a given detector
        based on the mean spectrum.
        """
        # Local modules
        from CHAP.edd.models import BaselineConfig
        from CHAP.common.processor import ConstructBaseline

        if isinstance(detector.baseline, bool):
            detector.baseline = BaselineConfig()
        if self.__name__ in ('DiffractionVolumeLengthProcessor',
                             'MCAEnergyCalibrationProcessor'):
            x = low + np.arange(mean_data.size)
            xlabel = 'Detector Channel (-)'
        else:
            x = energies
            xlabel = 'Energy (keV)'

        baseline, baseline_config, buf = \
            ConstructBaseline.construct_baseline(
                mean_data, x=x, tol=detector.baseline.tol,
                lam=detector.baseline.lam,
                max_iter=detector.baseline.max_iter,
                title=f'Baseline for detector {detector.get_id()}',
                xlabel=xlabel, ylabel='Intensity (counts)',
                interactive=self.interactive,
                return_buf=self.save_figures)
        if self.save_figures:
            self._figures.append(
                (buf, f'{detector.get_id()}_{basename}'))

        detector.baseline.lam = baseline_config['lambda']
        detector.baseline.attrs['num_iter'] = \
            baseline_config['num_iter']
        detector.baseline.attrs['error'] = \
            baseline_config['error']

        nxdata.nxsignal -= baseline
        mean_data -= baseline

    def _subtract_baseline_spectrum(self, energies, low, data, detector):
        """Get and subtract a detector baseline for a given detector
        for each individual spectrum and recompute the mean.
        """
        # Local modules
        from CHAP.edd.models import BaselineConfig
        from CHAP.common.processor import ConstructBaseline

        if isinstance(detector.baseline, bool):
            detector.baseline = BaselineConfig()
        if self.__name__ in ('DiffractionVolumeLengthProcessor',
                             'MCAEnergyCalibrationProcessor'):
            x = low + np.arange(data.shape[1])
        else:
            x = energies

        baselines = []
        for i in range(data.shape[0]):
            baseline, baseline_config, buf = \
                ConstructBaseline.construct_baseline(
                    data[i], x=x, tol=detector.baseline.tol,
                    lam=detector.baseline.lam,
                    max_iter=detector.baseline.max_iter)
            baselines.append(baseline)
        return data - baselines


class _BaseStrainProcessor(_BaseEddProcessor):
    """Base processor for
    :class:`~CHAP.edd.processor.LatticeParameterRefinementProcessor`
    and :class:`~CHAP.edd.processor.StrainAnalysisProcessor`.
    """

    def _adjust_material_props(self, materials, index=0):
        """Adjust the material properties."""
        # Local modules
        if self.interactive:
            from CHAP.edd.select_material_params_gui import \
                select_material_params_gui as select_material_params
        else:
            from CHAP.edd.utils import select_material_params

        detector = self.detector_config.detectors[index]
        return select_material_params(
            self._energies[index], self._mean_data[index],
            detector.tth_calibrated, label='Sum of the spectra in the map',
            preselected_materials=materials, interactive=self.interactive,
            return_buf=self.save_figures)

    def _get_sum_axes_data(self, nxdata, detector_id, sum_axes=True):
        """Get the raw MCA data collected by the scan averaged over the
        sum_axes.
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )

        # Local modules
        from CHAP.common.map_utils import get_axes

        data = nxdata[detector_id].nxdata
        if not isinstance(sum_axes, list):
            if sum_axes and 'fly_axis_labels' in nxdata.attrs:
                sum_axes = nxdata.attrs['fly_axis_labels']
                if isinstance(sum_axes, str):
                    sum_axes = [sum_axes]
            else:
                sum_axes = []
        axes = get_axes(nxdata, skip_axes=sum_axes)
        if not axes:
            return NXdata(NXfield([np.mean(data, axis=0)], 'detector_data'))
        dims = np.asarray([nxdata[a].nxdata for a in axes], dtype=np.float64).T
        sum_indices = []
        unique_points = []
        for i in range(data.shape[0]):
            point = dims[i]
            found = False
            for index, unique_point in enumerate(unique_points):
                if all(point == unique_point):
                    sum_indices[index].append(i)
                    found = True
                    break
            if not found:
                unique_points.append(point)
                sum_indices.append([i])
        if not unique_points:
            return NXdata(
                NXfield(np.empty((0, data.shape[-1])), 'detector_data'))
        unique_points = np.asarray(unique_points).T
        mean_data = np.empty((unique_points.shape[1], data.shape[-1]))
        for i in range(unique_points.shape[1]):
            mean_data[i] = np.mean(data[sum_indices[i]], axis=0)
        coords = []
        for i, a in enumerate(axes):
            coords.append(NXfield(unique_points[i], a, attrs=nxdata[a].attrs))
            if len(unique_points[i]) != nxdata[a].size:
                coords[-1].attrs.pop('target', None)
        nxdata_det = NXdata(
            NXfield(mean_data, 'detector_data'),
            tuple(coords))
        if len(axes) > 1:
            nxdata_det.attrs['unstructured_axes'] = \
                nxdata_det.attrs.pop('axes')
        return nxdata_det

    def _setup_detector_data(self, nxobject, **kwargs):
        """Load the raw MCA data map accounting for oversampling or
        axes summation if requested and compute the detector bin
        energies and the mean spectra.
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )

        # Local modules
        from CHAP.common.map_utils import get_axes

        strain_analysis_config = kwargs['strain_analysis_config']
        update = kwargs.get('update', True)

        have_raw_detector_data = False
        oversampling_axis = {}
        if strain_analysis_config.sum_axes:
            scan_type = int(str(nxobject.attrs.get('scan_type', 0)))
            if scan_type == 4:
                # Local modules
                from CHAP.utils.general import rolling_average

                # Check for oversampling axis and create the binned
                # coordinates
                raise RuntimeError('oversampling needs testing')
                fly_axis = nxobject.attrs.get('fly_axis_labels').nxdata[0]
                oversampling = strain_analysis_config.oversampling
                oversampling_axis[fly_axis] = rolling_average(
                        nxobject[fly_axis].nxdata,
                        start=oversampling.get('start', 0),
                        end=oversampling.get('end'),
                        width=oversampling.get('width'),
                        stride=oversampling.get('stride'),
                        num=oversampling.get('num'),
                        mode=oversampling.get('mode', 'valid'))
            elif (scan_type > 2
                    or isinstance(strain_analysis_config.sum_axes, list)):
                # Collect the raw MCA data averaged over sum_axes
                for detector in self.detector_config.detectors:
                    self._nxdata_detectors.append(
                        self._get_sum_axes_data(
                            nxobject, detector.get_id(),
                            sum_axes=strain_analysis_config.sum_axes))
                have_raw_detector_data = True
        if not have_raw_detector_data:
            # Collect the raw MCA data if not averaged over sum_axes
            axes = get_axes(nxobject)
            for detector in self.detector_config.detectors:
                nxdata_det = NXdata(
                    NXfield(
                        nxobject[detector.get_id()].nxdata, 'detector_data'),
                    tuple([
                        NXfield(
                            nxobject[a].nxdata, a, attrs=nxobject[a].attrs)
                        for a in axes]))
                if len(axes) > 1:
                    nxdata_det.attrs['unstructured_axes'] = \
                        nxdata_det.attrs.pop('axes')
                self._nxdata_detectors.append(nxdata_det)
        if update:
            self._mean_data = [
                np.mean(
                    nxdata.nxsignal.nxdata[
                        [i for i in range(0, nxdata.nxsignal.shape[0])
                         if nxdata.nxsignal.nxdata[i].sum()]],
                    axis=tuple(i for i in range(0, nxdata.nxsignal.ndim-1)))
                for nxdata in self._nxdata_detectors]
        else:
            self._mean_data = len(self._nxdata_detectors)*[
                np.zeros((self._nxdata_detectors[0].nxsignal.shape[-1]))]
        for detector in self.detector_config.detectors:
            self._energies.append(detector.energies)
        self.logger.debug(
            'data shape: '
            f'{nxobject[self.detector_config.detectors[0].get_id()].nxdata.shape}')
        self.logger.debug(
            f'mean_data shape: {np.asarray(self._mean_data).shape}')


class DiffractionVolumeLengthProcessor(_BaseEddProcessor):
    """A Processor using a steel foil raster scan to calculate the
    diffraction volume length for an EDD setup.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.DiffractionVolumeLengthConfig`.
    :vartype config: dict, optional
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the raw detector data.
    :vartype detector_config: dict, optional
    """

    pipeline_fields: dict = Field(
            default = {
            'config': 'edd.models.DiffractionVolumeLengthConfig',
            'detector_config': {
                'schema': ['edd.models.DiffractionVolumeLengthConfig',
                           'edd.models.MCADetectorConfig'],
                'merge_key_paths': {'key_path': 'detectors/id', 'type': int}},
        },
        init_var=True)
    config: Optional[
        DiffractionVolumeLengthConfig] = DiffractionVolumeLengthConfig()
    detector_config: MCADetectorConfig

    @model_validator(mode='before')
    @classmethod
    def validate_diffractionvolumelengthprocessor_before(cls, data):
        """Validate the `DiffractionVolumelengthProcessor` class
        attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            detector_config['processor_type'] = 'diffractionvolumelength'
            data['detector_config'] = detector_config
        return data

    @model_validator(mode='after')
    def validate_diffractionvolumelengthprocessor_after(self):
        """Validate the presence of sample thickness in the processor
        configuration.

        :return: Validated configuration class.
        :rtype: DiffractionVolumelengthProcessor
        """
        if self.config.sample_thickness is None:
            raise ValueError('Missing parameter "sample_thickness"')
        return self

    def process(self, data):
        """Return the calculated value of the differential volume
        length (DVL).

        :param data: Input data.
        :type data: list[PipelineData]
        :raises RuntimeError: Unable to get a valid DVL configuration.
        :return: DVL configuration.
        :rtype: dict, PipelineData
        """
        # Third party modules
        from json import loads

        # Load the detector data
        # FIX input a numpy and create/use NXobject to numpy proc
        # FIX right now spec info is lost in output yaml, add to it?
        nxentry = self.get_default_nxentry(self.get_data(data))

        # Validate the detector configuration
        raw_detector_config = DetectorConfig(**loads(str(nxentry.detectors)))
        raw_detector_ids = [d.get_id() for d in raw_detector_config.detectors]
        if not self.detector_config.detectors:
            self.detector_config.detectors = [
                MCADetectorDiffractionVolumeLength(
                    **d.model_dump(), processor_type='diffractionvolumelength')
                for d in raw_detector_config.detectors]
            self.detector_config.update_detectors()
        else:
            skipped_detectors = []
            detectors = []
            for detector in self.detector_config.detectors:
                if detector.get_id() in raw_detector_ids:
                    raw_detector = raw_detector_config.detectors[
                        int(raw_detector_ids.index(detector.get_id()))]
                    for k, v in raw_detector.attrs.items():
                        if k not in detector.attrs:
                            detector.attrs[k] = np.asarray(v) \
                                if isinstance(v, list) else v
                    detectors.append(detector)
                else:
                    skipped_detectors.append(detector.get_id())
            if len(skipped_detectors) == 1:
                self.logger.warning(
                    f'Skipping detector {skipped_detectors[0]} '
                    '(no raw data)')
            elif skipped_detectors:
                # Local modules
                from CHAP.utils.general import list_to_string

                skipped_detectors = [int(d) for d in skipped_detectors]
                self.logger.warning(
                    'Skipping detectors '
                    f'{list_to_string(skipped_detectors)} (no raw data)')
            self.detector_config.detectors = detectors
        if not self.detector_config.detectors:
            raise ValueError(
                'No raw data for the requested DVL measurement detectors)')

        # Load the raw MCA data and compute the detector bin energies
        # and the mean spectra
        self._setup_detector_data(
            nxentry, available_detector_ids=raw_detector_ids,
            max_energy_kev=self.config.max_energy_kev)

        # Load the scanned motor position values
        scanned_vals = self._get_scanned_vals(nxentry)

        # Apply the energy mask
        self._apply_energy_mask()

        # Get the mask used in the DVL measurement
        self._get_mask()

        # Apply the combined energy ranges mask
        self._apply_combined_mask()

        # Get and subtract the detector baselines
        self._subtract_baselines()

        # Calculate or manually select the diffraction volume lengths
        self._measure_dvl(scanned_vals)

        # Combine the diffraction volume length and detector
        # configuration and move default detector fields to the
        # detector attrs
        for d in self.detector_config.detectors:
            d.attrs['default_fields'] = {
                k:v.default for k, v in d.model_fields.items()
                if (k != 'attrs' and (k not in d.model_fields_set
                                      or v.default == getattr(d, k)))}
        configs = {
            **self.config.model_dump(),
            'detectors': [d.model_dump(exclude_defaults=True)
                          for d in self.detector_config.detectors]}
        if self._figures:
            return configs, PipelineData(
                name=self.__name__, data=self._figures,
                schema='common.write.ImageWriter')
        return configs

    def _get_mask(self):
        """Get the mask used in the DVL measurement."""
        # Local modules
        from CHAP.utils.general import select_mask_1d

        for mean_data, detector in zip(
                self._mean_data, self.detector_config.detectors):

            # Interactively adjust the mask used in the energy
            # calibration
            buf, _, detector.mask_ranges = select_mask_1d(
                mean_data, preselected_index_ranges=detector.get_mask_ranges(),
                title=f'Mask for detector {detector.get_id()}',
                xlabel='Detector Channel (-)',
                ylabel='Intensity (counts)',
                min_num_index_ranges=1, interactive=self.interactive,
                return_buf=self.save_figures)
            if self.save_figures:
                self._figures.append((buf, f'{detector.get_id()}_dvl_mask'))
            self.logger.debug(
                f'mask_ranges for detector {detector.get_id()}:'
                f' {detector.mask_ranges}')
            if not detector.mask_ranges:
                raise ValueError(
                    'No value provided for mask_ranges. Provide it in '
                    'the DVL configuration, or re-run the pipeline '
                    'with the interactive flag set.')

    def _get_scanned_vals(self, nxentry):
        """Load the raw MCA data from the SpecReader output and get
        the scan columns.
        """
        # Third party modules
        from json import loads

        scanned_vals = None
        for scan_name in nxentry.spec_scans:
            for scan_data in nxentry.spec_scans[scan_name].values():
                motor_mnes = loads(str(scan_data.spec_scan_motor_mnes))
                if scanned_vals is None:
                    scanned_vals = np.asarray(
                        loads(str(scan_data.scan_columns))[motor_mnes[0]])
                else:
                    assert np.array_equal(scanned_vals, np.asarray(
                        loads(str(scan_data.scan_columns))[motor_mnes[0]]))
        return scanned_vals

    def _measure_dvl(self, scanned_vals):
        """Return a measured value for the length of the diffraction
        volume. Use the iron foil raster scan data provided in
        `dvl_config` and fit a gaussian to the sum of all MCA channel
        counts vs scanned motor position in the raster scan. The
        computed diffraction volume length is approximately equal to
        the standard deviation of the fitted peak.

        :param scanned_vals: Scanned motor position values.
        :type scanned_vals: numpy.ndarray
        :return: Updated energy DVL measurement configuration and a
            list of byte stream representions of Matplotlib figures.
        :rtype: dict, PipelineData
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )

        # Local modules
        from CHAP.utils.fit import FitProcessor
        from CHAP.utils.general import (
            index_nearest,
            select_mask_1d,
        )

        for mask, nxdata, detector in zip(
                self._masks, self._nxdata_detectors,
                self.detector_config.detectors):

            self.logger.info(f'Measuring DVL for detector {detector.get_id()}')

            masked_data = nxdata.nxsignal.nxdata[:,mask]
            masked_max = np.max(masked_data, axis=1).astype(float)
            masked_sum = np.sum(masked_data, axis=1).astype(float)

            # Find the motor position corresponding roughly to the center
            # of the diffraction volume
            scan_center = np.sum(scanned_vals*masked_sum) / np.sum(masked_sum)
            x = scanned_vals - scan_center

            # Normalize the data
            masked_max /= masked_max.max()
            masked_sum /= masked_sum.max()

            # Construct the fit model and preform the fit
            models = []
            if detector.background is not None:
                if len(detector.background) == 1:
                    models.append(
                        {'model_type': detector.background[0],
                         'prefix': 'bkgd_'})
                else:
                    for model in detector.background:
                        models.append(
                            {'model_type': model, 'prefix': f'{model}_'})
            models.append({'model_type': 'gaussian'})
            self.logger.debug('Fitting mean spectrum')
            result = FitProcessor.run(
                data=[PipelineData(name='signal', data=masked_sum),
                      PipelineData(name='coordinates', data=x)],
                config={'models': models, 'method': 'trf'},
                **self.run_config)

            # Calculate / manually select diffraction volume length
            detector.dvl = float(
               result.best_values['sigma'][0]*self.config.sigma_to_dvl_factor -
               self.config.sample_thickness)
            detector.fit_amplitude = float(result.best_values['amplitude'][0])
            detector.fit_center = float(
                scan_center + result.best_values['center'][0])
            detector.fit_sigma = float(result.best_values['sigma'][0])
            if self.config.measurement_mode == 'manual':
                if self.interactive:
                    _, _, dvl_bounds = select_mask_1d(
                        masked_sum, x=x,
                        preselected_index_ranges=[
                            (index_nearest(x, -0.5*detector.dvl),
                             index_nearest(x, 0.5*detector.dvl))],
                        title=('Diffraction volume length'),
                        xlabel=('Beam direction (offset from scan "center")'),
                        ylabel='Normalized intensity (-)',
                        min_num_index_ranges=1, max_num_index_ranges=1,
                        interactive=self.interactive)
                    dvl_bounds = dvl_bounds[0]
                    detector.dvl = abs(x[dvl_bounds[1]] - x[dvl_bounds[0]])
                else:
                    self.logger.warning(
                        'Cannot manually indicate DVL when running CHAP '
                        'non-interactively. Using default DVL calcluation '
                        'instead.')

            if self.interactive or self.save_figures:
                # Third party modules
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots()
                ax.set_title(f'Diffraction Volume ({detector.get_id()})')
                ax.set_xlabel('Beam direction (offset from scan "center")')
                ax.set_ylabel('Normalized intensity (-)')
                ax.plot(x, masked_sum, label='Sum of masked data')
                ax.plot(x, masked_max, label='Maximum of masked data')
                ax.plot(x, result.best_fit[0], label='Gaussian fit (to sum)')
                ax.axvspan(
                    result.best_values['center'][0]- 0.5*detector.dvl,
                    result.best_values['center'][0] + 0.5*detector.dvl,
                    color='gray', alpha=0.5,
                    label=
                        f'diffraction volume ({self.config.measurement_mode})')
                ax.legend()
                plt.figtext(
                    0.5, 0.95,
                    f'Diffraction volume length: {detector.dvl:.2f}',
                    fontsize='x-large',
                    horizontalalignment='center',
                    verticalalignment='bottom')
                if self.save_figures:
                    fig.tight_layout(rect=(0, 0, 1, 0.95))
                    self._figures.append((
                        fig_to_iobuf(fig), f'{detector.get_id()}_dvl'))
                if self.interactive:
                    plt.show()
                plt.close()

        if self._figures:
            return self.config.model_dump(), PipelineData(
                name=self.__name__, data=self._figures,
                schema='common.write.ImageWriter')
        return self.config.model_dump()


class HKLProcessor(_BaseStrainProcessor):
    """Processor that plots the HKLs for a given material against the
    calibrated energy channels.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCACalibrationConfig`. Only the
        materials field is actually used, the others are ignored.
    :vartype config: dict
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the energy/2&theta calibration step.
    :vartype detector_config: dict, optional
    """

    pipeline_fields: dict = Field(
        default = {
            'config': 'edd.models.MCACalibrationConfig',
            'detector_config': {
                'schema': ['edd.models.MCAEnergyCalibrationConfig',
                           'edd.models.MCATthCalibrationConfig',
                           'edd.models.MCADetectorConfig'],
                'merge_key_paths': {'key_path': 'detectors/id', 'type': int}},
        },
        init_var=True)
    config: Optional[MCACalibrationConfig] = MCACalibrationConfig()
    detector_config: MCADetectorConfig
    lower_cutoff: Optional[confloat(ge=0, allow_inf_nan=False)] = 25
    upper_cutoff: Optional[confloat(gt=0, allow_inf_nan=False)] = 200

    @model_validator(mode='before')
    @classmethod
    def validate_hklprocessor_before(cls, data):
        """Validate the `HKLProcessor` class attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            detector_config['processor_type'] = 'calibration'
            data['detector_config'] = detector_config
        return data

    def process(self, data):
        """Plot the HKLs for a given material against the calibrated
        energy channels.

        :param data: Input data.
        :type data: list[PipelineData]
        :return: List of byte stream representions of Matplotlib
            figures.
        :rtype: PipelineData
        """
        # Check for available detectors
        if not self.detector_config.detectors:
            raise RuntimeError('No calibrated detectors')

        # Compute the detector bin energies and plot the HKLs
        self._mean_data = len(self.detector_config.detectors) * [None]
        for i, detector in enumerate(self.detector_config.detectors):
            detector_id = detector.get_id()
            if detector.energy_calibration_coeffs is None:
                raise ValueError('Missing energy calibration coefficients for '
                                 f'detector {detector_id}')

            # Get the energies
            self._energies.append(detector.energies)

            # Adjust material properties as needed and plot the HKLs
            _, buf =  self._adjust_material_props(
                self.config.materials, i)
            if self.save_figures:
                self._figures.append((
                    buf, f'{detector_id}_material_hkls'))

        if self._figures:
            return PipelineData(
                name=self.__name__, data=self._figures,
                schema='common.write.ImageWriter')
        return None



class LatticeParameterRefinementProcessor(_BaseStrainProcessor):
    """Processor to get a refined estimate for a sample's lattice
    parameters.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.StrainAnalysisConfig`.
    :vartype config: dict, optional
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the raw detector data merged with
        that of the energy/2&theta calibration step.
    :vartype detector_config: dict, optional
    """

    pipeline_fields: dict = Field(
        default = {
            'config': 'edd.models.StrainAnalysisConfig',
            'detector_config': {
                'schema': 'edd.models.MCADetectorConfig',
                'merge_key_paths': {'key_path': 'detectors/id', 'type': int}},
        },
        init_var=True)
    config: Optional[StrainAnalysisConfig] = StrainAnalysisConfig()
    detector_config: MCADetectorConfig

    @model_validator(mode='before')
    @classmethod
    def validate_latticeparameterrefinementprocessor_before(cls, data):
        """Validate the `LatticeParameterRefinementProcessor` class
        attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            detector_config['processor_type'] = 'strainanalysis'
            data['detector_config'] = detector_config
        return data

    def process(self, data):
        """Given a strain analysis configuration, return a copy
        containing refined values for the materials' lattice
        parameters.

        :param data: Input data.
        :type data: list[PipelineData]
        :raises RuntimeError: Unable to refine the lattice parameters.
        :return: Strain analysis configuration with the refined
            lattice parameter configuration and, optionally, a list of
            byte stream representions of Matplotlib figures.
        :rtype: dict or dict, PipelineData
        """
        # Local modules
        from CHAP.utils.general import list_to_string

        # Load the pipeline input data
        nxroot = self.get_nxroot(self.get_data(data))

        # Load the detector data
        nxentry = self.get_default_nxentry(nxroot)
        nxdata = nxentry[nxentry.default]

        # Load the validated calibration detector configurations
        calibration_detector_config = self.get_data(
            data, schema='edd.models.MCATthCalibrationConfig')
        calibration_detectors = [
            MCADetectorCalibration(**d)
            for d in calibration_detector_config.get('detectors', [])]
        calibration_detector_ids = [d.get_id() for d in calibration_detectors]

        # Check for available raw detector data and for the available
        # calibration data
        if not self.detector_config.detectors:
            self.detector_config.detectors = [
                MCADetectorStrainAnalysis(
                    id=id_, processor_type='strainanalysis')
                for id_ in nxentry.detector_ids]
            self.detector_config.update_detectors()
        skipped_detectors = []
        sskipped_detectors = []
        detectors = []
        for detector in self.detector_config.detectors:
            detector_id = detector.get_id()
            if detector_id not in nxdata:
                skipped_detectors.append(detector_id)
            elif detector_id not in calibration_detector_ids:
                sskipped_detectors.append(detector_id)
            else:
                raw_detector_data = nxdata[detector_id].nxdata
                if raw_detector_data.ndim != 2:
                    self.logger.warning(
                        f'Skipping detector {detector_id} (Illegal data shape '
                        f'{raw_detector_data.shape})')
                elif raw_detector_data.sum():
                    for k, v in nxdata[detector_id].attrs.items():
                        detector.attrs[k] = v.nxdata
                    if self.config.abs_height_cutoff is not None:
                        detector.abs_height_cutoff = \
                            self.config.abs_height_cutoff
                    if self.config.rel_height_cutoff is not None:
                        detector.rel_height_cutoff = \
                            self.config.rel_height_cutoff
                    detector.add_calibration(
                        calibration_detectors[
                            int(calibration_detector_ids.index(detector_id))])
                    detectors.append(detector)
                else:
                    self.logger.warning(
                        f'Skipping detector {detector_id} (zero intensity)')
        if len(skipped_detectors) == 1:
            self.logger.warning(
                f'Skipping detector {skipped_detectors[0]} '
                '(no raw data)')
        elif skipped_detectors:
            skipped_detectors = [int(d) for d in skipped_detectors]
            self.logger.warning(
                'Skipping detectors '
                f'{list_to_string(skipped_detectors)} (no raw data)')
        if len(sskipped_detectors) == 1:
            self.logger.warning(
                f'Skipping detector {sskipped_detectors[0]} '
                '(no calibration data)')
        elif sskipped_detectors:
            skipped_detectors = [int(d) for d in sskipped_detectors]
            self.logger.warning(
                'Skipping detectors '
                f'{list_to_string(skipped_detectors)} (no calibration data)')
        self.detector_config.detectors = detectors
        if not self.detector_config.detectors:
            raise ValueError('No valid data or unable to match an available '
                             'calibrated detector for the strain analysis')

        # Load the raw MCA data and compute the detector bin energies
        # and the mean spectra
        self._setup_detector_data(
            nxentry[nxentry.default], strain_analysis_config=self.config)

        # Apply the energy mask
        self._apply_energy_mask()

        # Get the mask and HKLs used in the strain analysis
        self._get_mask_hkls()

        # Apply the combined energy ranges mask
        self._apply_combined_mask()

        # Get and subtract the detector baselines
        self._subtract_baselines()

        # Get the refined values for the material properties
        self._refine_lattice_parameters()

        # Return the lattice parameter refinement from visual inspection
        if self._figures:
            return self.config.model_dump(), PipelineData(
                name=self.__name__, data=self._figures,
                schema='common.write.ImageWriter')
        return self.config.model_dump()

    def _refine_lattice_parameters(self):
        """Update the strain analysis configuration with the refined
        values for the material properties.
        """
        # Local modules
        from CHAP.edd.models import MaterialConfig

        names = []
        sgnums = []
        lattice_parameters = []
        for i, detector in enumerate(self.detector_config.detectors):
            materials, buf =  self._adjust_material_props(
                self.config.materials, i)
            for m in materials:
                if m.material_name in names:
                    lattice_parameters[names.index(m.material_name)].append(
                        m.lattice_parameters)
                else:
                    names.append(m.material_name)
                    sgnums.append(m.sgnum)
                    lattice_parameters.append([m.lattice_parameters])
            if self.save_figures:
                self._figures.append((
                    buf, f'{detector.get_id()}_lp_refinement_material_config'))
        refined_materials = []
        for name, sgnum, lat_params in zip(names, sgnums, lattice_parameters):
            if lat_params:
                refined_materials.append(MaterialConfig(
                    material_name=name, sgnum=sgnum,
                    lattice_parameters=np.asarray(lat_params).mean(axis=0)))
            else:
                refined_materials.append(MaterialConfig(
                    material_name=name, sgnum=sgnum,
                    lattice_parameters=lat_params))
        self.config.materials = refined_materials

#        """
#        Method: given
#        a scan of a material, fit the peaks of each MCA spectrum for a
#        given detector. Based on those fitted peak locations,
#        calculate the lattice parameters that would produce them.
#        Return the averaged value of the calculated lattice parameters
#        across all spectra.
#        """
#        # Get the interplanar spacings measured for each fit HKL peak
#        # at the spectrum averaged over every point in the map to get
#        # the refined estimate for the material's lattice parameter
#        uniform_fit_centers = uniform_results['centers']
#        uniform_best_fit = uniform_results['best_fits']
#        unconstrained_fit_centers = unconstrained_results['centers']
#        unconstrained_best_fit = unconstrained_results['best_fits']
#        d_uniform = get_peak_locations(
#            np.asarray(uniform_fit_centers), detector.tth_calibrated)
#        d_unconstrained = get_peak_locations(
#            np.asarray(unconstrained_fit_centers), detector.tth_calibrated)
#        a_uniform = float((rs * d_uniform).mean())
#        a_unconstrained = rs * d_unconstrained
#        self.logger.warning(
#            'Lattice parameter refinement assumes cubic lattice')
#        self.logger.info(
#            'Refined lattice parameter from uniform fit over averaged '
#            f'spectrum: {a_uniform}')
#        self.logger.info(
#            'Refined lattice parameter from unconstrained fit over averaged '
#            f'spectrum: {a_unconstrained}')
#
#        if interactive or save_figures:
#            # Third party modules
#            import matplotlib.pyplot as plt
#
#            fig, ax = plt.subplots(figsize=(11, 8.5))
#            ax.set_title(
#                f'Detector {detector.get_id()}: Lattice Parameter Refinement')
#            ax.set_xlabel('Detector energy (keV)')
#            ax.set_ylabel('Mean intensity (counts)')
#            ax.plot(energies, mean_intensity, 'k.', label='MCA data')
#            ax.plot(energies, uniform_best_fit, 'r', label='Best uniform fit')
#            ax.plot(
#                energies, unconstrained_best_fit, 'b',
#                label='Best unconstrained fit')
#            ax.legend()
#            for i, loc in enumerate(peak_locations):
#                ax.axvline(loc, c='k', ls='--')
#                ax.text(loc, 1, str(hkls_fit[i])[1:-1],
#                              ha='right', va='top', rotation=90,
#                              transform=ax.get_xaxis_transform())
#            if save_figures:
#                fig.tight_layout()#rect=(0, 0, 1, 0.95))
#                figfile = os.path.join(
#                    outputdir, f'{detector.get_id()}_lat_param_fits')
#                plt.savefig(figfile)
#                self.logger.info(f'Saved figure to {figfile}')
#            if interactive:
#                plt.show()
#
#        return [
#            a_uniform, a_uniform, a_uniform, 90., 90., 90.]


class MCAEnergyCalibrationProcessor(_BaseEddProcessor):
    """Processor to return parameters for linearly transforming MCA
    channel indices to energies (in keV). Procedure: provide a
    spectrum from the MCA element to be calibrated and the theoretical
    location of at least one peak present in that spectrum (peak
    locations must be given in keV). It is strongly recommended to use
    the location of fluorescence peaks whenever possible, _not_
    diffraction peaks, as this Processor does not account for
    2&theta.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCAEnergyCalibrationConfig`.
    :vartype config: dict, optional
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the raw detector data.
    :vartype detector_config: dict, optional
    :ivar remove: Flag to remove the :class:`~CHAP.common.SpecReader`
         input entry in `data', defaults to `True`.
    :vartype remove: bool, optional
    """

    pipeline_fields: dict = Field(
        default = {
            'config': 'edd.models.MCAEnergyCalibrationConfig',
            'detector_config': {
                'schema': ['edd.models.MCAEnergyCalibrationConfig',
                           'edd.models.MCADetectorConfig'],
                'merge_key_paths': {
                    'key_path': 'detectors/id',
                    'merge_source_only': 'incl_listed_detectors_only',
                    'type': int}},
        },
        init_var=True)
    config: Optional[MCAEnergyCalibrationConfig] = MCAEnergyCalibrationConfig()
    detector_config: MCADetectorConfig
    remove: Optional[bool] = True

    _peak_fit_results: dict = PrivateAttr(default={})

    @model_validator(mode='before')
    @classmethod
    def validate_mcaenergycalibrationprocessor_before(cls, data):
        """Validate the `MCAEnergyCalibrationProcessor` class
        attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            detector_config['processor_type'] = 'calibration'
            if 'incl_listed_detectors_only' not in detector_config:
                detector_config['incl_listed_detectors_only'] = True
            data['detector_config'] = detector_config
        return data

    def process(self, data):
        """For each detector in the
        :class:`~CHAP.edd.models.MCAEnergyCalibrationConfig` provided
        with `data` or through the processors `config` attribute, fit
        the specified peaks in the MCA spectrum. Using the difference
        between the provided peak locations and the fit centers of
        those peaks, compute the correction coefficients to convert
        uncalibrated MCA channel energies to calibrated channel
        energies. For each detector, set `energy_calibration_coeffs` in
        the calibration config and return the updated configuration.

        :param data: Input data.
        :type data: list[PipelineData]
        :return: Dictionary representing the energy-calibrated
            version of the calibrated configuration and a list of
            byte stream representions of Matplotlib figures.
        :rtype: dict, PipelineData
        """
        # Third party modules
        from json import loads

        # Load the detector data
        # FIX input a numpy and create/use NXobject to numpy proc
        # FIX right now spec info is lost in output yaml, add to it?
        nxentry = self.get_default_nxentry(
            self.get_data(data, remove=self.remove))

        # Check for available detectors and validate the raw detector
        # configuration
        raw_detector_config = DetectorConfig(**loads(str(nxentry.detectors)))
        raw_detector_ids = [d.get_id() for d in raw_detector_config.detectors]
        if not self.detector_config.detectors:
            self.detector_config.detectors = [
                MCADetectorCalibration(
                    **d.model_dump(), processor_type='calibration')
                for d in raw_detector_config.detectors]
            self.detector_config.update_detectors()
        else:
            skipped_detectors = []
            detectors = []
            for detector in self.detector_config.detectors:
                for raw_detector in raw_detector_config.detectors:
                    if detector.get_id() == raw_detector.get_id():
                        for k, v in raw_detector.attrs.items():
                            if k not in detector.attrs:
                                if isinstance(v, list):
                                    detector.attrs[k] = np.asarray(v)
                                else:
                                    detector.attrs[k] = v
                        detector.energy_mask_ranges = None
                        detectors.append(detector)
                        break
                else:
                    skipped_detectors.append(detector.get_id())
            if len(skipped_detectors) == 1:
                self.logger.warning(
                    f'Skipping detector {skipped_detectors[0]} '
                    '(no raw data)')
            elif skipped_detectors:
                # Local modules
                from CHAP.utils.general import list_to_string

                skipped_detectors = [int(d) for d in skipped_detectors]
                self.logger.warning(
                    'Skipping detectors '
                    f'{list_to_string(skipped_detectors)} (no raw data)')
            self.detector_config.detectors = detectors
        if not self.detector_config.detectors:
            raise ValueError(
                'No raw data for the requested calibration detectors)')

        # Load the raw MCA data and compute the detector bin energies
        # and the mean spectra
        self._setup_detector_data(
            nxentry, available_detector_ids=raw_detector_ids,
            max_energy_kev=self.config.max_energy_kev)

        # Apply the energy mask
        self._apply_energy_mask()

        # Get the mask used in the energy calibration
        self._get_mask()

        # Apply the combined energy ranges mask
        self._apply_combined_mask()

        # Get and subtract the detector baselines
        self._subtract_baselines()

        # Calibrate detector channel energies based on fluorescence
        # peaks
        self._calibrate()

        # Combine the calibration and detector configuration
        # and move default detector fields to the detector attrs
        for d in self.detector_config.detectors:
            d.energy_mask_ranges = None
            d.attrs['default_fields'] = {
                k:v.default for k, v in d.model_fields.items()
                if (k != 'attrs' and (k not in d.model_fields_set
                                      or v.default == getattr(d, k)))}
        configs = {
            **self.config.model_dump(),
            'detectors': [d.model_dump(exclude_defaults=True)
                          for d in self.detector_config.detectors]}
        # Add the fit results to the detector fields
        for i, d in enumerate(self.detector_config.detectors):
            configs['detectors'][i].update(
                {'peak_fit_results': self._peak_fit_results[d.get_id()]})
        if self._figures:
            return configs, PipelineData(
                name=self.__name__, data=self._figures,
                schema='common.write.ImageWriter')
        return configs

    def _get_mask(self):
        """Get the mask used in the energy calibration."""
        # Local modules
        from CHAP.utils.general import select_mask_1d

        for mean_data, detector in zip(
                self._mean_data, self.detector_config.detectors):
            # Interactively adjust the mask used in the energy
            # calibration
            buf, _, detector.mask_ranges = select_mask_1d(
                mean_data, preselected_index_ranges=detector.get_mask_ranges(),
                title=f'Mask for detector {detector.get_id()}',
                xlabel='Detector Channel (-)',
                ylabel='Intensity (counts)',
                min_num_index_ranges=1, interactive=self.interactive,
                return_buf=self.save_figures)
            self.logger.debug(
                f'mask_ranges for detector {detector.get_id()}:'
                f' {detector.mask_ranges}')
            if self.save_figures:
                self._figures.append((
                    buf, f'{detector.get_id()}_energy_calibration_mask'))
            if not detector.mask_ranges:
                raise ValueError(
                    'No value provided for mask_ranges. Provide it in '
                    'the energy calibration configuration, or re-run '
                    'the pipeline with the interactive flag set.')

    def _calibrate(self):
        """Return the energy calibration configuration dictionary
        after calibrating the energy_calibration_coeffs (a, b, and c)
        for quadratically converting the current detector's MCA
        channels to bin energies.

        :return: Updated energy calibration configuration.
        :rtype: dict
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )

        # Local modules
        from CHAP.utils.fit import FitProcessor
        from CHAP.utils.general import index_nearest

        max_peak_energy = self.config.peak_energies[
            self.config.max_peak_index]
        peak_energies = list(np.sort(self.config.peak_energies))
        max_peak_index = peak_energies.index(max_peak_energy)

        for energies, mask, mean_data, (low, _), detector in zip(
                self._energies, self._masks, self._mean_data,
                self._mask_index_ranges, self.detector_config.detectors):

            id_ = detector.get_id()

            self.logger.info(f'Calibrating detector {id_}')

            bins = low + np.arange(energies.size, dtype=np.int16)

            # Get the intial peak positions for fitting
            input_indices = [low + index_nearest(energies, energy)
                             for energy in peak_energies]
            buf, initial_peak_indices = self._get_initial_peak_positions(
                mean_data*np.asarray(mask).astype(np.int32), low,
                detector.get_mask_ranges(), input_indices, max_peak_index, id_,
                return_buf=self.save_figures)
            if self.save_figures:
                self._figures.append(
                    (buf, f'{id_}_energy_calibration_initial_peak_positions'))

            # Construct the fit model and perform the fit
            models = []
            if detector.background is not None:
                if len(detector.background) == 1:
                    models.append(
                        {'model_type': detector.background[0],
                         'prefix': 'bkgd_'})
                else:
                    for model in detector.background:
                        models.append(
                            {'model_type': model, 'prefix': f'{model}_'})
            models.append(
                {'model_type': 'multipeak', 'centers': initial_peak_indices,
                 'centers_range': detector.centers_range,
                 'fwhm_min': detector.fwhm_min,
                 'fwhm_max': detector.fwhm_max})
            self.logger.debug('Fitting spectrum')
            mean_data_fit = FitProcessor.run(
                data=[PipelineData(name='signal', data=mean_data[mask]),
                      PipelineData(name='coordinates', data=bins[mask])],
                config={'models': models, 'method': 'trf'},
                **self.run_config)

            # Extract the fit results for the peaks
            fit_peak_amplitudes = np.asarray([
                mean_data_fit.best_values[f'peak{i+1}_amplitude'][0]
                for i in range(len(initial_peak_indices))])
            self.logger.debug(f'Fit peak amplitudes: {fit_peak_amplitudes}')
            fit_peak_indices = np.asarray([
                mean_data_fit.best_values[f'peak{i+1}_center'][0]
                for i in range(len(initial_peak_indices))])
            self.logger.debug(f'Fit peak center indices: {fit_peak_indices}')
            fit_peak_sigmas = np.asarray([
                mean_data_fit.best_values[f'peak{i+1}_sigma'][0]
                for i in range(len(initial_peak_indices))])
            self.logger.debug(f'Fit peak sigmas: {fit_peak_sigmas}')

            # FIX for now stick with a linear energy correction
            energy_fit = FitProcessor.run(
                data=[PipelineData(name='signal', data=peak_energies),
                      PipelineData(name='coordinates', data=fit_peak_indices)],
                config={'models': [{'model_type': 'linear'}]},
                **self.run_config)
            a = 0.0
            b = float(energy_fit.best_values['slope'][0])
            c = float(energy_fit.best_values['intercept'][0])
            detector.energy_calibration_coeffs = [a, b, c]
            delta_energy = self.config.max_energy_kev/detector.num_bins
            if not 0.95*delta_energy*0.95 < b < 1.05*delta_energy:
                self.logger.warning(
                    f'Calibrated slope ({b}) is outside the 5% tolerance '
                    'of the detector input value (max_energy_kev/num_bins '
                    f'= {delta_energy}.)')

            # Reference plot to visualize the fit results:
            if self.interactive or self.save_figures:
                # Third part modules
                import matplotlib.pyplot as plt

                bins_masked = bins[mask]
                fig, axs = plt.subplots(1, 2, figsize=(11, 4.25))
                fig.suptitle(f'Detector {id_} energy calibration')
                # Left plot: raw MCA data and best fit of peaks
                axs[0].set_title('MCA spectrum peak fit')
                axs[0].set_xlabel('Detector Channel (-)')
                axs[0].set_ylabel('Intensity (counts)')
                axs[0].plot(
                    bins_masked, mean_data[mask], 'b.', label='MCA data')
                axs[0].plot(
                    bins_masked, mean_data_fit.best_fit[0], 'r',
                    label='Best fit')
                axs[0].plot(
                    bins_masked, mean_data_fit.residual[0], 'g',
                    label='Residual')
                axs[0].legend()
                # Right plot: linear fit of theoretical peak energies vs
                # fit peak locations
                axs[1].set_title(
                    'Detector energy vs. detector channel')
                axs[1].set_xlabel('Detector Channel (-)')
                axs[1].set_ylabel('Detector Energy (keV)')
                axs[1].plot(
                    fit_peak_indices, peak_energies, c='b', marker='o',
                    ms=6, mfc='none', ls='', label='Initial peak positions')
                axs[1].plot(
                    bins_masked, b*bins_masked + c, 'r',
                    label=f'Best linear fit:\nm = {b:.5f} $keV$/channel\n'
                          f'b = {c:.5f} $keV$')
                axs[1].set_ylim(
                    (None, 1.2*axs[1].get_ylim()[1]-0.2*axs[1].get_ylim()[0]))
                axs[1].legend()
                ax2 = axs[1].twinx()
                ax2.set_ylabel('Residual (keV)', color='g')
                ax2.tick_params(axis='y', labelcolor='g')
                ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax2.plot(
                    fit_peak_indices, peak_energies-energy_fit.best_fit[0],
                    c='g', marker='o', ms=6, ls='', label='Residual')
                ax2.set_ylim((None, 2*ax2.get_ylim()[1]-ax2.get_ylim()[0]))
                ax2.legend()
                fig.tight_layout()

                if self.save_figures:
                    self._figures.append(
                        (fig_to_iobuf(fig), f'{id_}_energy_calibration_fit'))
                if self.interactive:
                    plt.show()
                plt.close()

            # Collect the fit results for the peaks
            # FIX assume Gaussian peaks for now and a=0
            self._peak_fit_results[id_] = {
                'heights': (fit_peak_amplitudes /
                            (np.sqrt(2*np.pi)*fit_peak_sigmas)).tolist(),
                'centers': (b*fit_peak_indices + c).tolist(),
                'fwhm': (b*fit_peak_sigmas*np.sqrt(8*np.log(2))).tolist(),
                'independent_dimension': {
                    'name': 'Energy', 'unit': '-'},
            }

    def _get_initial_peak_positions(
            self, y, low, index_ranges, input_indices, input_max_peak_index,
            detector_id, reset_flag=0, return_buf=False):
        # Third party modules
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        def _change_fig_title(title):
            """Change the figure title."""
            if fig_title:
                fig_title[0].remove()
                fig_title.pop()
            fig_title.append(plt.figtext(*title_pos, title, **title_props))

        def _change_error_text(error=''):
            """Change the error text."""
            if error_texts:
                error_texts[0].remove()
                error_texts.pop()
            error_texts.append(plt.figtext(*error_pos, error, **error_props))

        def reset(event):
            """Callback function for the "Reset" button."""
            peak_indices.clear()
            plt.close()

        def confirm(event):
            """Callback function for the "Confirm" button."""
            if error_texts:
                error_texts[0].remove()
                error_texts.pop()
            plt.close()

        def on_close(event):
            """Callback function to disconnect and remove all widgets."""
            # Disconnect all widget callbacks when figure is closed
            reset_btn.disconnect(reset_cid)
            confirm_btn.disconnect(confirm_cid)

            # ... and remove the buttons before returning the figure
            reset_btn.ax.remove()
            confirm_btn.ax.remove()


        def find_peaks(min_height=0.05, min_width=5, tolerance=10):
            """Find the peaks.

            :param min_height: Minimum peak height in search, defaults
                to `0.05`.
            :type min_height: float, optional
            :param min_width: Minimum peak width in search, defaults
                to `5`.
            :type min_width: float, optional
            :param tolerance: Tolerance in peak index in channels for
                finding matching peaks, defaults to `10`.
            :type tolerance: int, optional
            :return: Peak indices.
            :rtype: list[int]
            """
            # Third party modules
            from scipy.signal import find_peaks as find_peaks_scipy

            # Find peaks
            peaks = find_peaks_scipy(y, height=min_height,
                prominence=0.05*y.max(), width=min_width)
            #available_peak_indices = list(peaks[0])
            available_peak_indices = [low + i for i in peaks[0]]
            max_peak_index = np.asarray(peaks[1]['peak_heights']).argmax()
            ratio = (available_peak_indices[max_peak_index]
                     / input_indices[input_max_peak_index])
            peak_indices = [-1]*num_peak
            peak_indices[input_max_peak_index] = \
                    available_peak_indices[max_peak_index]
            available_peak_indices.pop(max_peak_index)
            for i, input_index in enumerate(input_indices):
                if i != input_max_peak_index:
                    index_guess = int(input_index * ratio)
                    min_error = np.inf
                    best_index = -1
                    for index in available_peak_indices.copy():
                        error = abs(index_guess-index)
                        if error < tolerance and error < min_error:
                            best_index = index
                            min_error = error
                    if best_index < 0:
                        best_index = index_guess
                    else:
                        available_peak_indices.remove(best_index)
                    peak_indices[i] = best_index
            return peak_indices

        def select_peaks():
            """Manually select initial peak indices."""
            peak_indices = []
            while len(set(peak_indices)) < num_peak:
                error_text = ''
                _change_fig_title(f'Select {num_peak} peak positions')
                peak_indices = [
                    int(pt[0]) for pt in plt.ginput(num_peak, timeout=30)]
                if len(set(peak_indices)) < num_peak:
                    error_text = f'Choose {num_peak} unique position'
                    peak_indices.clear()
                outside_indices = []
                for index in peak_indices:
                    if not any(l <= index <= u for l, u in index_ranges):
                        outside_indices.append(index)
                if len(outside_indices) == 1:
                    error_text = \
                        f'Index {outside_indices[0]} outside of selection ' \
                        f'region ({index_ranges}), try again'
                    peak_indices.clear()
                elif outside_indices:
                    error_text = \
                        f'Indices {outside_indices} outside of selection ' \
                        'region, try again'
                    peak_indices.clear()
                if not peak_indices:
                    plt.close()
                    fig, ax = plt.subplots(figsize=(11, 8.5))
                    ax.set_xlabel('Detector Channel (-)', fontsize='x-large')
                    ax.set_ylabel('Intensity (counts)', fontsize='x-large')
                    ax.set_xlim(index_ranges[0][0], index_ranges[-1][1])
                    fig.subplots_adjust(bottom=0.0, top=0.85)
                    ax.plot(low + np.arange(y.size), y, color='k')
                    fig.subplots_adjust(bottom=0.2)
                    _change_error_text(error_text)
                plt.draw()
            return peak_indices

        peak_indices = []
        fig_title = []
        error_texts = []

        y = np.asarray(y)
        if detector_id is None:
            detector_id = ''
        elif not reset_flag:
            detector_id = f' on detector {detector_id}'
        num_peak = len(input_indices)

        # Setup the Matplotlib figure
        title_pos = (0.5, 0.95)
        title_props = {'fontsize': 'xx-large', 'horizontalalignment': 'center',
                       'verticalalignment': 'bottom'}
        error_pos = (0.5, 0.90)
        error_props = {'fontsize': 'x-large', 'horizontalalignment': 'center',
                       'verticalalignment': 'bottom'}
        selected_peak_props = {
            'color': 'red', 'linestyle': '-', 'linewidth': 2,
            'marker': 10, 'markersize': 10, 'fillstyle': 'full'}

        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.plot(low + np.arange(y.size), y, color='k')
        ax.set_xlabel('Detector Channel (-)', fontsize='x-large')
        ax.set_ylabel('Intensity (counts)', fontsize='x-large')
        ax.set_xlim(index_ranges[0][0], index_ranges[-1][1])
        fig.subplots_adjust(bottom=0.0, top=0.85)

        if not self.interactive:

            peak_indices += find_peaks()

            for index in peak_indices:
                ax.axvline(index, **selected_peak_props)
            _change_fig_title('Initial peak positions from peak finding '
                             f'routine{detector_id}')

        else:

            fig.subplots_adjust(bottom=0.2)

            # Get initial peak indices
            if not reset_flag:
                peak_indices += find_peaks()
                _change_fig_title('Initial peak positions from peak finding '
                                 f'routine{detector_id}')
            if peak_indices:
                for index in peak_indices:
                    if not any(l <= index <= u for l, u in index_ranges):
                        peak_indices.clear()
                        break
            if not peak_indices:
                peak_indices += select_peaks()
                _change_fig_title(
                    'Selected initial peak positions{detector_id}')

            for index in peak_indices:
                ax.axvline(index, **selected_peak_props)

            # Setup "Reset" button
            if not reset_flag:
                reset_btn = Button(
                    plt.axes([0.1, 0.05, 0.15, 0.075]), 'Manually select')
            else:
                reset_btn = Button(
                    plt.axes([0.1, 0.05, 0.15, 0.075]), 'Reset')
            reset_cid = reset_btn.on_clicked(reset)

            # Setup "Confirm" button
            confirm_btn = Button(
                plt.axes([0.75, 0.05, 0.15, 0.075]), 'Confirm')
            confirm_cid = confirm_btn.on_clicked(confirm)

            # Connect the close event callback to the canvas
            fig.canvas.mpl_connect('close_event', on_close)

            plt.show()

        if return_buf:
            fig_title[0].set_in_layout(True)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            buf = fig_to_iobuf(fig)
        else:
            buf = None
        plt.close()

        if self.interactive and len(peak_indices) != num_peak:
            reset_flag += 1
            return self._get_initial_peak_positions(
                y, low, index_ranges, input_indices, input_max_peak_index,
                detector_id, reset_flag=reset_flag, return_buf=return_buf)
        return buf, peak_indices


class MCATthCalibrationProcessor(_BaseEddProcessor):
    """Processor to calibrate the 2&theta angle and fine tune the
    energy calibration coefficients for an EDD experimental setup.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCATthCalibrationConfig`.
    :vartype config: dict, optional
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the raw detector data merged with
        that of the energy calibration step..
    :vartype detector_config: dict, optional
    """

    pipeline_fields: dict = Field(
        default = {
            'config': ['edd.models.MCAEnergyCalibrationConfig',
                       'edd.models.MCATthCalibrationConfig'],
            'detector_config': {
                'schema': ['edd.models.MCAEnergyCalibrationConfig',
                           'edd.models.MCATthCalibrationConfig',
                           'edd.models.MCADetectorConfig'],
                'merge_key_paths': {'key_path': 'detectors/id', 'type': int}},
        },
        init_var=True)
    config: MCATthCalibrationConfig
    detector_config: MCADetectorConfig

    _peak_fit_results: dict = PrivateAttr(default={})

    @model_validator(mode='before')
    @classmethod
    def validate_mcatthcalibrationprocessor_before(cls, data):
        """Validate the `MCATthCalibrationProcessor` class
        attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            detector_config['processor_type'] = 'calibration'
            data['detector_config'] = detector_config
        return data

    def process(self, data):
        """Return the calibrated 2&theta value and the fine tuned
        energy calibration coefficients to convert MCA channel
        indices to MCA channel energies.

        :param data: Input data.
        :type data: list[PipelineData]
        :raises RuntimeError: Invalid or missing input configuration.
        :return: Original configuration with the tuned values for
            2&theta and the linear correction parameters added and a
            list of byte stream representions of Matplotlib figures.
        :rtype: dict, PipelineData
        """
        # Third party modules
        from json import loads

        # Local modules
        from CHAP.utils.general import list_to_string

        # Load the detector data
        # FIX input a numpy and create/use NXobject to numpy proc
        # FIX right now spec info is lost in output yaml, add to it?
        nxentry = self.get_default_nxentry(self.get_data(data))

        # Check for available detectors and validate the raw detector
        # configuration
        if not self.detector_config.detectors:
            raise RuntimeError('No calibrated detectors')
        raw_detector_config = DetectorConfig(**loads(str(nxentry.detectors)))
        raw_detector_ids = [d.get_id() for d in raw_detector_config.detectors]
        skipped_detectors = []
        detectors = []
        for detector in self.detector_config.detectors:
            if detector.get_id() in raw_detector_ids:
                raw_detector = raw_detector_config.detectors[
                    int(raw_detector_ids.index(detector.get_id()))]
                for k, v in raw_detector.attrs.items():
                    if k not in detector.attrs:
                        detector.attrs[k] = v
                detectors.append(detector)
            else:
                skipped_detectors.append(detector.get_id())
        if len(skipped_detectors) == 1:
            self.logger.warning(
                f'Skipping detector {skipped_detectors[0]} '
                '(no raw data)')
        elif skipped_detectors:
            skipped_detectors = [int(d) for d in skipped_detectors]
            self.logger.warning(
                'Skipping detectors '
                f'{list_to_string(skipped_detectors)} (no raw data)')
        skipped_detectors = []
        for i, detector in reversed(list(enumerate(detectors))):
            if detector.energy_calibration_coeffs is None:
                skipped_detectors.append(detector.get_id())
                detectors.pop(i)
            else:
#                detector.energy_calibration_mask_ranges = detector.mask_ranges
#                detector.mask_ranges = None
                if detector.tth_initial_guess is None:
                    detector.tth_initial_guess = self.config.tth_initial_guess
        if len(skipped_detectors) == 1:
            self.logger.warning(
                f'Skipping detector {skipped_detectors[0]} '
                '(no calibration data)')
        elif skipped_detectors:
            skipped_detectors = [int(d) for d in skipped_detectors]
            self.logger.warning(
                'Skipping detectors '
                f'{list_to_string(skipped_detectors)} (no calibration data)')
        self.detector_config.detectors = detectors
        if not self.detector_config.detectors:
            raise RuntimeError('No raw or calibrated detectors')

        # Load the raw MCA data and compute the detector bin energies
        # and the mean spectra
        self._setup_detector_data(
            nxentry, available_detector_ids=raw_detector_ids)

        # Apply the energy mask
        self._apply_energy_mask()

        # Select the initial tth value
        if self.interactive or self.save_figures:
            self._select_tth_init()

        # Get the mask used in the energy calibration
        self._get_mask_hkls()

        # Apply the combined energy ranges mask
        self._apply_combined_mask(self.config.calibration_method)

        # Get and subtract the detector baselines
        self._subtract_baselines()

        # Calibrate detector channel energies
        self._calibrate()

        # Combine the calibration and detector configuration
        # and move default detector fields to the detector attrs
        for d, p in zip(self.detector_config.detectors, self._peak_fit_info):
            d.mask_ranges = None
            d.attrs['default_fields'] = {
                k:v.default for k, v in d.model_fields.items()
                if (k != 'attrs' and (k not in d.model_fields_set
                                      or v.default == getattr(d, k)))}
            d.attrs['peak_fit_info'] = p
        configs = {
            **self.config.model_dump(),
            'detectors': [d.model_dump(exclude_defaults=True)
                          for d in self.detector_config.detectors]}

        # Add the fit results to the detector fields
        for i, d in enumerate(self.detector_config.detectors):
            configs['detectors'][i].update(
                {'peak_fit_results': self._peak_fit_results[d.get_id()]})
        if self._figures:
            return configs, PipelineData(
                name=self.__name__, data=self._figures,
                schema='common.write.ImageWriter')
        return configs

    def _calibrate(self):
        """Calibrate 2&theta to fine tune the energy calibration
        coefficients to convert MCA channel indices to MCA channel
        energies.

        :return: 2&theta calibration configuration.
        :rtype: dict
        """
        # Local modules
        from CHAP.edd.utils import (
            get_peak_locations,
            get_unique_hkls_ds_amps,
        )

        quadratic_energy_calibration = \
            self.config.quadratic_energy_calibration
        calibration_method = self.config.calibration_method

        for energies, mask, mean_data, (low, upp), detector in zip(
                self._energies, self._masks, self._mean_data,
                self._mask_index_ranges, self.detector_config.detectors):

            self.logger.info(f'Calibrating detector {detector.get_id()}')

            tth = detector.tth_initial_guess
            bins = low + np.arange(energies.size, dtype=np.int16)

            # Get the Bragg peak HKLs, lattice spacings and energies
            hkls, ds, _, material_names = get_unique_hkls_ds_amps(
                self.config.materials, tth_max=detector.tth_max,
                tth_tol=detector.tth_tol)
            hkls  = np.asarray([hkls[i] for i in detector.hkl_indices])
            ds  = np.asarray([ds[i] for i in detector.hkl_indices])
            material_names = [material_names[i] for i in detector.hkl_indices]
            e_bragg = get_peak_locations(ds, tth)
            self._peak_fit_info.append({
                'hkls': ['_'.join(map(str, hkl)) for hkl in hkls],
                'materials': material_names,
                'nominal_peak_centers': e_bragg.tolist()})

            # Perform the fit
            t0 = time()
            if calibration_method == 'direct_fit_bragg':
                results = self._direct_bragg_peak_fit(
                    energies, mean_data, bins, mask, detector,
                    e_bragg, tth, quadratic_energy_calibration)
            elif calibration_method == 'direct_fit_tth_ecc':
                results = self._direct_fit_tth_ecc(
                    energies, mean_data, bins, mask, detector, ds, e_bragg,
                    self.config.peak_energies, tth,
                    quadratic_energy_calibration)
            else:
                raise ValueError(
                    f'calibration_method {calibration_method} not implemented')
            self.logger.info(
                f'Fitting detector {detector.get_id()} took '
                f'{time()-t0:.3f} seconds')
            detector.tth_calibrated = results['tth']
            detector.energy_calibration_coeffs = \
                results['energy_calibration_coeffs']

            # Update the peak energies and the MCA channel energies
            # with the newly calibrated coefficients
            energies = detector.energies[low:upp]
            if calibration_method == 'direct_fit_tth_ecc':
                e_bragg = get_peak_locations(ds, detector.tth_calibrated)

            if self.interactive or self.save_figures:
                # Third party modules
                import matplotlib.pyplot as plt

                # Create the figure
                fig, axs = plt.subplots(2, 2, sharex='all', figsize=(11, 8.5))
                fig.suptitle(
                    f'Detector {detector.get_id()} 'r'2$\theta$ Calibration')

                # Upper left axes: best fit with calibrated peak centers
                axs[0,0].set_title(r'2$\theta$ Calibration Fits')
                axs[0,0].set_xlabel('Energy (keV)')
                axs[0,0].set_ylabel('Intensity (counts)')
                for i, e_peak in enumerate(e_bragg):
                    axs[0,0].axvline(e_peak, c='k', ls='--')
                    axs[0,0].text(
                        e_peak, 1, str(hkls[i])[1:-1], ha='right', va='top',
                        rotation=90, transform=axs[0,0].get_xaxis_transform())
                axs[0,0].plot(
                    energies[mask], mean_data[mask], marker='.', c='C2',
                    ms=3, ls='', label='MCA data')
                if quadratic_energy_calibration:
                    label = 'Peak fit using calibrated a, b, and c'
                else:
                    label = 'Peak fit using calibrated b and c'
                axs[0,0].plot(
                    energies[mask], results['best_fit'], c='C1',
                    label=label)
                axs[0,0].legend()

                # Lower left axes: fit residual
                axs[1,0].set_title('Fit Residuals')
                axs[1,0].set_xlabel('Energy (keV)')
                axs[1,0].set_ylabel('Residual (counts)')
                axs[1,0].plot(
                    energies[mask], results['residual'], c='C1', label=label)
                axs[1,0].legend()

                # Upper right axes: E vs strain for each fit
                strains = 1.e6 * results['strains']
                strain = np.mean(strains)
                axs[0,1].set_title('Peak Energy vs. Microstrain')
                axs[0,1].set_xlabel('Energy (keV)')
                axs[0,1].set_ylabel('Strain (\u03BC\u03B5)')
                axs[0,1].plot(
                    e_bragg, strains, marker='o', mfc='none', c='C1',
                    label='Peak strains')
                axs[0,1].axhline(
                    strain, ls='--', c='C1', label='Unweighted mean')
                axs[0,1].legend()

                # Lower right axes: theoretical E vs fitted E for all peaks
                a_fit, b_fit, c_fit = detector.energy_calibration_coeffs
                e_bragg_fit = results['e_bragg_fit']
                axs[1,1].set_title('Theoretical vs. Fitted Peak Energies')
                axs[1,1].set_xlabel('Energy (keV)')
                axs[1,1].set_ylabel('Energy (keV)')
                if calibration_method == 'direct_fit_tth_ecc':
                    e_ref = np.concatenate(
                        (self.config.peak_energies, e_bragg))
                    e_fit = np.concatenate((results['e_xrf_fit'], e_bragg_fit))
                else:
                    e_ref = e_bragg
                    e_fit = e_bragg_fit
                if quadratic_energy_calibration:
                    label = 'Quadratic fit'
                else:
                    label = 'Linear fit'
                label += f'\nTakeoff angle: {tth:.5f}'r'$^\circ$'
                if quadratic_energy_calibration:
                    label += f'\na = {a_fit:.5e} $keV$/channel$^2$'
                    label += f'\nb = {b_fit:.5f} $keV$/channel$'
                    label += f'\nc = {c_fit:.5f} $keV$'
                else:
                    label += f'\nm = {b_fit:.5f} $keV$/channel'
                    label += f'\nb = {c_fit:.5f} $keV$'
                axs[1,1].plot(
                    e_ref, e_ref, marker='o', mfc='none', ls='',
                    label='Theoretical peak positions')
                axs[1,1].plot(e_ref, e_fit, c='C1', label=label)
                axs[1,1].set_ylim(
                    (None,
                     1.2*axs[1,1].get_ylim()[1]-0.2*axs[1,1].get_ylim()[0]))
                axs[1,1].legend()
                ax2 = axs[1,1].twinx()
                ax2.set_ylabel('Residual (keV)', color='g')
                ax2.tick_params(axis='y', labelcolor='g')
                ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax2.plot(
                    e_ref, abs(e_ref-e_fit), c='g', marker='o', ms=6, ls='',
                    label='Residual')
                ax2.set_ylim((None, 2*ax2.get_ylim()[1]-ax2.get_ylim()[0]))
                ax2.legend()
                fig.tight_layout()

                if self.save_figures:
                    self._figures.append((
                        fig_to_iobuf(fig),
                        f'{detector.get_id()}_tth_calibration_fit'))
                if self.interactive:
                    plt.show()
                plt.close()

    def _direct_bragg_peak_fit(
            self, energies, mean_data, bins, mask, detector, e_bragg, tth,
            quadratic_energy_calibration):
        """Perform an unconstrained fit minimizing the residual on the
        Bragg peaks only for a given 2&theta.
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )
        from scipy.signal import find_peaks as find_peaks_scipy

        # Local modules
        from CHAP.utils.fit import FitProcessor
        from CHAP.utils.general import index_nearest

        # Get initial peak centers
        peaks = find_peaks_scipy(
            mean_data, width=5, height=0.005*mean_data.max())
        centers = list(peaks[0])
        centers = [bins[0] + centers[index_nearest(centers, c)]
                   for c in [index_nearest(energies, e) for e in e_bragg]]

        # Construct the fit model
        models = []
        if detector.background is not None:
            if len(detector.background) == 1:
                models.append(
                    {'model_type': detector.background[0], 'prefix': 'bkgd_'})
            else:
                for model in detector.background:
                    models.append({'model_type': model, 'prefix': f'{model}_'})
        if detector.backgroundpeaks is not None:
            backgroundpeaks = deepcopy(detector.backgroundpeaks)
            delta_energy = energies[1]-energies[0]
            if backgroundpeaks.centers_range is not None:
                backgroundpeaks.centers_range /= delta_energy
            if backgroundpeaks.fwhm_min is not None:
                backgroundpeaks.fwhm_min /= delta_energy
            if backgroundpeaks.fwhm_max is not None:
                backgroundpeaks.fwhm_max /= delta_energy
            backgroundpeaks.centers = [
                c/delta_energy for c in backgroundpeaks.centers]
            _, backgroundpeaks = FitProcessor.create_multipeak_model(
                backgroundpeaks)
            for peak in backgroundpeaks:
                peak.prefix = f'bkgd_{peak.prefix}'
            models += backgroundpeaks
        models.append(
            {'model_type': 'multipeak', 'centers': centers,
             'centers_range': detector.centers_range,
             'fwhm_min': detector.fwhm_min,
             'fwhm_max': detector.fwhm_max})

        # Perform an unconstrained fit in terms of MCA bin index
        result = FitProcessor.run(
            data=[PipelineData(name='signal', data=mean_data[mask]),
                  PipelineData(name='coordinates', data=bins[mask])],
            config={'models': models, 'method': 'trf'},
            **self.run_config)
        best_fit = result.best_fit[0]
        residual = result.residual[0]

        # Extract the Bragg peak indices from the fit
        fit_peak_amplitudes = np.asarray([
            result.best_values[f'peak{i+1}_amplitude'][0]
            for i in range(len(e_bragg))])
        self.logger.debug(f'Fit peak amplitudes: {fit_peak_amplitudes}')
        fit_peak_indices = np.asarray([
            result.best_values[f'peak{i+1}_center'][0]
            for i in range(len(e_bragg))])
        self.logger.debug(f'Fit peak center indices: {fit_peak_indices}')
        fit_peak_sigmas = np.asarray([
            result.best_values[f'peak{i+1}_sigma'][0]
            for i in range(len(e_bragg))])
        self.logger.debug(f'Fit peak sigmas: {fit_peak_sigmas}')

        # Fit a line through zero strain peak energies vs detector
        # energy bins
        if quadratic_energy_calibration:
            model = 'quadratic'
        else:
            model = 'linear'
        result = FitProcessor.run(
            data=[PipelineData(name='signal', data=e_bragg),
                  PipelineData(name='coordinates', data=fit_peak_indices)],
            config={'models': [{'model_type': model}]},
            **self.run_config)
        if quadratic_energy_calibration:
            a_fit = result.best_values['a'][0]
            b_fit = result.best_values['b'][0]
            c_fit = result.best_values['c'][0]
        else:
            a_fit = 0.0
            b_fit = result.best_values['slope'][0]
            c_fit = result.best_values['intercept'][0]
        e_bragg_fit = (
            (a_fit*fit_peak_indices + b_fit) * fit_peak_indices + c_fit)

        # Collect the fit results for the peaks
        # FWHM to first order (i.e. ignore non-zero a)
        # FIX assume Gaussian peaks for now
        self._peak_fit_results[detector.get_id()] = {
            'heights': (fit_peak_amplitudes /
                (np.sqrt(2*np.pi)*fit_peak_sigmas)).tolist(),
            'centers': e_bragg_fit.tolist(),
            'fwhm': (b_fit*fit_peak_sigmas*np.sqrt(8*np.log(2))).tolist(),
            'independent_dimension': {'name': 'Energy', 'unit': 'keV'},
        }

        return {
            'best_fit': best_fit,
            'residual': residual,
            'e_bragg_fit': e_bragg_fit,
            'strains': np.log(e_bragg / e_bragg_fit),
            'tth': float(tth),
            'energy_calibration_coeffs': [
                 float(a_fit), float(b_fit), float(c_fit)],
        }

    def _direct_fit_tth_ecc(
            self, energies, mean_data, bins, mask, detector, ds, e_bragg,
            e_xrf, tth, quadratic_energy_calibration):
        """Perform a fit minimizing the residual on the Bragg peaks
        only or on both the Bragg peaks and the fluorescence peaks
        for a given 2&theta in terms of the energy calibration
        coefficients.
        """
        #RV FIX Right now only implemented for a cubic lattice
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXfield,
        )
        from scipy.constants import physical_constants

        # Local modules
        from CHAP.edd.utils import get_peak_locations
        from CHAP.utils.fit import FitProcessor

        # Collect the free fit parameters
        # RV FIX Confine b to a limited range about its expect value?
        a, b, c = detector.energy_calibration_coeffs
        parameters = [{'name': 'tth', 'value': np.radians(tth)}]
        if quadratic_energy_calibration:
            parameters.append({'name': 'a', 'value': a})
        parameters.append({'name': 'b', 'value': b})
        parameters.append({'name': 'c', 'value': c})

        # Construct the fit model
        num_bragg = len(e_bragg)
        num_xrf = len(e_xrf)

        # Get the background
        bkgd_models = []
        if detector.background is not None:
            if isinstance(detector.background, str):
                bkgd_models.append(
                    {'model_type': detector.background, 'prefix': 'bkgd_'})
            else:
                for model in detector.background:
                    bkgd_models.append(
                        {'model_type': model, 'prefix': f'{model}_'})

        # Add the background peaks in MCA channels
        models = deepcopy(bkgd_models)
        if detector.backgroundpeaks is not None:
            backgroundpeaks = deepcopy(detector.backgroundpeaks)
            delta_energy = energies[1]-energies[0]
            if backgroundpeaks.centers_range is not None:
                backgroundpeaks.centers_range /= delta_energy
            if backgroundpeaks.fwhm_min is not None:
                backgroundpeaks.fwhm_min /= delta_energy
            if backgroundpeaks.fwhm_max is not None:
                backgroundpeaks.fwhm_max /= delta_energy
            backgroundpeaks.centers = [
                c/delta_energy for c in backgroundpeaks.centers]
            _, backgroundpeaks = FitProcessor.create_multipeak_model(
                backgroundpeaks)
            for peak in backgroundpeaks:
                peak.prefix = f'bkgd_{peak.prefix}'
            models += backgroundpeaks

        # Add the fluorescent peaks
        sig_min, sig_max = ((detector.fwhm_min, detector.fwhm_max) /
            (2.0*np.sqrt(2.0*np.log(2.0))))
        for i, e_peak in enumerate(e_xrf):
            expr = f'({e_peak}-c)/b'
            if quadratic_energy_calibration:
                expr = '(' + expr + f')*(1.0-a*(({e_peak}-c)/(b*b)))'
            models.append(
                {'model_type': 'gaussian', 'prefix': f'xrf{i+1}_',
                 'parameters': [
                    {'name': 'amplitude', 'min': FLOAT_MIN},
                    {'name': 'center', 'expr': expr},
                    {'name': 'sigma', 'min': sig_min, 'max': sig_max}]})

        # Add the Bragg peaks
        hc = 1.e7 * physical_constants['Planck constant in eV/Hz'][0] \
             * physical_constants['speed of light in vacuum'][0]
        for i, d in enumerate(ds):
            norm = 0.5*hc/d
            expr = f'(({norm}/sin(0.5*tth))-c)/b'
            if quadratic_energy_calibration:
                expr = '(' + expr \
                       + f')*(1.0-a*((({norm}/sin(0.5*tth))-c)/(b*b)))'
            models.append(
                {'model_type': 'gaussian', 'prefix': f'peak{i+1}_',
                 'parameters': [
                    {'name': 'amplitude', 'min': FLOAT_MIN},
                    {'name': 'center', 'expr': expr},
                    {'name': 'sigma', 'min': sig_min, 'max': sig_max}]})

        # Perform the fit
        result = FitProcessor.run(
            data=[PipelineData(name='signal', data=mean_data[mask]),
                  PipelineData(name='coordinates', data=bins[mask])],
            config={
                'parameters': parameters, 'models': models, 'method': 'trf'},
            **self.run_config)

        # Extract values of interest from the best values
        tth_fit = np.degrees(result.best_values['tth'][0])
        if quadratic_energy_calibration:
            a_fit = result.best_values['a'][0]
        else:
            a_fit = 0.0
        b_fit = result.best_values['b'][0]
        c_fit = result.best_values['c'][0]
        i_peak_fit = np.asarray(
            [result.best_values[f'xrf{i+1}_center'][0] for i in range(num_xrf)]
            + [result.best_values[f'peak{i+1}_center'][0]
               for i in range(num_bragg)])
        e_peak_fit = (a_fit*i_peak_fit + b_fit) * i_peak_fit+ c_fit

        # Add the background peaks in keV
        models = deepcopy(bkgd_models)
        if detector.backgroundpeaks is not None:
            _, backgroundpeaks = FitProcessor.create_multipeak_model(
                detector.backgroundpeaks)
            for peak in backgroundpeaks:
                peak.prefix = f'bkgd_{peak.prefix}'
            bkgd_models += backgroundpeaks

        # Get an unconstrained fit for the fitted energy calibration
        # coefficients
        models = bkgd_models + [{
            'model_type': 'multipeak', 'centers': list(e_peak_fit),
            'centers_range': b_fit * detector.centers_range,
            'fwhm_min': b_fit * detector.fwhm_min,
            'fwhm_max': b_fit * detector.fwhm_max}]
        result = FitProcessor.run(
            data=[PipelineData(name='signal', data=mean_data[mask]),
                  PipelineData(name='coordinates', data=energies[mask])],
            config={'models': models, 'method': 'trf'},
            **self.run_config)
        e_xrf_fit = np.sort(
            [result.best_values[f'peak{i+1}_center'][0]
             for i in range(num_xrf)])
        e_bragg_fit= np.sort(
            [result.best_values[f'peak{i+1}_center'][0]
             for i in range(num_xrf, num_xrf+num_bragg)])

        # Update the peak energies with the newly calibrated tth
        e_bragg = get_peak_locations(ds, tth_fit)

        return {
            'best_fit': result.best_fit[0],
            'residual': result.residual[0],
            'e_xrf': e_xrf_fit,
            'e_bragg': e_bragg_fit,
            'strains': np.log(e_bragg / e_bragg_fit),
            'tth': tth_fit,
            'energy_calibration_coeffs': [
                 float(a_fit), float(b_fit), float(c_fit)],
        }

    def _select_tth_init(self):
        """Select the initial 2&theta guess from the mean MCA
        spectrum.
        """
        # Local modules
        from CHAP.edd.utils import (
            get_unique_hkls_ds_amps,
            select_tth_initial_guess,
        )

        for energies, mean_data, detector in zip(
                self._energies, self._mean_data,
                self.detector_config.detectors):

            # Get the unique HKLs and lattice spacings for the tth
            # calibration
            hkls, ds, _, _ = get_unique_hkls_ds_amps(
                self.config.materials, tth_max=detector.tth_max,
                tth_tol=detector.tth_tol)

            detector.tth_initial_guess, buf = select_tth_initial_guess(
                energies, mean_data, hkls, ds, detector.tth_initial_guess,
                detector.get_id(), self.interactive, self.save_figures)
            if self.save_figures:
                self._figures.append((
                    buf, f'{detector.get_id()}_tth_calibration_initial_guess'))
            self.logger.debug(
                f'tth_initial_guess for detector {detector.get_id()}: '
                f'{detector.tth_initial_guess}')


class ReducedDataProcessor(_BaseStrainProcessor):
    """Processor that takes a map of MCA data and returns a map of
    reduced data.
    """

    lower_cutoff: Optional[confloat(ge=0, allow_inf_nan=False)] = 25
    upper_cutoff: Optional[confloat(gt=0, allow_inf_nan=False)] = 200

    def process(self, data):
        """Map the raw data onto the tth/energy calibration axes.

        :param data: Input data containing configurations for a map and
            a completed energy/tth calibration.
        :type data: list[PipelineData]
        :return: Reduced data.
        :rtype: nexusformat.nexus.NXroot
        """
        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXdetector,
            NXfield,
            NXprocess,
            NXroot,
        )

        # Load the detector data
        nxentry = self.get_default_nxentry(self.get_data(data))

        # Load the validated calibration configuration
        calibration_config = self.get_data(
            data, schema='edd.models.MCATthCalibrationConfig')
        calibration_detectors = [
            MCADetectorCalibration(**d)
            for d in calibration_config.get('detectors', [])]
        calibration_config = MCATthCalibrationConfig(**calibration_config)

        # Create the NXroot object and add a NXprocess to store the
        # reduced data
        nxroot = NXroot()
        nxroot[nxentry.nxname] = nxentry
        nxroot[f'{nxentry.nxname}_reduced_data'] = NXprocess()
        nxprocess = nxroot[f'{nxentry.nxname}_reduced_data']
        nxprocess.calibration_config = calibration_config.model_dump_json()
        nxdata = nxroot[nxentry.nxname][nxentry.default]

        # Check for available calibration data and compute the detector
        # bin energies
        for detector in calibration_detectors:
            detector_id = detector.get_id()
            if detector_id not in nxdata:
                self.logger.warning(
                    f'Skipping detector {detector_id} (no raw data)')
                continue
            num_bins = nxdata[detector_id].shape[-1]
            if detector.num_bins is None:
                detector.num_bins = num_bins
            elif detector.num_bins != num_bins:
                raise ValueError(
                    'Inconsistent number of MCA detector channels between '
                    'the raw data and the detector configuration for '
                    f'detector {detector_id} ({num_bins} vs '
                    f'{detector.num_bins})')
            if detector.energy_calibration_coeffs is None:
                raise ValueError('Missing energy calibration coefficients for '
                                 f'detector {detector_id}')

            # Setup the NXdetector object for the current detector
            self.logger.debug(
                f'Setting up NXdetector group for {detector_id}')
            nxdetector = NXdetector()
            nxprocess[detector_id] = nxdetector
            nxdetector.local_name = detector_id
            nxdetector.detector_config = detector.model_dump_json()

            # Get the energy mask
            energies = detector.energies
            energy_mask = np.where(energies >= self.lower_cutoff, 1, 0)
            energy_mask = np.where(
                energies <= self.upper_cutoff, energy_mask, 0)
            # Also blank out the last channel, which has shown to be
            # troublesome
            energy_mask[-1] = 0

            # Add the channel and detector data
            nxdetector.data = NXdata()
            det_nxdata = nxdetector.data
            det_nxdata.intensity = NXfield(
                value=nxdata[detector_id].nxdata * energy_mask.astype(
                    nxdata[detector_id].dtype),
                attrs={'units': 'counts'})
            self._linkdims(det_nxdata, nxdata)
            if 'axes' in det_nxdata.attrs:
                if isinstance(det_nxdata.attrs['axes'], str):
                    det_nxdata.attrs['axes'] = [
                        det_nxdata.attrs['axes'], 'energy']
                else:
                    det_nxdata.attrs['axes'].append('energy')
            else:
                det_nxdata.attrs['axes'] = ['energy']
            det_nxdata.energy = NXfield(
                value=energies, attrs={'units': 'keV'})
            det_nxdata.attrs['signal'] = 'intensity'

        return nxroot

    def _linkdims(
            self, nxgroup, nxdata_source, add_field_dims=None,
            skip_field_dims=None, oversampling_axis=None):
        """Link the dimensions for a 'nexusformat.nexus.NXgroup`
        object.
        """
        # Third party modules
        from nexusformat.nexus import NXfield
        from nexusformat.nexus.tree import NXlinkfield

        if skip_field_dims is None:
            skip_field_dims = []
        if oversampling_axis is None:
            oversampling_axis = {}
        if 'axes' in nxdata_source.attrs:
            axes = nxdata_source.attrs['axes']
            if isinstance(axes, str):
                axes = [axes]
        else:
            axes = []
        axes = [a for a in axes if a not in skip_field_dims]
        if 'unstructured_axes' in nxdata_source.attrs:
            unstructured_axes = nxdata_source.attrs['unstructured_axes']
            if isinstance(unstructured_axes, str):
                unstructured_axes = [unstructured_axes]
        else:
            unstructured_axes = []
        link_axes = axes + unstructured_axes
        for dim in link_axes:
            if dim in oversampling_axis:
                bin_name = dim.replace('fly_', 'bin_')
                axes[axes.index(dim)] = bin_name
                exit('FIX replace in both axis and unstructured_axes')
                nxgroup[bin_name] = NXfield(
                    value=oversampling_axis[dim],
                    units=nxdata_source[dim].units,
                    attrs={
                        'long_name':
                            f'oversampled {nxdata_source[dim].long_name}',
                        'data_type': nxdata_source[dim].data_type,
                        'local_name': 'oversampled '
                                      f'{nxdata_source[dim].local_name}'})
            else:
                if isinstance(nxdata_source[dim], NXlinkfield):
                    nxgroup[dim] = nxdata_source[dim]
                else:
                    nxgroup.makelink(nxdata_source[dim])
                if f'{dim}_indices' in nxdata_source.attrs:
                    nxgroup.attrs[f'{dim}_indices'] = \
                        nxdata_source.attrs[f'{dim}_indices']
        if add_field_dims is None:
            if axes:
                nxgroup.attrs['axes'] = axes
            if unstructured_axes:
                nxgroup.attrs['unstructured_axes'] = unstructured_axes
        else:
            nxgroup.attrs['axes'] = axes + add_field_dims
        if unstructured_axes:
            nxgroup.attrs['unstructured_axes'] = unstructured_axes


class StrainAnalysisProcessor(_BaseStrainProcessor):
    """Processor that takes a map of MCA data and returns a map of
    sample strains.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.StrainAnalysisConfig`.
    :vartype config: dict, optional
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the raw detector data merged with
        that of the energy/2&theta calibration step..
    :vartype detector_config: dict, optional
    :ivar setup: Setup the strain analysis NeXus style
        `NXroot <https://manual.nexusformat.org/classes/base_classes/NXroot.html#nxroot>`__
        object, defaults to `True`.
    :vartype setup: bool, optional
    :ivar update: Perform the strain analysis and return the
        results as a list of updated points or update the result
        from the `setup` stage, defaults to `True`.
    :vartype update: bool, optional
    :ivar standalone: Return results in standalone format suitable
        for autonomous/streaming experiments, defaults to `False`.
        When `True`, setup returns a standalone
        `nexusformat.nexus.NXprocess` (not wrapped in an
        `nexusformat.nexus.NXroot`), and update returns a list of
        ``{'data': array, 'path': str}`` dicts suitable for writing
        with ``common.NexusValuesWriter``. When both `setup` and
        `update` are `True` the standalone `NXprocess` and the
        values list are returned together as a tuple.
    :vartype standalone: bool, optional
    :ivar json_results: If updating, return an additional minimal
        dictionary of results that can be written to .json file for
        easier access by autonomous feedback experiment
        drivers. Defaults to `False`.
    :vartype json_results: bool, optional
    """

    pipeline_fields: dict = Field(
        default = {
            'config': 'edd.models.StrainAnalysisConfig',
            'detector_config': {
                'schema': 'edd.models.MCADetectorConfig',
                'merge_key_paths': {'key_path': 'detectors/id', 'type': int}},
        },
        init_var=True)
    config: Optional[StrainAnalysisConfig] = StrainAnalysisConfig()
    detector_config: MCADetectorConfig
    setup: Optional[bool] = True
    update: Optional[bool] = True
    standalone: Optional[bool] = False
    json_results: Optional[bool] = False

    @model_validator(mode='before')
    @classmethod
    def validate_strainanalysisprocessor_before(cls, data):
        """Validate the `StrainAnalysisProcessor` class attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            detector_config['processor_type'] = 'strainanalysis'
            data['detector_config'] = detector_config
        return data

    @staticmethod
    def add_points(nxprocess, points, logger=None):
        """Add or update the strain analysis for a set of map points 
        in a NeXus `NXprocess` object.

        :param nxprocess: NeXus `NXprocess` object to add/update the
            points to.
        :type nxprocess: nexusformat.nexus.NXprocess
        :param points: Strain analysis results for a set of points.
        :type points: list[dict[str, object]
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import (
            NXdetector,
            NXprocess,
        )
        # pylint: enable=no-name-in-module

        # Local modules
        from CHAP.common.map_utils import get_axes

        nxdata_detectors = []
        for nxobject in nxprocess.values():
            if isinstance(nxobject, NXdetector):
                nxdata_detectors.append(nxobject.data)
        if not nxdata_detectors:
            raise RuntimeError(
                'Unable to find detector data in strainanalysis object')
        axes = get_axes(nxdata_detectors[0], skip_axes=['energy'])

        if axes:
            coords = np.asarray(
                [nxdata_detectors[0][a].nxdata for a in axes]).T

            def get_matching_indices(all_coords, point_coords, decimals=None):
                if isinstance(decimals, int):
                    all_coords = np.round(all_coords, decimals=decimals)
                    point_coords = np.round(point_coords, decimals=decimals)
                coords_match = np.all(all_coords == point_coords, axis=1)
                index = np.where(coords_match)[0]
                return index

            # FIX: can we round to 3 decimals right away in general?
            # FIX: assumes points contains a sorted and continous
            # slice of updates
            i_0 = get_matching_indices(
                coords,
                np.asarray([points[0][a] for a in axes]), decimals=3)[0]
            i_f = get_matching_indices(
                coords,
                np.asarray([points[-1][a] for a in axes]), decimals=3)[0]
            slices = {k: np.asarray([p[k] for p in points]) for k in points[0]}
            for k, v in slices.items():
                if k not in axes:
                    logger.debug(f'Updating field {k}')
                    nxprocess[k][i_0:i_f+1] = v
        else:
            for k, v in points[0].items():
                nxprocess[k].nxdata = v

        # Add the summed intensity for each detector
        for nxdata in nxdata_detectors:
            nxdata.summed_intensity = nxdata.intensity.sum(axis=0)

    def process(self, data):
        """Setup the strain analysis and/or return the strain analysis
        results as a list of updated points or a NeXus style
        `NXroot <https://manual.nexusformat.org/classes/base_classes/NXroot.html#nxroot>`__
        object.

        :param data: Input data containing configurations for a map,
            completed energy/tth calibration, and (optionally)
            parameters for the strain analysis.
        :type data: list[PipelineData]
        :raises RuntimeError: Unable to get a valid strain analysis
            configuration.
        :return: Strain analysis setup or results, a list of
            byte stream representions of Matplotlib figures and an
            animation of the fit results.
        :rtype: list[dict[str, object]] or
            nexusformat.nexus.NXroot, PipelineData, PipelineData
        """
        # Third party modules
        from nexusformat.nexus import NXprocess

        # Local modules
        from CHAP.utils.general import list_to_string

        if not (self.setup or self.update):
            raise RuntimeError('Illegal combination of setup and update')
        if not self.update:
            if self.interactive:
                self.logger.warning('Interactive option disabled during setup')
                self.interactive = False
            if self.save_figures:
                self.logger.warning(
                    'Saving figures option disabled during setup')
                self.save_figures = False
        self._animation = []

        # Load the pipeline input data
        nxprocess = NXprocess()
        if self.setup and not self.standalone:
            # Third party modules
            from nexusformat.nexus import NXprocess

            # Local modules
            from CHAP.utils.general import nxcopy

            nxroot = nxcopy(self.get_data(data))
            nxentry = self.get_default_nxentry(nxroot)

            # Initialize a NXprocess under NXroot for link consistency
            nxroot[f'{nxentry.nxname}_strainanalysis'] = nxprocess
        else:
            nxentry = self.get_default_nxentry(self.get_data(data))

        # Load the detector data
        nxdata = nxentry[nxentry.default]

        # Load the validated calibration configuration
        # FIX make this a class field and add to pipeline_fields too?
        #     NB: be sure that adding this field does not mess up
        #     self.detector_config during pydantic validation
        calibration_config = self.get_config(
            data, schema='edd.models.MCATthCalibrationConfig', remove=False)

        # Load the validated calibration detector configurations
        calibration_detector_config = self.get_data(
            data, schema='edd.models.MCATthCalibrationConfig')
        calibration_detectors = [
            MCADetectorCalibration(**d)
            for d in calibration_detector_config.get('detectors', [])]
        calibration_detector_ids = [d.get_id() for d in calibration_detectors]

        # Check for available raw detector data and for the available
        # calibration data
        if not self.detector_config.detectors:
            self.detector_config.detectors = [
                MCADetectorStrainAnalysis(
                    id=id_, processor_type='strainanalysis')
                for id_ in nxentry.detector_ids]
            self.detector_config.update_detectors()
        skipped_detectors = []
        sskipped_detectors = []
        detectors = []
        for detector in self.detector_config.detectors:
            detector_id = detector.get_id()
            if detector_id not in nxdata:
                skipped_detectors.append(detector_id)
            elif detector_id not in calibration_detector_ids:
                sskipped_detectors.append(detector_id)
            else:
                raw_detector_data = nxdata[detector_id].nxdata
                if raw_detector_data.ndim != 2:
                    self.logger.warning(
                        f'Skipping detector {detector_id} (Illegal data shape '
                        f'{raw_detector_data.shape})')
                elif not raw_detector_data.size and self.setup:
                    # 0-scan map: no spectra yet, include for setup
                    for k, v in nxdata[detector_id].attrs.items():
                        detector.attrs[k] = v.nxdata
                    if self.config.abs_height_cutoff is not None:
                        detector.abs_height_cutoff = \
                            self.config.abs_height_cutoff
                    if self.config.rel_height_cutoff is not None:
                        detector.rel_height_cutoff = \
                            self.config.rel_height_cutoff
                    detector.add_calibration(
                        calibration_detectors[
                            int(calibration_detector_ids.index(detector_id))])
                    detectors.append(detector)
                elif raw_detector_data.sum() or not self.update:
                    for k, v in nxdata[detector_id].attrs.items():
                        detector.attrs[k] = v.nxdata
                    if self.config.abs_height_cutoff is not None:
                        detector.abs_height_cutoff = \
                            self.config.abs_height_cutoff
                    if self.config.rel_height_cutoff is not None:
                        detector.rel_height_cutoff = \
                            self.config.rel_height_cutoff
                    detector.add_calibration(
                        calibration_detectors[
                            int(calibration_detector_ids.index(detector_id))])
                    detectors.append(detector)
                else:
                    self.logger.warning(
                        f'Skipping detector {detector_id} (zero intensity)')
        if len(skipped_detectors) == 1:
            self.logger.warning(
                f'Skipping detector {skipped_detectors[0]} '
                '(no raw data)')
        elif skipped_detectors:
            skipped_detectors = [int(d) for d in skipped_detectors]
            self.logger.warning(
                'Skipping detectors '
                f'{list_to_string(skipped_detectors)} (no raw data)')
        if len(sskipped_detectors) == 1:
            self.logger.warning(
                f'Skipping detector {sskipped_detectors[0]} '
                '(no calibration data)')
        elif sskipped_detectors:
            skipped_detectors = [int(d) for d in sskipped_detectors]
            self.logger.warning(
                'Skipping detectors '
                f'{list_to_string(skipped_detectors)} (no calibration data)')
        self.detector_config.detectors = detectors
        if not self.detector_config.detectors:
            raise ValueError('No valid data or unable to match an available '
                             'calibrated detector for the strain analysis')

        # Load the raw MCA data and compute the detector bin energies
        # and the mean spectra
        self._setup_detector_data(
            nxentry[nxentry.default],
            strain_analysis_config=self.config, update=self.update)

        # Apply the energy mask
        self._apply_energy_mask()

        # Get the mask and HKLs used in the strain analysis
        self._get_mask_hkls()

        # Apply the combined energy ranges mask
        self._apply_combined_mask()

        # Populate _peak_fit_info when there are no spectra (0-scan setup)
        no_raw_data = (
            bool(self._nxdata_detectors)
            and not self._nxdata_detectors[0].nxsignal.shape[0])
        if no_raw_data:
            self._populate_peak_fit_info()

        # Setup and/or run the strain analysis
        results = {}
        if self.update and not no_raw_data:
            results = self._strain_analysis()
        if self.setup:
            self._get_nxprocess(calibration_config, nxprocess)
            if not self.standalone:
                points = self._get_points(results)
                if points:
                    self.logger.info(f'Adding {len(points)} points')
                    self.add_points(nxprocess, points, logger=self.logger)
                    self.logger.info(f'... done')
                else:
                    self.logger.warning('Skip adding points')
            if self.standalone and self.update:
                # Return nxprocess structure and values separately for
                # writer
                values = self._get_values(results)
                ret = [nxprocess, values]
            elif self.standalone:
                return nxprocess
            else:
                if not (self._figures or self._animation):
                    return nxroot
                ret = [nxroot]
        else:
            result = self._get_values(results) if self.standalone \
                     else self._get_points(results)
            ret = [result]
            if self.json_results:
                json_results = {
                    k: v.tolist()
                    for k, v in results.items()
                    if not k.endswith('intensity') # exclude raw detector data
                       and not k.endswith('best_fit') # exlude best_fit spectra
                       and not k.endswith('residual')
                }
                ret.append(json_results)
            if not (self._figures or self._animation):
                return tuple(ret)
        if self._figures:
            ret.append(
                PipelineData(
                    name=self.__name__, data=self._figures,
                    schema='common.write.ImageWriter'))
        if self._animation:
            ret.append(
                PipelineData(
                    name=self.__name__, data=self._animation,
                    schema='common.write.ImageWriter'))
        return tuple(ret)

    def _add_fit_nxcollection(
            self, nxdetector, hkls, material_names, peak_fit_info):
        """Add the fit collection as a `nexusformat.nexus.NXcollection`
        object.
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import (
            NXdata,
            NXfield,
            NXparameters,
        )
        # pylint: enable=no-name-in-module

        det_nxdata = nxdetector.data
        shape = det_nxdata.intensity.shape

        # Peak-by-peak results
        # FIX linkdims doesn't seem to be working
        for fit_type in {'uniform', 'unconstrained'}:
            for hkl, material_name in zip(hkls, material_names):
                hkl_name = '_'.join(str(hkl)[1:-1].split(' '))
                nxcollection = nxdetector[material_name][fit_type]
                nxcollection[hkl_name] = NXparameters()
                nxparameter = nxcollection[hkl_name]
                # Create initial centers field
#                nxparameter.center_initial_guess = NXdata()
#                self._linkdims(
#                    nxparameter.center_initial_guess, det_nxdata,
#                    skip_field_dims=['energy'])
                # Report HKL peak amplitudes
                nxparameter.amplitudes = NXdata()
                self._linkdims(
                    nxparameter.amplitudes, det_nxdata,
                    skip_field_dims=['energy'])
                nxparameter.amplitudes.values = NXfield(
                    shape=[shape[0]], dtype=np.float64,
                    attrs={'units': 'counts'}, maxshape=(None,), chunks=(1,),
                    fillvalue=np.nan)
                nxparameter.amplitudes.errors = NXfield(
                    shape=[shape[0]], dtype=np.float64, maxshape=(None,),
                    chunks=(1,), fillvalue=np.nan)
                nxparameter.amplitudes.attrs['signal'] = 'values'
                # Report HKL peak centers
                nxparameter.centers = NXdata()
                self._linkdims(
                    nxparameter.centers, det_nxdata,
                    skip_field_dims=['energy'])
                nxparameter.centers.values = NXfield(
                    shape=[shape[0]], dtype=np.float64, attrs={'units': 'keV'},
                    maxshape=(None,), chunks=(1,), fillvalue=np.nan)
                nxparameter.centers.errors = NXfield(
                    shape=[shape[0]], dtype=np.float64, maxshape=(None,),
                    chunks=(1,), fillvalue=np.nan)
                nxparameter.centers.attrs['signal'] = 'values'
                # Report HKL peak FWHMs
                nxparameter.sigmas = NXdata()
                self._linkdims(
                    nxparameter.sigmas, det_nxdata, skip_field_dims=['energy'])
                nxparameter.sigmas.values = NXfield(
                    shape=[shape[0]], dtype=np.float64, attrs={'units': 'keV'},
                    maxshape=(None,), chunks=(1,), fillvalue=np.nan)
                nxparameter.sigmas.errors = NXfield(
                    shape=[shape[0]], dtype=np.float64, maxshape=(None,),
                    chunks=(1,), fillvalue=np.nan)
                nxparameter.sigmas.attrs['signal'] = 'values'
                if peak_fit_info.get('peak_models') == 'pvoigt':
                    # Report HKL peak fractions
                    nxparameter.fractions = NXdata()
                    self._linkdims(
                        nxparameter.fractions, det_nxdata,
                        skip_field_dims=['energy'])
                    nxparameter.fractions.values = NXfield(
                        shape=[shape[0]], dtype=np.float64, maxshape=(None,),
                        chunks=(1,), fillvalue=np.nan)
                    nxparameter.fractions.errors = NXfield(
                        shape=[shape[0]], dtype=np.float64, maxshape=(None,),
                        chunks=(1,), fillvalue=np.nan)
                    nxparameter.fractions.attrs['signal'] = 'values'
                # Report HKL peak strains
                if fit_type == 'unconstrained':
                    nxparameter.strains = NXdata()
                    self._linkdims(
                        nxparameter.strains, det_nxdata,
                        skip_field_dims=['energy'])
                    values = np.full(shape=[shape[0]], fill_value=np.nan)
                    nxparameter.strains.values = NXfield(
                        value=values, shape=[shape[0]], dtype=np.float64,
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan)
                    nxparameter.strains.errors = NXfield(
                        value=values, shape=[shape[0]], dtype=np.float64,
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan)
                    nxparameter.strains.residuals = NXfield(
                        value=values, shape=[shape[0]], dtype=np.float64,
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan)
                    nxparameter.strains.attrs['signal'] = 'values'

    def _populate_peak_fit_info(self):
        """Populate _peak_fit_info with all configured HKLs for each
        detector, with all peaks marked as used.

        Called when no raw detector spectra are present (e.g. a 0-scan
        setup run), so that the resulting NXprocess contains entries for
        every HKL that could be encountered in a subsequent update run.
        """
        # Local modules
        from CHAP.edd.utils import (
            get_peak_locations,
            get_unique_hkls_ds_amps,
        )

        for detector in self.detector_config.detectors:
            hkls, ds, _, material_names = get_unique_hkls_ds_amps(
                self.config.materials, tth_max=detector.tth_max,
                tth_tol=detector.tth_tol)
            hkls_fit = np.asarray([hkls[i] for i in detector.hkl_indices])
            ds_fit = np.asarray([ds[i] for i in detector.hkl_indices])
            material_names_fit = [
                material_names[i] for i in detector.hkl_indices]
            peak_locations = get_peak_locations(
                ds_fit, detector.tth_calibrated)
            self._peak_fit_info.append({
                'hkls': ['_'.join(map(str, hkl)) for hkl in hkls_fit],
                'materials': material_names_fit,
                'nominal_peak_centers': peak_locations.tolist(),
                'peak_models': detector.peak_models,
                'use_peaks': np.ones(len(hkls_fit), dtype=bool).tolist(),
            })

    def _create_animation(
            self, nxdata, energies, intensities, intensity_norms, best_fits,
            detector_id):
        """Create an animation of the fit results."""
        # Third party modules
        from matplotlib import animation
        import matplotlib.pyplot as plt

        # Local modules
        from CHAP.common.map_utils import get_axes

        def animate(i):
            data = intensities[i]
            max_ = intensity_norms[i]
            norm = max(1.0, max_)
            intensity.set_ydata(data / norm)
            best_fit.set_ydata(best_fits[i] / norm)
            index.set_text('\n'.join(
                [f'norm = {int(max_)}'] +
                [f'relative norm = {(max_ / norm_all_data):.5f}'] +
                [f'{a}[{i}] = {nxdata[a][i]}' for a in axes]))
            if self.save_figures:
                self._figures.append((
                    fig_to_iobuf(fig),
                    os.path.join(path, f'frame_{str(i).zfill(num_digit)}')))
            return intensity, best_fit, index

        if self.save_figures:
            start_index = len(self._figures)
            path = f'{detector_id}_strainanalysis_fits'
        else:
            start_index = 0

        axes = get_axes(nxdata)
        if 'energy' in axes:
            axes.remove('energy')
        norm_all_data = max(1.0, intensity_norms.max())

        fig, ax = plt.subplots()
        data = intensities[0]
        norm = max(1.0, intensity_norms[0])
        intensity, = ax.plot(energies, data / norm, 'b.', label='data')
        best_fit, = ax.plot(energies, best_fits[0] / norm, 'k-', label='fit')
        ax.set(
            title='Best fits',
            xlabel='Energy (keV)',
            ylabel='Normalized Intensity (-)')
        ax.legend(loc='upper right')
        ax.set_ylim(-0.05, 1.05)
        index = ax.text(
            0.05, 0.95, '', transform=ax.transAxes, va='top')

        num_frame = intensities.size // intensities.shape[-1]
        num_digit = len(str(num_frame))
        if not self.save_figures:
            ani = animation.FuncAnimation(
                fig, animate, frames=num_frame, interval=1000, blit=False,
                repeat=False)
        else:
            for i in range(num_frame):
                animate(i)

            plt.close()
            plt.subplots_adjust(top=1, bottom=0, left=0, right=1)

            init = True
            frames = []
            for (buf, _), _ in self._figures[start_index:]:
                buf.seek(0)
                frame = plt.imread(buf)
                im = plt.imshow(frame, animated=True)
                if init:
                    plt.imshow(frame)
                    init = False
                frames.append([im])

            ani = animation.ArtistAnimation(
                 plt.gcf(), frames, interval=1000, blit=False, repeat=False)

        if self.interactive:
            plt.show()

        if self.save_figures:
            self._animation.append(
                ((ani, 'gif'), f'{detector_id}_strainanalysis_fits'))
        plt.close()


    def _get_points(self, results):
        """Convert strain analysis results to list-of-dicts format
        expected by `add_points`.

        :param results: Strain analysis results, mapping NeXus path
            strings to arrays with leading axis = num_points.
        :type results: dict[str, numpy.ndarray]
        :return: One dict per map coordinate, each containing all
            result values at that coordinate.
        :rtype: list[dict[str, object]]
        """
        if not results:
            return []
        num_points = next(iter(results.values())).shape[0]
        return [{k: v[i] for k, v in results.items()}
                for i in range(num_points)]

    def _get_values(self, results):
        """Convert strain analysis results to a list of value dicts
        suitable for writing with ``common.NexusValuesWriter``.

        :param results: Strain analysis results, mapping NeXus path
            strings to arrays with leading axis = num_points.
        :type results: dict[str, numpy.ndarray]
        :return: List of ``{'data': array, 'path': str}`` dicts.
        :rtype: list[dict[str, object]]
        """
        return [{'data': v, 'path': k} for k, v in results.items()]

    def _get_nxprocess(self, calibration_config, nxprocess):
        """Return a standalone NXprocess for the strain analysis
        results & metadata.

        :param calibration_config: 2&theta calibration configuration.
        :type calibration_config:
            CHAP.edd.models.MCATthCalibrationConfig
        :param nxprocess: NeXus style `nexusformat.nexus.NXprocess`
            (wrapped in an `nexusformat.nexus.NXroot` for
            non-standalone analysis)
        :type nxprocess: nexusformat.nexus.NXprocess
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import (
            NXcollection,
            NXdata,
            NXdetector,
            NXfield,
        )
        # pylint: enable=no-name-in-module

        # Third party modules
        from json import dumps

        # Local modules
        from CHAP.edd.utils import get_unique_hkls_ds_amps
        from CHAP.utils.general import nxcopy

        if not self.interactive and not self.config.materials:
            raise ValueError(
                'No material provided. Provide a material in the '
                'StrainAnalysis Configuration, or re-run the pipeline with '
                'the --interactive flag.')

        nxprocess.calibration_config = calibration_config.model_dump_json()
        nxprocess.strain_analysis_config = self.config.model_dump_json()

        if not self._peak_fit_info:
            # FIX this is a temporary fix to be able to run update
            # after setup.
            self._peak_fit_info = [{}] * len(self.detector_config.detectors)
            self.logger.warning('Missing peak_fit_info')

        # Loop over the detectors to fill in the nxprocess
        detector_ids = []
        for energies, mask, nxdata, detector, peak_fit_info in zip(
                self._energies, self._masks, self._nxdata_detectors,
                self.detector_config.detectors, self._peak_fit_info):

            detector_id = detector.get_id()
            detector_ids.append(detector_id)

            # Get the current data object
            data = nxdata.nxsignal
            num_points = data.shape[0]

            # Setup the NXdetector object for the current detector
            self.logger.debug(
                f'Setting up NXdetector group for {detector.get_id()}')
            nxdetector = NXdetector()
            nxprocess[detector_id] = nxdetector
            nxdetector.detector_config = detector.model_dump_json()
            nxdetector.local_name = detector_id
            nxdetector.peak_fit_info = dumps(peak_fit_info)
            nxdetector.data = nxcopy(nxdata, exclude_nxpaths='detector_data')

            # Setup the NXdata object under NXdetector
            self.logger.debug(
                f'Setting up NXdata group for {detector_id}')
            det_nxdata = nxdetector.data
            if 'axes' in det_nxdata.attrs:
                if isinstance(det_nxdata.attrs['axes'], str):
                    det_nxdata.attrs['axes'] = [
                        det_nxdata.attrs['axes'], 'energy']
                else:
                    det_nxdata.attrs['axes'].append('energy')
            else:
                det_nxdata.attrs['axes'] = ['energy']
            det_nxdata.energy = NXfield(
                value=energies[mask], attrs={'units': 'keV'})
            det_nxdata.norm = NXfield(
                dtype=np.float64,
                shape=(num_points,),
                maxshape=(None,), chunks=(1,), fillvalue=np.nan)
            det_nxdata.tth = NXfield(
                dtype=np.float64,
                shape=(num_points,),
                attrs={'units':'degrees', 'long_name': '2\u03B8 (degrees)'},
                maxshape=(None,), chunks=(1,), fillvalue=np.nan)
            num_energy_bins = mask.sum()
            intensity = np.empty(
                (num_points, num_energy_bins), dtype=np.float64)
            for i in range(num_points):
                intensity[i] = data[i].astype(np.float64)[mask]
            det_nxdata.intensity = NXfield(
                value=intensity,
                attrs={'units': 'counts'},
                maxshape=(None, num_energy_bins),
                chunks=(1, num_energy_bins)
            )
            det_nxdata.attrs['signal'] = 'intensity'

            # Get the unique HKLs and lattice spacings for the strain
            # analysis materials
            hkls, _, _, material_names = get_unique_hkls_ds_amps(
                self.config.materials, tth_max=detector.tth_max,
                tth_tol=detector.tth_tol)

            # Get the HKLs and lattice spacings that will be used for
            # fitting
            hkls_fit = np.asarray([hkls[i] for i in detector.hkl_indices])
            material_names_fit = [
                material_names[i] for i in detector.hkl_indices]

            # Setup the NXdata object under NXdetector for the
            # detector wide peak fitting results
            shape = det_nxdata.intensity.shape
            for fit_type in {'uniform', 'unconstrained'}:
                nxdetector[f'data_{fit_type}'] = NXdata()
                ddet_nxdata = nxdetector[f'data_{fit_type}']
                ddet_nxdata.best_fit = NXfield(
                    shape=shape, dtype=np.float64,
                    maxshape=(None, *shape[1:]), chunks=(1, *shape[1:]),
                    fillvalue=np.nan)
                ddet_nxdata.included_peaks = NXfield(
                    shape=[shape[0], len(hkls_fit)], dtype=bool,
                    maxshape=(None, *shape[1:]), chunks=(1, *shape[1:]))
                ddet_nxdata.included_peaks.attrs['hkls'] = dumps(
                    peak_fit_info.get('hkls', ''))
                ddet_nxdata.included_peaks.attrs['use_peaks'] = \
                    peak_fit_info.get('use_peaks')
                ddet_nxdata.residual = NXfield(
                    shape=shape, dtype=np.float64,
                    maxshape=(None, *shape[1:]), chunks=(1, *shape[1:]),
                    fillvalue=np.nan)
                ddet_nxdata.redchi = NXfield(
                    shape=[shape[0]], dtype=np.float64,
                    maxshape=(None,), chunks=(1,), fillvalue=np.nan)
                ddet_nxdata.success = NXfield(
                    shape=[shape[0]], dtype='bool',
                    maxshape=(None,), chunks=(1,))
                self._linkdims(ddet_nxdata, det_nxdata)

            # Setup the NXcollection objects for the per material peak
            # fitting results
            for name in set(material_names_fit):
                nxdetector[name] = NXcollection()
                nxcollection = nxdetector[name]
                nxcollection['uniform'] = NXcollection()
                nxcollection['uniform'].strains = NXdata(
                    NXfield(
                        dtype=np.float64,
                        name='values',
                        shape=(num_points,),
                        attrs={'long_name':
                                   'Strain values from peak fit (\u03B5)'},
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan),
                    NXfield(
                        dtype=np.float64,
                        name='errors',
                        shape=(num_points,),
                        attrs={'long_name':
                                   'Errors in strain values from peak fit '
                                   '(\u03B5)'},
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan))
                self._linkdims(
                    nxcollection['uniform'].strains, det_nxdata,
                    skip_field_dims=['energy'])
                nxcollection['unconstrained'] = NXcollection()
                nxcollection['unconstrained'].strains = NXdata(
                    NXfield(
                        dtype=np.float64,
                        name='means',
                        shape=(num_points,),
                        attrs={'long_name':
                                   'Mean strains from peak fit (\u03B5)'},
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan),
                    NXfield(
                        dtype=np.float64,
                        name='stdevs',
                        shape=(num_points,),
                        attrs={'long_name':
                                   'Standard deviations in strain from peak '
                                   'fit (\u03B5)'},
                        maxshape=(None,), chunks=(1,), fillvalue=np.nan))
                self._linkdims(
                    nxcollection['unconstrained'].strains, det_nxdata,
                    skip_field_dims=['energy'])

            # Add the peak fit results
            self._add_fit_nxcollection(
                nxdetector, hkls_fit, material_names_fit, peak_fit_info)

            # Add the strain fields
            det_nxdata.tth.nxdata = detector.get_tth_map((num_points,))

        nxprocess.detector_ids = detector_ids

    def _linkdims(
            self, nxgroup, nxdata_source, *, add_field_dims=None,
            skip_field_dims=None, oversampling_axis=None):
        """Link the dimensions for a 'nexusformat.nexus.NXgroup`
        object.
        """
        # Third party modules
        from nexusformat.nexus import NXfield, NXroot
        from nexusformat.nexus.tree import NXlinkfield

        if not isinstance(nxgroup.nxroot, NXroot):
            self.logger.debug(
                'Skipping linkdims -- type(nxgroup.nxroot) = '
                + f'{type(nxgroup.nxroot)}'
            )
            return

        if skip_field_dims is None:
            skip_field_dims = []
        if oversampling_axis is None:
            oversampling_axis = {}
        if 'axes' in nxdata_source.attrs:
            axes = nxdata_source.attrs['axes']
            if isinstance(axes, str):
                axes = [axes]
        else:
            axes = []
        axes = [a for a in axes if a not in skip_field_dims]
        if 'unstructured_axes' in nxdata_source.attrs:
            unstructured_axes = nxdata_source.attrs['unstructured_axes']
            if isinstance(unstructured_axes, str):
                unstructured_axes = [unstructured_axes]
        else:
            unstructured_axes = []
        link_axes = axes + unstructured_axes
        for dim in link_axes:
            if dim in oversampling_axis:
                bin_name = dim.replace('fly_', 'bin_')
                axes[axes.index(dim)] = bin_name
                exit('FIX replace in both axis and unstructured_axes')
                nxgroup[bin_name] = NXfield(
                    value=oversampling_axis[dim],
                    units=nxdata_source[dim].units,
                    attrs={
                        'long_name':
                            f'oversampled {nxdata_source[dim].long_name}',
                        'data_type': nxdata_source[dim].data_type,
                        'local_name': 'oversampled '
                                      f'{nxdata_source[dim].local_name}'})
            else:
                if isinstance(nxdata_source[dim], NXlinkfield):
                    nxgroup[dim] = nxdata_source[dim]
                else:
                    nxgroup.makelink(nxdata_source[dim])
                if f'{dim}_indices' in nxdata_source.attrs:
                    nxgroup.attrs[f'{dim}_indices'] = \
                        nxdata_source.attrs[f'{dim}_indices']
        if add_field_dims is None:
            if axes:
                nxgroup.attrs['axes'] = axes
            if unstructured_axes:
                nxgroup.attrs['unstructured_axes'] = unstructured_axes
        else:
            nxgroup.attrs['axes'] = axes + add_field_dims
        if unstructured_axes:
            nxgroup.attrs['unstructured_axes'] = unstructured_axes

    def _strain_analysis(self):
        """Perform the strain analysis on the full or partial map.

        :return: Strain analysis results mapping NeXus path strings to
            arrays with leading axis = num_points. Returns an empty
            dict when no valid peaks are found.
        :rtype: dict[str, numpy.ndarray]
        """
        # Third party modules
        from nexusformat.nexus import NXfield

        # Local modules
        from CHAP.common.map_utils import get_axes
        from CHAP.edd.utils import (
            get_peak_locations,
            get_spectra_fits,
            get_unique_hkls_ds_amps,
            select_mask_and_hkls,
        )

        def _get_component_strains(
                centers, nominal_centers, amplitudes_vary, material_names):
            strains = np.log(nominal_centers / centers)
            component_strains = {}
            masked_strains = np.where(amplitudes_vary, strains, np.nan)
            if isinstance(material_names, (tuple, list)):
                material_names = np.asarray(material_names)
                for m in set(material_names):
                    component_strain = masked_strains[(material_names == m)]
                    component_strains[m] = {
                        'mean': np.asarray([
                            np.nan if all(np.isnan(component_strain[:,i]))
                                else np.nanmean(component_strain[:,i])
                            for i in range(component_strain.shape[1])]),
                        'stdev': np.asarray([
                            np.nan if all(np.isnan(component_strain[:,i]))
                                else np.nanstd(component_strain[:,i])
                            for i in range(component_strain.shape[1])]),
#                        'values': component_strain,
                    }
                return strains, component_strains
            component_strains[material_names] = {
                'mean': np.mean(strains, axis=0),
                'stdev': np.std(strains, axis=0),
#                'values': component_strain,
            }
            return strains, component_strains

        def _get_use_peaks(energies, mean_data, peak_locations):
            # Third party modules
            from scipy.signal import find_peaks as find_peaks_scipy

            if not self.config.find_peak_cutoff:
                return np.ones((peak_locations.size)).astype(bool)

            # Find initial peak estimates
            if not self.setup:
                self.logger.warning(
                    'Using find_peaks not well defined yet for '
                    'incremental update')

            peaks = find_peaks_scipy(
                mean_data, width=5,
                height=self.config.find_peak_cutoff*mean_data.max())
            #heights = peaks[1]['peak_heights']
            widths = peaks[1]['widths']
            centers = [energies[v] for v in peaks[0]]
            use_peaks = np.zeros((peak_locations.size)).astype(bool)
            # FIX Potentially use peak_heights/widths as initial
            # values in fit?
            # peak_heights = np.zeros((peak_locations.size))
            # peak_widths = np.zeros((peak_locations.size))
            delta = energies[1] - energies[0]
            #for height, width, center in zip(heights, widths, centers):
            for _ in range(4):
                for width, center in zip(widths, centers):
                    for n, loc in enumerate(peak_locations):
                        # FIX Hardwired range now,
                        # use detector.centers_range?
                        if center-width*delta < loc < center+width*delta:
                            use_peaks[n] = True
                            # peak_heights[n] = height
                            # peak_widths[n] = width*delta
                            break
                if any(use_peaks):
                    break
                delta *= 2
            if any(use_peaks):
                self.logger.debug(
                    f'Using peaks with centers at {peak_locations[use_peaks]}')
            else:
                self.logger.warning(
                    'No matching peaks with heights above the threshold, '
                    f'skipping the fit for detector {detector.get_id()}')
                return np.asarray([]).astype(bool)
            return use_peaks

        def _store_global_fit_results(
                results, fit_results, insert_peak_indices, mask_used,
                map_shape, num_peak_used, det_id, component_peak_indices=None,
                fit_type='unconstrained'):
            # Insert peaks omitted from the fit due to find_peak_cutoff
            if component_peak_indices is None:
                included_peaks = np.asarray([
                    fit_results['best_vary'][f'peak{i+1}_amplitude']
                    for i in range(num_peak_used)])
            else:
                included_peaks = np.asarray([
                    fit_results['best_vary'][f'{name}_peak{i+1}_amplitude']
                    for name, i in component_peak_indices])
            included_peaks = np.insert(
                np.moveaxis(included_peaks, -1, 0), insert_peak_indices,
                [False], axis=-1)
            # Remap the results if peaks where masked
            best_fits_masked = fit_results['best_fits']
            residuals_masked = fit_results['residuals']
            if mask_used is None:
                best_fits = best_fits_masked
                residuals = residuals_masked
            else:
                best_fits = np.zeros(map_shape)
                residuals = np.zeros(map_shape)
                best_fits[:,mask_used] = best_fits_masked
                residuals[:,mask_used] = residuals_masked
            # Store results as full arrays (leading axis = num_points)
            path = f'{det_id}/data_{fit_type}'
            results.update({
                f'{path}/best_fit': best_fits,
                f'{path}/included_peaks': included_peaks,
                f'{path}/residual': residuals,
                f'{path}/redchi': fit_results['redchis'],
                f'{path}/success': fit_results['success'],
            })
            return best_fits_masked

        def _store_peak_fit_results(
                results, fit_results, hkls, material_names, use_peaks, det_id,
                component_strains=None, component_peak_indices=None,
                fit_type='unconstrained'):
            if fit_type == 'uniform':
                for name, strain in fit_results['strain'].items():
                    path = f'{det_id}/{name}/uniform/strains'
                    results.update({
                        f'{path}/values': strain['value'],
                        f'{path}/errors': strain['error'],
                    })
            else:
                for name, strain in component_strains.items():
                    path = f'{det_id}/{name}/unconstrained/strains'
                    results.update({
                        f'{path}/means': strain['mean'],
                        f'{path}/stdevs': strain['stdev'],
                    })
            material_names_used = np.asarray(material_names)[use_peaks]
            for j, (hkl, material_name) in enumerate(zip(
                    hkls[use_peaks], material_names_used.tolist())):
                hkl_name = '_'.join(str(hkl)[1:-1].split(' '))
                path = f'{det_id}/{material_name}/{fit_type}/{hkl_name}'
                if component_peak_indices is None:
                    prefix = f'peak{j+1}_'
                else:
                    name, i = component_peak_indices[j]
                    assert name == material_name
                    prefix = f'{name}_peak{i+1}_'
                centers_errors_j = \
                    fit_results['best_errors'][f'{prefix}center']
                results.update({
                    f'{path}/amplitudes/values':
                        fit_results['best_values'][f'{prefix}amplitude'],
                    f'{path}/amplitudes/errors':
                        fit_results['best_errors'][f'{prefix}amplitude'],
                    f'{path}/centers/values': centers[j],
                    f'{path}/centers/errors': centers_errors_j,
                    f'{path}/sigmas/values':
                        fit_results['best_values'][f'{prefix}sigma'],
                    f'{path}/sigmas/errors':
                        fit_results['best_errors'][f'{prefix}sigma'],
                })
                if detector.peak_models == 'pvoigt':
                    results.update({
                        f'{path}/fractions/values':
                            fit_results['best_values'][f'{prefix}fraction'],
                        f'{path}/fractions/errors':
                            fit_results['best_errors'][f'{prefix}fraction'],
                    })
                # Strain values: NaN where unconstrained center is zero
                if fit_type == 'unconstrained':
                    has_center = centers[j].astype(bool)
                    strain_errors_raw = np.asarray([
                        (e / c if e is not None else np.nan)
                        for e, c in zip(centers_errors_j, centers[j])
                    ])
                    results.update({
                        f'{path}/strains/values':
                            np.where(has_center, strains[j], np.nan),
                        f'{path}/strains/errors':
                            np.where(has_center, strain_errors_raw, np.nan),
                        f'{path}/strains/residuals':
                            np.where(
                                has_center,
                                (component_strains[material_name]['mean'] -
                                 strains[j]),
                                np.nan),
                    })

        # Get and subtract the detector baselines
        self._subtract_baselines()

        # Adjust the material properties
        _, buf = self._adjust_material_props(self.config.materials)
        if self.save_figures:
            self._figures.append((
                buf,
                f'{self.detector_config.detectors[0].get_id()}_'
                    'strainanalysis_material_config'))

        # Setup the results dict with the map axes values
        nxdata_ref = self._nxdata_detectors[0]
        axes = get_axes(nxdata_ref)
        if axes:
            num_points = nxdata_ref[axes[0]].size
            results = {a: nxdata_ref[a].nxdata for a in axes}
        else:
            axes = ['index']
            num_points = int(np.prod(nxdata_ref.nxsignal.shape[:-1]))
            results = {'index': np.arange(num_points)}
            for nxdata in self._nxdata_detectors:
                nxdata.attrs['axes'] = axes
                nxdata.index = NXfield(
                    np.arange(num_points),
                    'index')

        # Loop over the detectors to fill in the results dict
        normal_strains = []
        det_angles = []
        for energies, mask, mean_data, nxdata, detector in zip(
                self._energies, self._masks, self._mean_data,
                self._nxdata_detectors, self.detector_config.detectors):

            self.logger.debug(
                f'Beginning strain analysis for {detector.get_id()}')

            # Get the unique HKLs and lattice spacings for the strain
            # analysis materials
            hkls, ds, _, material_names = get_unique_hkls_ds_amps(
                self.config.materials, tth_max=detector.tth_max,
                tth_tol=detector.tth_tol)

            # Get the selected HKLs, lattice spacings, material names
            # and peak locations
            hkls = np.asarray([hkls[i] for i in detector.hkl_indices])
            ds = np.asarray([ds[i] for i in detector.hkl_indices])
            material_names = [
                material_names[i] for i in detector.hkl_indices]
            peak_locations = get_peak_locations(
                ds, detector.tth_calibrated)

            # Get the peaks to use in the fit
            use_peaks = _get_use_peaks(energies, mean_data, peak_locations)
            self._peak_fit_info.append({
                'hkls': ['_'.join(map(str, hkl)) for hkl in hkls],
                'materials': material_names,
                'nominal_peak_centers': peak_locations.tolist(),
                'peak_models': detector.peak_models,
                'use_peaks': use_peaks.tolist()})
            hkls_used = hkls[use_peaks]
            ds_used = ds[use_peaks]
            material_names_used = np.asarray(material_names)[use_peaks]
            peak_locations_used = peak_locations[use_peaks]
            num_peak_used = peak_locations_used.size

            # Get the masked energies and spectra for this detector
            energies_masked = energies[mask]
            intensities_masked = nxdata.nxsignal.nxdata[:,mask]
            mean_data_masked = mean_data[mask]
            map_shape = intensities_masked.shape

            # Get the masked energies and spectra after accounting
            # for unused peaks
            mask_used = None
            if num_peak_used != use_peaks.size:
                mask_ranges_used, _, _ = \
                    select_mask_and_hkls(
                        energies_masked, mean_data_masked, hkls,
                        ds, detector.tth_calibrated,
                        preselected_hkl_indices=[
                            i for i, j in enumerate(use_peaks) if j],
                        detector_id=detector.get_id(),
                        label='Sum of the spectra in the map',
                        interactive=False)
                mask_used = np.zeros((energies_masked.size)).astype(bool)
                indices = np.arange(energies_masked.size, dtype=np.int32)
                for min_, max_ in mask_ranges_used:
                    mask_used = np.logical_or(
                        mask_used,
                        np.logical_and(indices >= min_, indices < max_))
                energies_masked = energies_masked[mask_used]
                intensities_masked = intensities_masked[:,mask_used]
                mean_data_masked = mean_data_masked[mask_used]
            intensity_norms = intensities_masked.max(
                axis=intensities_masked.ndim-1)

            # Perform the unconstrained fit
            self.logger.info(f'Fitting detector {detector.get_id()} ...')
            fit_results = get_spectra_fits(
                np.squeeze(intensities_masked), energies_masked,
                peak_locations_used, detector, max_nfev=self.config.max_nfev,
                num_proc=self.config.num_proc, **self.run_config)
            self.logger.info('... done')

            # Perform a component-wise uniform fit
            component_hkl_indices = {}
            component_peak_indices = None
            if num_peak_used > 1:
                for material_name in set(material_names):
                    component_mask_ranges, hkl_indices, _ = \
                        select_mask_and_hkls(
                            energies_masked, mean_data_masked, hkls_used,
                            ds_used, detector.tth_calibrated,
                            preselected_hkl_indices=[
                                i for i, j in enumerate(
                                    material_names_used == material_name) if j],
                            detector_id=detector.get_id(),
                            label='Sum of spectra in the map ({material_name})',
                            interactive=False)
                    component_hkl_indices[material_name] = hkl_indices
                self.logger.info(
                    f'Fitting detector {detector.get_id()} (uniform)...')
                fit_results_uniform = get_spectra_fits(
                    np.squeeze(intensities_masked), energies_masked,
                    peak_locations_used, detector, fit_type='uniform',
                    component_hkl_indices=component_hkl_indices,
                    max_nfev=self.config.max_nfev,
                    num_proc=self.config.num_proc, **self.run_config)
                self.logger.info('... done')
                if len(component_hkl_indices) > 1:
                    component_peak_indices = num_peak_used*[None]
                    for name, hkl_indices in component_hkl_indices.items():
                        for i, index in enumerate(hkl_indices):
                            component_peak_indices[index] = (name, i)
                    assert None not in component_peak_indices

            # Get the strains
            centers = np.asarray([
                fit_results['best_values'][f'peak{i+1}_center']
                for i in range(num_peak_used)])
            amplitudes_vary = np.asarray([
                fit_results['best_vary'][f'peak{i+1}_amplitude']
                for i in range(num_peak_used)])
            strains, component_strains = _get_component_strains(
                centers, peak_locations_used[:,None], amplitudes_vary,
                material_names_used.tolist())

            # Insert the peaks omitted from the fit due to
            # find_peak_cutoff
            insert_peak_indices = [
                vv-ii for ii, vv in enumerate(
                    i for i, v in enumerate(use_peaks) if not v)]

            # Store results as full arrays (leading axis = num_points)
            det_id = detector.get_id()
            path = f'{det_id}/data'
            results.update({
                f'{path}/intensity': nxdata.nxsignal.nxdata[:,mask],
                f'{path}/norm': intensity_norms,
            })
            best_fits_masked = _store_global_fit_results(
                results, fit_results, insert_peak_indices, mask_used,
                map_shape, num_peak_used, det_id)
            if num_peak_used > 1:
                _store_global_fit_results(
                    results, fit_results_uniform, insert_peak_indices,
                    mask_used, map_shape, num_peak_used, det_id,
                    component_peak_indices=component_peak_indices,
                    fit_type='uniform')
            _store_peak_fit_results(
                results, fit_results, hkls, material_names, use_peaks,
                det_id, component_strains=component_strains)
            if num_peak_used > 1:
                _store_peak_fit_results(
                    results, fit_results_uniform, hkls, material_names,
                    use_peaks, det_id,
                    component_peak_indices=component_peak_indices,
                    fit_type='uniform')

            if self.json_results:
                raise RuntimeError('self.json_results needs testing')
                # Include placeholder values for unused peaks in results
                placeholder = np.full(num_points, np.nan)
                material_names_unused = np.asarray(material_names)[~use_peaks]
                for j, (hkl, material_name) in enumerate(zip(
                        hkls[~use_peaks], material_names_unused)):
                    hkl_name = '_'.join(str(hkl)[1:-1].split(' '))
                    fitparams = ('amplitudes', 'centers', 'sigmas', 'strains')
                    if detector.peak_models == 'pvoigt':
                        fitparams = (*fitparams, 'fractions')
                    for fitparam in fitparams:
                        fitquants = ('values', 'errors')
                        if fitparam == 'strains':
                            fitquants = (*fitquants, 'residuals')
                        for fitquant in fitquants:
                            key = str(
                                f'{det_id}/{material_name}/unconstrained/'
                                f'{hkl_name}/{fitparam}/{fitquant}'
                            )

                            results.update({key: placeholder})

            # Create an animation of the fit points
            if (not self.config.skip_animation
                    and (self.interactive or self.save_figures)):
                self._create_animation(
                    nxdata, energies_masked, intensities_masked,
                    intensity_norms, best_fits_masked, detector.get_id())

        return results


class EddSimProcessor(Processor):
    """Processor to create simulated EDD detector data.

    :ivar config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.EddSimConfig`.
    :vartype config: dict, optional
    :ivar detector_config: Initialization parameters for an instance of
        :class:`~CHAP.edd.models.MCADetectorConfig`. Defaults to the
        detector configuration of the raw detector data.
    :vartype detector_config: dict, optional
    """

    pipeline_fields: dict = Field(
        default = {
#            'config': 'edd.models.EddSimConfig',
            'detector_config': {
                'schema': 'common.models.map.MCADetectorConfig',
                'merge_key_paths': {'key_path': 'detectors/id', 'type': int}},
        },
        init_var=True)
    config: EddSimConfig
    detector_config: MCADetectorConfig

    @model_validator(mode='before')
    @classmethod
    def validate_eddsimprocessor_before(cls, data):
        """Validate the `EddSimProcessor` class attributes.

        :param data:
            `Pydantic <https://github.com/pydantic/pydantic>`__
            validator data object.
        :type data: dict
        :return: Currently validated class attributes.
        :rtype: dict
        """
        if isinstance(data, dict):
            detector_config = data.pop('detector_config', {})
            #detector_config['processor_type'] = 'simulation'
            detector_config['processor_type'] = 'calibration'
            data['detector_config'] = detector_config
        return data

    def process(self, data):
        """Return the simulated detector data as a file tree in
        `NeXus <https://www.nexusformat.org>`__ format, suitable to
        write with :class:`~CHAP.common.writer.FileTreeWriter`.

        :param data: Input data.
        :type data: list[PipelineData]
        :return: Simulated detector data.
        :rtype: PipelineData
        """
        # System modules
        from datetime import datetime
        import random

        # Third party modules
        from nexusformat.nexus import (
            NXdata,
            NXdetector,
            NXentry,
            NXfield,
            NXlink,
            NXinstrument,
            NXroot,
            NXsubentry,
        )
        from json import dumps

        # Local modules
        from CHAP.edd.utils import (
            get_peak_locations,
            get_unique_hkls_ds_amps,
        )
        from CHAP.utils.models import PEAK_LIKE_MODELS

        def ran_uni():
            return random.random()-0.5

        # Initialize the random number generators
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        # Create the SPEC file header
        independent_dimensions = self.config.independent_dimensions
        dim_names = ''
        for dim in independent_dimensions:
            if dim.data_type != 'scan_column':
                raise NotImplementedError(
                    f'{dim["data_type"]} not yet '
                    'implemented as independent dimension data type')
            dim_names += dim.name
        spec_filename = os.path.join(
            self.outputdir, f'{self.config.sample_name}/spec.log')
        spec_file = [f'#F {spec_filename}']
        spec_file.append('#E 0')
        spec_file.append(
            f'#D {datetime.now().strftime("%a %b %d %I:%M:%S %Y")}')
        spec_file.append(f'#C spec  User = chess_{self.config.station}\n')
        spec_file.append(f'#O0 {dim_names}')
        spec_file.append('')

        # Create the Bragg peak locations and amplitudes
        hkls, ds, amps, material_names = get_unique_hkls_ds_amps(
            self.config.materials)
        peak_locations = get_peak_locations(ds, self.config.tth)

        # Create and add the detector data and SPEC file scan info
        if self.config.peak_models == 'gaussian':
            sigma_factor = 2*np.sqrt(2*np.log(2))
            fwhm_factor = 1 / sigma_factor
            height_factor = 0.5*np.sqrt(np.pi/np.log(2))
            amplitude_factor = 1 / (np.sqrt(2*np.pi))
        else:
            raise NotImplementedError(
                f'Peak model {self.config.peak_models} not yet implemented')
        peak_sigma = float(fwhm_factor*self.config.fwhm)
        peak_sigma_xrf = float(fwhm_factor*self.config.fwhm_xrf)
        parameters = [{'name': 'amplitude', 'value': 1}]
        if self.config.peak_models == 'pvoigt':
            parameters['fraction'] = self.config.pvoigt_fraction
        peak_model = PEAK_LIKE_MODELS[self.config.peak_models](
            model_type=self.config.peak_models,
            parameters=parameters)
        a, b, c = tuple(self.config.energy_calibration_coeffs)
        a_range, b_range, c_range = tuple(
            self.config.energy_calibration_coeffs_range)
        channel_bins = np.array(range(self.config.num_bins))
        nxentry = NXentry()
        rel_height_cutoff = self.config.rel_height_cutoff
        sim_config = {
            'peak_models': self.config.peak_models,
            'scan_numbers': self.config.scan_numbers,
            'detectors': {detector.get_id():{
                              material:{} for material in set(material_names)}
                          for detector in self.detector_config.detectors},
        }
        num_scan = len(self.config.scan_numbers)
        for n_scan, scan_number in enumerate(self.config.scan_numbers):
            # Create the detector data
            spectra = []
            for detector in self.detector_config.detectors:
                energies = (
                    ((a + a_range*ran_uni())*channel_bins +
                     b + b_range*ran_uni())*channel_bins +
                    c + c_range*ran_uni())
                mask = energies > self.config.e_low
                intensities = np.zeros_like(energies, dtype=np.float64)
                energies_masked = energies[mask]
                intensities[mask] = (
                    ((energies_masked/self.config.e_crit)**(-2/3)) * np.exp(
                        -energies_masked/self.config.e_crit -
                        (self.config.e_be_low/energies_masked)**3))
                # Add Fluorescence peaks for a calibration sample
                spectrum_xrf = np.zeros(
                    (self.config.num_bins), dtype=np.float64)
                if self.config.sample_type == 'calibration':
                    if len(set(material_names)) != 1:
                        raise NotImplementedError(
                            'Multiple materials for a calibration simulation '
                            'not yet implemented')
                    peak_info = sim_config['detectors'][detector.get_id()]\
                        [material_names[0]]
                    num_peak = len(self.config.peak_energies_xrf)
                    assert num_peak == len(self.config.peak_amplitudes_xrf)
                    peak_names = []
                    centers = []
                    heights = []
                    sigmas = []
                    for n, (e_xrf, amp) in enumerate(zip(
                            self.config.peak_energies_xrf,
                            self.config.peak_amplitudes_xrf)):
                        if e_xrf > self.config.max_energy_kev:
                            continue
                        peak_name = f'xrf_peak_{n}'
                        if peak_name not in peak_info:
                            peak_info[peak_name] = {
                                'amplitudes': [], 'centers': [], 'sigmas': []}
                        peak_info[peak_name]['centers'].append(e_xrf)
                        peak_names.append(peak_name)
                        heights.append(amplitude_factor*amp/peak_sigma_xrf)
                        sigmas.append(peak_sigma_xrf)
                        peak_info[peak_name]['sigmas'].append(peak_sigma_xrf)
                        spectrum_xrf += peak_model.eval(
                            energies, amplitude=amp, sigma=peak_sigma_xrf,
                            center=e_xrf)
                    norm = 0.5*self.config.intensity_norm/spectrum_xrf.max()
                    spectrum_xrf *= norm
                    fwhms = sigma_factor*np.asarray(sigmas)
                    heights = norm*np.asarray(heights)
                    for peak_name, height, fwhm in zip(
                            peak_names, heights, fwhms):
                        peak_info[peak_name]['amplitudes'].append(float(
                            height_factor*height*fwhm))
                # Add Bragg peaks
                strain = (n_scan/max(1, num_scan-1)) * (
                    self.config.strain+self.config.strain_range*ran_uni())
                # Quadratic approximation of scale factor from strain
                #scale_factor = 2 - np.sqrt(1 + 2*strain)
                # Cubic approximation of scale factor from strain
                qq = 0.625 + 1.5*strain
                sqrt_delta = np.sqrt(qq**2 + 27./64.)
                scale_factor = \
                    1.5 + (sqrt_delta-qq)**(1/3) - (sqrt_delta+qq)**(1/3)
                spectrum = np.zeros((self.config.num_bins), dtype=np.float64)
                peak_names = []
                centers = []
                heights = []
                sigmas = []
                amp_max = amps.max()
                peak_info = sim_config['detectors'][detector.get_id()]
                for e_bragg, amp, hkl, material_name in zip(
                        peak_locations, amps, hkls, material_names):
                    if (rel_height_cutoff is not None
                            and amp < rel_height_cutoff*amp_max):
                        continue
                    center = scale_factor*(
                        e_bragg + self.config.peak_position_range*ran_uni())
                    if center < 0 or center > self.config.max_energy_kev:
                        continue
                    if material_name not in peak_info:
                        peak_info[material_name] = {}
                    peak_name = '_'.join(str(v) for v in hkl)
                    if peak_name not in peak_info[material_name]:
                       peak_info[material_name][peak_name] = {
                          'amplitudes': [], 'centers': [], 'sigmas': []}
                    peak_names.append((material_name, peak_name))
                    centers.append(center)
                    peak_info[material_name][peak_name]['centers'].append(
                        float(center))
                    sigma = np.sqrt(
                        peak_sigma**2+self.config.fano*self.config.eps*center)
                    heights.append(amplitude_factor*amp/sigma)
                    sigmas.append(sigma)
                    peak_info[material_name][peak_name]['sigmas'].append(
                        float(sigma))
                    spectrum += peak_model.eval(
                        energies, amplitude=amp, sigma=sigma, center=center)
                spectrum *= np.sqrt(intensities)
                norm = self.config.intensity_norm/spectrum.max()
                spectrum *= norm
                peak_intensities = np.interp(centers, energies, intensities)
                fwhms = sigma_factor*np.asarray(sigmas)
                heights = [
                    norm*height*np.sqrt(intensity)
                    for height, intensity in zip(heights, peak_intensities)]
                for (material_name, peak_name), height, fwhm in zip(
                        peak_names, heights, fwhms):
                    peak_info[material_name][peak_name]['amplitudes'].append(
                        float(height_factor*height*fwhm))
                spectra.append(
                    spectrum + spectrum_xrf +
                    self.config.intensity_norm*(
                        5*self.config.spectrum_noise +
                        np.random.normal(
                            size=self.config.num_bins,
                            scale=self.config.spectrum_noise)))
            spectra = np.expand_dims(spectra, axis=0)
            np.fmax(spectra, 0, out=spectra)

            # Add the detector data to output
            nxentry_spectra = NXentry(
                data=NXdata(NXfield(
                    spectra.astype(np.uint32), name='data', dtype=np.uint32)),
                instrument=NXinstrument(
                    detector=NXdetector(
                        data=NXlink(target='/entry/data/data'))),
            )
            field_name = f'{self.config.sample_name}_{scan_number:03d}'
            nxentry[field_name] = nxentry_spectra
            nxentry[field_name].attrs['schema'] = 'hdf5'
            scandir = os.path.join(
                self.outputdir, f'{self.config.sample_name}/{scan_number}/edd')
            filename = \
                f'{self.config.sample_name}_{scan_number:03d}_xps23_000.hdf5'
            nxentry[field_name].attrs['filename'] = os.path.join(
                scandir, filename)

            # Add SPEC file scan info
            spec_file.append(f'#S {scan_number}  tseries 1 1.0 0')
            spec_file.append(
                f'#D {datetime.now().strftime("%a %b %d %I:%M:%S %Y")}')
            coords = ' '.join(
                str(n_scan/max(1, num_scan-1)) for _ in independent_dimensions)
            spec_file.append(f'#P0 {coords}')
            spec_file.append('#N 1')
            spec_file.append(f'#L {dim_names}')
            spec_file.append(f'{coords}')
            spec_file.append('')

        # Add spec file to output
        nxentry.spec = NXsubentry()
        nxentry.spec.data = spec_file
        nxentry.spec.attrs['schema'] = 'txt'
        nxentry.spec.attrs['filename'] = spec_filename

        # Add peak info to output
        nxentry.sim_config = NXsubentry()
        nxentry.sim_config.data = dumps(sim_config)
        nxentry.sim_config.attrs['schema'] = 'yaml'
        nxentry.sim_config.attrs['filename'] = os.path.join(
            self.outputdir, f'{self.config.sample_name}/peak_config.yaml')

        return NXroot(entry=nxentry)


if __name__ == '__main__':
    # Local modules
    from CHAP.processor import main

    main()
