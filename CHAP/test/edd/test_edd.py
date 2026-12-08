"""pytest-style unittests for CHAP.edd.processor module."""

# System modules
import logging
import os
import shutil

# Third party modules
import pytest

# Local modules
from CHAP.pipeline import (
    PipelineData,
    PipelineItem,
)
from CHAP.common.processor import MapProcessor
from CHAP.common.reader import (
    NexusReader,
    SpecReader,
    YAMLReader,
)
from CHAP.common.writer import FileTreeWriter
from CHAP.edd.processor import *
from CHAP.utils.comparators import (
    dict_or_listlike_match,
    nxs_match,
)

class TestEdd:

    def test(self):
        run_config = {
            'root': 'CHAP/test/edd',
            'inputdir': 'input',
            'interactive': False,
            'log_level': 'WARNING',
        }

        # Create simulated calibration data without any noise
        map_config = YAMLReader.run(
            filename='map_config_ceria.yaml', **run_config)
        sample_name = map_config['sample']['name']
        station = map_config['station']
        experiment_type = map_config['experiment_type']
        calibration_sim_config = {
            'energy_calibration_coeffs_range': [0.0, 0.0, 0.0],
            'experiment_type': experiment_type,
            'independent_dimensions': map_config['independent_dimensions'],
            'peak_position_range': 0.0,
            'sample_name': sample_name,
            'spectrum_noise': 0.0,
            'station': station,
            'strain': 0.0,
            'tth': 5.1,
        }
        detector_config = YAMLReader.run(
            filename='xps23_config.yaml', **run_config)
        data = [PipelineData(
            data=detector_config, schema='edd.models.MCADetectorConfig')]
        calibration_sim = EddSimProcessor.run(
            config=calibration_sim_config, detector_config=detector_config,
            outputdir='raw', **run_config)
        FileTreeWriter.run(
            data=[PipelineData(data=calibration_sim)], force_overwrite=True,
            make_dirs=True, outputdir='raw', **run_config)

        # Read simulated calibration data
        calibration_data = SpecReader.run(
            config=map_config,
            detector_config={'detectors': [{'id': 0}, {'id': 11}, {'id': 22}]},
            **run_config)
        data.append(PipelineData(name='SpecReader', data=calibration_data))

        # Run the energy calibration
        energy_calibration_config = MCAEnergyCalibrationProcessor.run(
            data=data,
            detector_config={
                'detectors': [{'id': 0}, {'id': 1}, {'id': 11}],
                'mask_ranges': [[650, 850]]},
            remove=False, save_figures=False, **run_config)
        data.append(PipelineData(
            name='MCAEnergyCalibrationProcessor',
            data=energy_calibration_config,
            schema='edd.models.MCAEnergyCalibrationConfig'))
        logging.info('Matching result MCAEnergyCalibrationProcessor')
        match, error_msg = dict_or_listlike_match(
            energy_calibration_config,
            YAMLReader.run(
                filename='../expected/energy_calibration_result.yaml',
                **run_config))
        if not match:
            raise AssertionError(error_msg)

        # Run the tth calibration
        tth_calibration_config = MCATthCalibrationProcessor.run(
            data=data,
            config={'tth_initial_guess': calibration_sim_config['tth']},
            detector_config={'energy_mask_ranges': [[65, 175]]},
            save_figures=False, **run_config)
        data.append(PipelineData(
            name='MCATthCalibrationProcessor', data=tth_calibration_config,
            schema='edd.models.MCATthCalibrationConfig'))
        tth_calibration_config_expected = YAMLReader.run(
            filename='../expected/tth_calibration_result.yaml', **run_config)
        logging.info('Matching result MCATthCalibrationProcessor')
        match, error_msg = dict_or_listlike_match(
            tth_calibration_config,
            YAMLReader.run(
                filename='../expected/tth_calibration_result.yaml',
                **run_config))
        if not match:
            raise AssertionError(error_msg)

        # Create simulated single material data without any noise
        map_config = YAMLReader.run(filename='map_config_sm.yaml', **run_config)
        assert map_config['experiment_type'] == experiment_type
        assert map_config['station'] == station
        sample_name = map_config['sample']['name']
        sim_config = {
            'energy_calibration_coeffs_range': [0.0, 0.0, 0.0],
            'experiment_type': experiment_type,
            'independent_dimensions': map_config['independent_dimensions'],
            'materials': [
                {'material_name': 'idk', 'sgnum': 194,
                 'lattice_parameters': [2.9216732860334176, 4.660274622008106],
                }],
            'peak_position_range': 0.0,
            'sample_name': sample_name,
            'sample_type': 'strainanalysis',
            'scan_numbers': map_config['spec_scans'][0]['scan_numbers'],
            'spectrum_noise': 0.0,
            'station': station,
            'strain': 0.01,
            'strain_range': 0.0,
            'tth': calibration_sim_config['tth'],
        }
        material_sim = EddSimProcessor.run(
            config=sim_config, detector_config=detector_config,
            outputdir='raw', **run_config)
        FileTreeWriter.run(
            data=[PipelineData(data=material_sim)], force_overwrite=True,
            make_dirs=True, outputdir='raw', **run_config)

        # Create single material data map
        material_map = MapProcessor.run(
            config=map_config,
            detector_config={'detectors': [{'id': 0}, {'id': 11}, {'id': 22}]},
            **run_config)
        data.append(PipelineData(
            name='MapProcessor', data=material_map,
            schema='common.models.map.MapConfig'))
        logging.info('Matching "map_sm.nxs"')
        match, error_msg = nxs_match(
            material_map,
            NexusReader.run(filename='../expected/map_sm.nxs', **run_config))
        if not match:
            raise AssertionError(error_msg)

        # Perform single material strain analysis
        material_strain = StrainAnalysisProcessor.run(
            data=data,
            config={
                'materials': sim_config['materials'],
                'num_proc': 1},
            detector_config={'energy_mask_ranges': [[90, 115]]},
            save_figures=False, **run_config)
        logging.info('Matching "strain_map_sm.nxs"')
        match, error_msg = nxs_match(
            material_strain,
            NexusReader.run(filename='../expected/strain_map_sm.nxs',
                **run_config))
        if not match:
            raise AssertionError(error_msg)

        # Create simulated multi material data without any noise
        map_config = YAMLReader.run(filename='map_config_mm.yaml', **run_config)
        assert map_config['experiment_type'] == experiment_type
        assert map_config['station'] == station
        sample_name = map_config['sample']['name']
        sim_config.update({
            'materials': [
                {'material_name': 'Ag', 'sgnum': 225,
                 'lattice_parameters': 4.05},
                {'material_name': 'Cu', 'sgnum': 225,
                 'lattice_parameters': 3.64}],
            'num_scans': map_config['spec_scans'][0]['scan_numbers'],
            'sample_name': sample_name,
        })
        material_sim = EddSimProcessor.run(
            config=sim_config, detector_config=detector_config,
            outputdir='raw', **run_config)
        FileTreeWriter.run(
            data=[PipelineData(data=material_sim)], force_overwrite=True,
            make_dirs=True, outputdir='raw', **run_config)

        # Create multi material data map
        material_map = MapProcessor.run(
            config=map_config,
            detector_config={'detectors': [{'id': 0}, {'id': 12}, {'id': 22}]},
            **run_config)
        data.append(PipelineData(
            name='MapProcessor', data=material_map,
            schema='common.models.map.MapConfig'))
        logging.info('Matching "map_mm.nxs"')
        match, error_msg = nxs_match(
            material_map,
            NexusReader.run(filename='../expected/map_mm.nxs', **run_config))
        if not match:
            raise AssertionError(error_msg)

        # Perform multi material strain analysis
        tth_calibration_config = YAMLReader.run(
            filename='../expected/tth_calibration_result.yaml', **run_config)
        data.append(PipelineData(
            name='MCATthCalibrationProcessor', data=tth_calibration_config,
            schema='edd.models.MCATthCalibrationConfig'))
        material_strain = StrainAnalysisProcessor.run(
            data=data,
            config={
                'materials': sim_config['materials'],
                'num_proc': 1},
            detector_config={'energy_mask_ranges': [[92, 145]]},
            save_figures=False, **run_config)
        logging.info('Matching "strain_map_mm.nxs"')
        match, error_msg = nxs_match(
            material_strain,
            NexusReader.run(filename='../expected/strain_map_mm.nxs',
                **run_config))
        if not match:
            raise AssertionError(error_msg)
