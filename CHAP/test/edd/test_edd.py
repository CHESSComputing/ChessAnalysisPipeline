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
from CHAP.common.writer import FileTreeWriter#, YAMLWriter, NexusWriter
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
        sample_name = 'ceria'
        calibration_sim_config = {
            'energy_calibration_coeffs_range': [0.0, 0.0, 0.0],
            'peak_position_range': 0.0,
            'sample_name': sample_name,
            'spectrum_noise': 0.0,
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
        map_config = YAMLReader.run(filename='map_config.yaml', **run_config)
        data.append(PipelineData(
            data=map_config, schema='common.models.map.MapConfig'))
        calibration_data = SpecReader.run(
            config={
                'station': map_config['station'],
                'experiment_type': map_config['experiment_type'],
                'sample': {'name': sample_name},
                'spec_scans': [
                    {'spec_file': f'../raw/{sample_name}/spec.log',
                     'scan_numbers': 1}],
            },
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
#        YAMLWriter.run(
#            data=[PipelineData(data=energy_calibration_config)],
#            filename='energy_calibration_result.yaml', force_overwrite=True, **run_config)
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
#        YAMLWriter.run(
#            data=[PipelineData(data=tth_calibration_config)],
#            filename='tth_calibration_result.yaml', force_overwrite=True, **run_config)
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

        # Create simulated multi material data without any noise
        sample_name = map_config['sample']['name']
        multi_material_sim_config = {
            'energy_calibration_coeffs_range': [0.0, 0.0, 0.0],
            'materials': [
                {'material_name': 'Ag', 'sgnum': 225,
                 'lattice_parameters': 4.05},
                {'material_name': 'Cu', 'sgnum': 225,
                 'lattice_parameters': 3.64}],
            'peak_position_range': 0.0,
            'sample_name': sample_name,
            'sample_type': 'strainanalysis',
            'spectrum_noise': 0.0,
            'strain': 0.01,
            'strain_range': 0.0,
            'tth': calibration_sim_config['tth'],
        }
        multi_material_sim = EddSimProcessor.run(
            config=multi_material_sim_config, detector_config=detector_config,
            outputdir='raw', **run_config)
        FileTreeWriter.run(
            data=[PipelineData(data=multi_material_sim)], force_overwrite=True,
            make_dirs=True, outputdir='raw', **run_config)

        # Create multi material data map
        multi_material_map = MapProcessor.run(
            config=map_config,
            detector_config={'detectors': [{'id': 0}, {'id': 12}, {'id': 22}]},
            **run_config)
#        NexusWriter.run(
#            data=[PipelineData(data=multi_material_map)],
#            filename='map.nxs', force_overwrite=True, **run_config)
        data.append(PipelineData(
            name='MapProcessor', data=multi_material_map,
            schema='common.models.map.MapConfig'))
        logging.info('Matching "map.nxs"')
        match, error_msg = nxs_match(
            multi_material_map,
            NexusReader.run(filename='../expected/map.nxs', **run_config))
        if not match:
            raise AssertionError(error_msg)

        # Perform multi material strain analysis
        multi_material_strain = StrainAnalysisProcessor.run(
            data=data,
            config={
                'materials': multi_material_sim_config['materials'],
                'num_proc': 1},
            detector_config={'energy_mask_ranges': [[92, 145]]},
            save_figures=False, **run_config)
#        NexusWriter.run(
#            data=[PipelineData(data=multi_material_strain)],
#            filename='strain_map.nxs', force_overwrite=True, **run_config)
        logging.info('Matching "strain_map.nxs"')
        match, error_msg = nxs_match(
            multi_material_strain,
            NexusReader.run(filename='../expected/strain_map.nxs',
                **run_config))
        if not match:
            raise AssertionError(error_msg)
