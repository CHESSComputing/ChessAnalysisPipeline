#!/usr/bin/env python
"""
Standard python setup.py file
to build     : python setup.py build
to install   : python setup.py install --prefix=<some dir>
to clean     : python setup.py clean
to build doc : python setup.py doc
to run tests : python setup.py test
"""

import os
import setuptools

# [set version]
version = 'PACKAGE_VERSION'
# [version set]

def datafiles(idir, pattern=None):
    """Return list of data files in provided relative dir"""
    files = []
    for dirname, dirnames, filenames in os.walk(idir):
        for subdirname in dirnames:
            files.append(os.path.join(dirname, subdirname))
        for filename in filenames:
            if  filename[-1] == '~':
                continue
            # match file name pattern (e.g. *.css) if one given
            if pattern and not fnmatch.fnmatch(filename, pattern):
                continue
            files.append(os.path.join(dirname, filename))
    return files

data_files = datafiles('examples')

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="ChessAnalysisPipeline",
    version=version,
    author="Keara Soloway, Rolf Verberg, Valentin Kuznetsov",
    author_email="",
    description="CHESS analysis pipeline framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/CHESSComputing/ChessAnalysisPipeline",
    packages=[
        'CHAP',
        'CHAP.common',
        'CHAP.common.models',
        'CHAP.edd',
        'CHAP.giwaxs',
        'CHAP.inference',
        'CHAP.saxswaxs',
        'CHAP.sin2psi',
        'CHAP.tomo',
        'CHAP.utils',
        'CHAP.foxden',
        'CHAP.xrf',
        'MLaaS',
    ],
    package_dir={
        'CHAP': 'CHAP',
        'CHAP.common': 'CHAP/common',
        'CHAP.common.models': 'CHAP/common/models',
        'CHAP.edd': 'CHAP/edd',
        'CHAP.giwaxs': 'CHAP/giwaxs',
        'CHAP.inference': 'CHAP/inference',
        'CHAP.saxswaxs': 'CHAP/saxswaxs',
        'CHAP.sin2psi': 'CHAP/sin2psi',
        'CHAP.tomo': 'CHAP/tomo',
        'CHAP.foxden': 'CHAP/foxden',
        'CHAP.utils': 'CHAP/utils',
        'CHAP.xrf': 'CHAP/xrf',
        'MLaaS': 'MLaaS',
    },
    package_data={
        'examples': data_files,
    },
    entry_points={
        'console_scripts': [
            'CHAP = CHAP.runner:main',
            'saxswaxs-server = CHAP.saxswaxs.server.server:run',
            'xrf-map = CHAP.xrf.raw_data_cli:run',
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.11',
    install_requires=[
        'numpy',
        'pydantic',
        'pyyaml',
    ],
    extras_require={
        'edd': [
            'numpy==2.4.6',
            'pydantic==2.13.5',
            'hexrd==0.10.6',
            'lmfit==1.3.4',
            'nexpy==2.1.0',
            'nexusformat==2.1.0',
            'scipy==1.17.1',
            'sympy==1.14.0',
            'chess-scanparsers',
        ],
        'foxden': [],
        'inference': [
            'requests==2.28.2',
        ],
        'giwaxs': [
            'numpy==2.4.6',
            'pydantic==2.13.5',
            'nexpy==2.1.0',
            'nexusformat==2.1.0',
            'pyfai==2026.9.0',
            'chess-scanparsers',
        ],
        'hdrm': [
            'hexrd==0.9.11',
            'mpi4py==4.1.1',
            'nexpy==2.0.0',
            'pyfai==2025.12.1',
            'scikit-image==0.25.2',
            'chess-scanparsers'
        ],
        'saxswaxs': [
            'numpy==2.4.6',
            'pydantic==2.13.5',
            'lmfit==1.3.4',
            'nexpy==2.1.0',
            'nexusformat==2.1.0',
            'pyfai==2026.9.0',
            'scipy==1.17.1',
            'sympy==1.14.0',
            'zarr==3.1.6',
            'chess-scanparsers',
        ],
        'tomo': [
            'numpy==2.4.6',
            'pydantic==2.13.5',
            'astra-toolbox==2.5.0',
            'lmfit==1.3.4',
            'nexpy==2.1.0',
            'nexusformat==2.1.0',
            'scipy==1.17.1',
            'sympy==1.14.0',
            'tomopy==1.15.3',
            'chess-scanparsers',
        ],
        'xrf': [
            'chess-scanparsers'
        ],
    }
)
