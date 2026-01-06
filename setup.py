#!/usr/bin/env python3
"""
Medical Anomaly Detection - Setup Script

Installation script for the medical anomaly detection framework.

Author: Medical AI Research Team
License: MIT
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

# Read requirements
requirements = []
with open('requirements.txt') as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name="medical-anomaly-detection",
    version="1.0.0",
    author="Medical AI Research Team",
    author_email="research@medical-ai.com",
    description="Masked Autoencoders for Medical Image Anomaly Detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/tushkr3/Medical-anomaly-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "medical": [
            "nibabel>=3.2.0",
            "pydicom>=2.2.0",
            "SimpleITK>=2.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "mae-pretrain=main_pretrain:main",
            "mae-finetune=main_finetune:main",
            "mae-evaluate=evaluate_sup:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)