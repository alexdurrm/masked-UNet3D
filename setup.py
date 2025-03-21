from os import path

from setuptools import find_packages
from setuptools import setup

this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()
setup(
    name="masked_unet",
    version="0.1.0",
    license='MIT License',

    author="Alexandre Durrmeyer",
    author_email="alexandre.durrmeyer@inrae.fr",

    description="Modified U-Net3D for learning single-cell geometric division rules",

    long_description=long_description,
    long_description_content_type="text/markdown",

    packages=find_packages(exclude=('tests',)),

    install_requires=[
        "numpy",
        "pandas",
        "tifffile",
        "matplotlib",
        "einops",
        "PyYAML",
        "scipy",
        "tqdm",
        "attrs",
        "ray",
        "tensorboard",
        "torch",
        "torch-vision",
        "scipy",
        "seaborn",
        "torchsummary",
        "ray",
    ],

    include_package_data=True,

    classifiers=[
        'Programming Language :: Python',
        'Programming Language :: Python :: 3.11',
    ],
)

