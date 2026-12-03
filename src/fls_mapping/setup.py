from catkin_pkg.python_setup import generate_distutils_setup
from setuptools import setup

setup(**generate_distutils_setup(
    packages=['fls_mapping'],
    package_dir={'': 'src'},
))
