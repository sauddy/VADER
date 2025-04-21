from setuptools import find_packages, setup

# Read dependencies from requirements.txt
with open("requirements.txt", encoding="utf-8") as f:
    required_packages = f.read().splitlines()

setup(
    name="DPNNet-VAE",
    version="0.1",
    packages=find_packages(),
    install_requires=required_packages,
    python_requires=">=3.6",
)