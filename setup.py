"""Setup script for swin_transformer package."""
from setuptools import setup, find_packages

setup(
    name="swin_transformer",
    version="1.0.0",
    description="Production-ready Swin Transformer V1/V2 implementation in PyTorch",
    author="Swin Transformer Team",
    python_requires=">=3.8",
    packages=find_packages(exclude=["tests*"]),
    install_requires=[
        "torch>=1.10.0",
        "torchvision>=0.11.0",
        "einops>=0.6.0",
        "timm>=0.9.0",
        "pyyaml>=6.0",
        "numpy>=1.21.0",
        "pillow>=9.0.0",
        "tqdm>=4.64.0",
    ],
    extras_require={
        "training": [
            "tensorboard>=2.10.0",
            "scipy>=1.7.0",
            "fvcore>=0.1.5",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
