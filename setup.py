from setuptools import setup, find_packages

setup(
    name="muse",
    version="0.0.1",
    description="MUSE: Multimodal Uncertainty Quantification of State Estimation",
    packages=find_packages(include=["muse", "muse.*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy<2",
        "omegaconf",
        "hydra-core",
        "einops",
        "transformers==4.44.0",
        "pandas",
        "matplotlib",
        "scipy",
        "tqdm",
        "scikit-learn",
        "pyyaml",
        "natsort",
        "numpy-quaternion",
        "opencv-python-headless",
    ],
    extras_require={
        "wandb": ["wandb"],
        "rosbag": ["rosbags"],
    },
)
