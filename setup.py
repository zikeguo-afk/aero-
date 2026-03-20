from setuptools import find_packages, setup

setup(
    name="aero",
    version="0.1.0",
    description="Functional replication of AI Design Agents workflow without large 3D downloads",
    python_requires=">=3.9",
    package_dir={"": "src"},
    packages=find_packages("src"),
    install_requires=[
        "numpy>=1.24",
        "Pillow>=10.0",
    ],
    extras_require={
        "clip": ["torch>=2.1", "transformers>=4.39"],
        "dev": ["pytest>=8.0"],
    },
    entry_points={
        "console_scripts": [
            "aero=aero_agents.cli:main",
        ],
    },
)
