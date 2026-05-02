from setuptools import setup, find_packages

setup(
    name="streaming-video-analyzer",
    version="0.4.1",
    description="Real-time multi-model video understanding pipeline",
    author="Alex Santia",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "opencv-python>=4.9.0",
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "transformers>=4.40.0",
        "ultralytics>=8.2.0",
        "faster-whisper>=1.1.0",
        "numpy>=1.26.0",
        "av>=12.0.0",
        "aiohttp>=3.9.0",
        "fastapi>=0.111.0",
        "websockets>=12.0.0",
        "redis>=5.0.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0", "black>=24.0"],
        "amd": ["rocrate>=0.8.0"],
    },
    entry_points={
        "console_scripts": [
            "sva-run=scripts.run_analyzer:main",
        ],
    },
)