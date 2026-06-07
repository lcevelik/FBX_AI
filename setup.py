from setuptools import setup, find_packages

setup(
    name="fbx_ai",
    version="0.1.0",
    description="AI-Powered FBX 3D Model Intelligence",
    author="Libor Cevelik",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "trimesh>=4.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "click>=8.1.0",
        "rich>=13.0.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "full": [
            "open3d>=0.17.0",
            "pyfqmr>=0.0.5",
            "pyvista>=0.42.0",
            "torch>=2.0.0",
            "onnxruntime>=1.15.0",
            "jinja2>=3.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "fbx_ai=fbx_ai.cli:main",
        ],
    },
)
