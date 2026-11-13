# Zebrafish_Optic_Cup_invagination

## About
The theory pipeline for our work on zebrafish optic cup (OC) initial invagination (https://doi.org/10.1101/2025.08.21.671431). We model the OC as a spring lattice using both simplified and experimentally derived meshes. We simulate different spontaneous strain patterns on these meshes to understand the initial driving mechanism of OC invagination. We infer a proposed mechanism using experimental evidence and construct a simulation that qualitatively captures the same behaviour. 
## Folders

* **`Notebooks/`**: Jupyter notebooks for mesh construction, spring lattice simulations, parameter sweeps, and quantitative analysis:
  * `Mesh Generation - 4 layers.ipynb`: Constructs simplified elliptic spring-lattice meshes for both apical-only and full (apical + basal) geometries.
  * `ZFOC_geometry_apical.ipynb`: Simulates spontaneous strain patterns on the experimentally reconstructed apical optic cup geometry.
  * `ZFOC_geometry_full.ipynb`: Simulates spontaneous strain patterns on the experimentally reconstructed full optic cup geometry.
  * `ZFOC_radial_lense_apical.ipynb`: Tests isotropic and anisotropic strain patterns on an idealized 2-layer apical lens lattice.
  * `ZFOC_radial_lense_full.ipynb`: Runs single simulations and multi-parameter sweeps over the idealized full 4-layer optic cup lattice.
  * `ZFOC_sweep_analysis.ipynb`: Quantitative analysis of sweep outputs, cross-section shape classification, curvature extraction, and generation of publication figures (Figure 4).
* **`methods/`**: Python modules supporting the simulation pipeline:
  * `extended_methods.py`: Lattice construction, geometric measurements, curvature calculation, and cross-section extraction.
  * `strain_patterns.py`: Analytical functions defining spontaneous strain tensors (expansion, contraction, radial, azimuthal, and shifted elliptic gradients).
* **`TopoSPAM src/`**: Source files modified from the original TopoSPAM framework:
  * `TopoSPAM.py` and `mesh_methods.py`: Modified versions with extensions for multi-layer spring-lattice simulations and custom boundary geometries.
* **`meshes/`**: Pre-generated and scaled spring-lattice mesh files (`.pkl`) ready for simulation:
  * `apical_4_layers_rescale.pkl`: Simplified 4-layer apical representation.
  * `full_simplified_mesh.pkl`: Simplified full optic cup lattice.
  * `final_apical_geometry_scaled.pkl`: Reconstructed experimental apical surface mesh.
  * `final_full_geometry_scaled.pkl`: Reconstructed experimental full optic cup mesh.

## Prerequisites

* Python 3.10+ (recommended)
* [TopoSPAM](https://github.com/abhinavsns/topospam/) installation and C++ simulation engine
* Python packages listed in [`requirements.txt`](requirements.txt)

## Getting Started

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Lior-Moneta/Zebrafish_Optic_Cup_invagination.git
   cd Zebrafish_Optic_Cup_invagination
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure TopoSPAM**:
   Ensure TopoSPAM is installed. Replace or link `TopoSPAM.py` and `mesh_methods.py` in your TopoSPAM installation with the modified versions provided in `TopoSPAM src/`. In the notebooks, verify that `TopoSPAM_repo` points to your TopoSPAM repository path.

4. **Run the notebooks**:
   Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter lab
   ```
   Navigate to `Notebooks/` and run the desired simulation or analysis notebook. Pre-generated mesh structures in `meshes/` allow running simulations directly without re-extracting surfaces from raw microscopy data.

## Authors
* Lior Moneta - moneta@mpi-cbg.de

## Project Members
* Ana Patricia Ramos
* Lior Moneta
* Alicja Szalapak
* Louise Dagher
* Malcolm Hillebrand
* Carl D. Modes
* Caren Norden

## Acknowledgements

* Developers of packages mentioned in [requirements.txt](requirements.txt)
