# CFD-PINN-StirredTank

This project introduces a data-efficient framework for accelerating fluid flow predictions in stirred tanks using physics-informed neural networks. By leveraging a custom-generated dataset of steady-state RANS ($k$–$\omega$) simulations across varying liquid heights and stirring rates, the models predict high-fidelity velocity, pressure, and turbulence fields. Our work provides a systematic evaluation of the data-accuracy trade-off, demonstrating that the integration of PDE constraints  improves prediction reliability and mixing estimates, particularly in low-data regimes. This repository provides the complete implementation and controlled dataset to support further research into coupling learned neural fields with traditional CFD solvers for accelerated industrial design.

![](docs/figures/cfd-pinn-stirredtank.gif)



## Reference


**"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"**  
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax


## [Dataset](https://doi.org/10.4121/5b439bb9-0932-49c5-a945-2b18121d2061.v1)

The dataset consists of 72 steady-state flow field samples generated using Reynolds-Averaged Navier–Stokes (RANS) simulations of an industrial-scale fermentation tank.

Each sample corresponds to a unique operating condition defined by:
- Liquid height [m]
- Stirring rate [rpm]

Each data point includes:
- Spatial grid (unstructured coordinates: $x, y, z$)
- Volume fraction $\alpha$ for liquid and gas phase
- Velocity field $(u, v, w)$ for liquid and gas phase
- Pressure field $(P)$
- Turbulent kinetic energy $(k)$ and the specific dissipation rate $(\omega)$ 


> Note: Full dataset is hosted separately (see link to [4TU.ResearchData](https://doi.org/10.4121/5b439bb9-0932-49c5-a945-2b18121d2061)).



## Repository Structure

```
CFD-PINN-StirredTank/
│
├── src/ 				# Core library (data, models, ...)
├── dataset/ 			# Data samples (find all of them in the data repo)
├── notebooks/ 			# Tutorials and examples
├── base.yaml 			# A typical model config_file
├── train.py 			# Main code for loading and training
├── make_configs.py		# A tool for automating model config_file generation
├── requirements.txt
└── README.md
```



## Installation

``` 
git clone https://github.com/mahdinaderib/CFD-PINN-StirredTank.git
cd CFD-PINN-StirredTank

python -m venv venv
source venv/bin/activate  

pip install -r requirements.txt
```

---


## Usage


### 1. Explore examples
See the `notebooks/` directory for tutorials and visualizations.

### 2. Train a model
make sure you have the dataset folder (download from [4TU.ResearchData](https://doi.org/10.4121/5b439bb9-0932-49c5-a945-2b18121d2061))
```
python train.py ./configs/base.yaml
```


### 3. Generate experiment configurations

```
python make_configs.py ./configs/base.yaml
```
This will generate multiple configuration files for parameter sweeps.	




## Citation
If you find this code useful in your research, please consider citing it:

```
@misc{Naderibeni2026code,
  author       = {Naderibeni, Mahdi and Wu, Liang and Tax, David M. J.},
  title        = {{CFD-PINN-StirredTank: Source code underlying the publication: Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning}},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/mahdinaderib/CFD-PINN-StirredTank}},
  note         = {Version 1.0.0}
}
```