# Gate-based GWNet

Official code for **[Gate-based GWNet for process quality filter and multioutput prediction](https://doi.org/10.1016/j.eswa.2024.125921)**.

Shifan Chen, Qunshan He, Peiyan Tu, Simengxu Qiao, He Zhang, and Xinggao Liu. *Expert Systems with Applications*, volume 264 (2025), article 125921. First published online on 5 December 2024.

Gate-based GWNet forecasts multiple fermentation variables together. Its graph filter adjusts how strongly the model uses relationships between variables, and its temporal gates select information from their histories as the batch progresses.

## Code and data

| Resource | What it contains |
| --- | --- |
| [Model](gitub/Model/Gated_GWNET.py) | PyTorch implementation of the forecasting model, exposed as `GraphWaveNet`. |
| [Graph construction](gitub/Preprocess/graph.py) and [graph layers](gitub/Preprocess/graph_layers.py) | Code for learning the graph used to represent relationships between process variables. |
| [Training-data preparation](gitub/Preprocess/generate_training_data.py) | Reads a CSV and builds indices and data files for historical inputs and forecast targets. |
| [Penisim](gitub/dataset/Penisim.csv) and [IndPenisim](gitub/dataset/IndPenisim.csv) | The two CSV datasets included in this release. The paper also evaluates DYG. |

## Setup

The original experiments used PyTorch and [EasyTorch](https://github.com/cnstark/easytorch). The original README lists PyTorch 1.10.0 with CUDA 11.1. Install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) for your environment. Then, from the repository root, install the pinned dependencies.

```bash
python -m pip install -r gitub/requirements.txt
```

The preprocessing script also imports `basicts.data.transform.standard_transform` from BasicTS. Its default input points outside the bundled CSV directory. Set `--data_file_path` to the chosen CSV, set `--output_dir`, and check the batch count and batch length for that dataset. The release provides model and preprocessing components without a standalone training launcher.

## Results

Mean absolute error (MAE) from Table 4 of the paper. Each column gives the forecast horizon in time steps. Lower values indicate smaller errors.

| Dataset | 3 steps | 6 steps | 12 steps |
| --- | ---: | ---: | ---: |
| DYG | 0.0238 | 0.0286 | 0.0341 |
| IndPenisim | 0.0072 | 0.0110 | 0.0192 |
| Penisim | 0.0124 | 0.0170 | 0.0265 |

## Citation

```bibtex
@article{Chen2025GateBasedGWNet,
  author  = {Chen, Shifan and He, Qunshan and Tu, Peiyan and Qiao, Simengxu and Zhang, He and Liu, Xinggao},
  title   = {Gate-based {GWNet} for process quality filter and multioutput prediction},
  journal = {Expert Systems with Applications},
  volume  = {264},
  pages   = {125921},
  year    = {2025},
  doi     = {10.1016/j.eswa.2024.125921}
}
```

## License

The code is released under the [MIT License](LICENSE).
