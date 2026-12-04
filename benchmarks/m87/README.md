# Could a telescope spot an upside-down crescent?

We used the Event Horizon Telescope's public M87* observations from April 11, 2017. We fit one parameter, the bright side of a fixed crescent, using 86 closure phases from triangles that excluded Pico Veleta. Then we asked which way up the model belongs using 31 held-out triangles that included Pico Veleta.

Turning the model 180° preserves every predicted visibility amplitude. The closure phase, measured around three telescopes, can distinguish the two orientations. The upstream mean closure-phase χ² was 15.3 for the fit and 544.6 for its rotation. Both are above the nominal noise scale. We assume a ring for this orientation test. Triangles can share baselines.

The Triton kernel computes the periodic closure-phase loss. Its generated FP64 gradient with respect to all 1,024 pixels drives the angle fit. At the fitted image its relative L2 difference from the handwritten `eht-imaging` gradient was below 1e-12 on the RTX 5090. This comparison uses the library's direct Fourier operator. The published imaging pipeline uses a nonuniform FFT, additional data terms, and regularization. [Reference gradient](https://github.com/achael/eht-imaging/blob/7acf089bfe57f1463219a8e9400c7a18f106d9f1/ehtim/imaging/imager_utils.py#L513-L543) · [EHT pipeline](https://github.com/eventhorizontelescope/2019-D01-02/blob/80d230e76c08edd31548e7cfe61dc7cf94300780/eht-imaging/eht-imaging_pipeline.py#L85-L96)

From this directory, use a CUDA environment with PyTorch, the reverse-mode Triton frontend and an Enzyme-JAX build that includes the Triton derivative rules.

```sh
python -m pip install 'ehtim @ git+https://github.com/achael/eht-imaging.git@7acf089bfe57f1463219a8e9400c7a18f106d9f1'
curl -fLO https://raw.githubusercontent.com/eventhorizontelescope/2019-D01-01/27ae76aacb9067a83388395c3826012b97aac371/uvfits/SR1_M87_2017_101_lo_hops_netcal_StokesI.uvfits
python rotate.py SR1_M87_2017_101_lo_hops_netcal_StokesI.uvfits
```

The input is the low-band, network-calibrated Stokes I observation, SHA256 `697af2bb3bbf732115108ffefacd3e59e307f38fe685c3c4579146b0bd661298`. [EHT data release](https://github.com/eventhorizontelescope/2019-D01-01)

[Original measurements, figures and ablations](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/m87)
