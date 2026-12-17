# bimos_bmos_basketball
This repository is intended for analyzing STATS Sport VU tracking data and developing the BIMOS (Ball Intercept and Movement for Off-ball Scoring) and BMOS (Ball Movement for Off-Ball Scoring) models for basketball analysis. For a comprehensive explanation of the BIMOS/BMOS models, please refer to [our paper on arXiv](https://arxiv.org/abs/2406.08749), which has been accepted for the 11th workshop on Machine Learning and Data Mining for Sports Analytics (MLSA 2024).

**Note:** This repository is a work in progress. We will continue to update it with additional code for further analysis.

## Getting Started
### Data Preparation
You can access the necessary files at the following link:
https://drive.google.com/drive/folders/1mJaYJ7xJ95XoBD0LJXhIInSNp_Y_c-pq

Alternatively, you can download the files using the following commands:
```bash
curl "https://drive.usercontent.google.com/download?id=1GNaEO4C5kxJuJV2YHw6KpNDbmsAMXPqr&confirm=xxx" -o allevents_dataset.mat
curl "https://drive.usercontent.google.com/download?id=14y-U055lZ-D4snaaLKK1MVwwRc0Y4WS_&confirm=xxx" -o basic_content.zip
curl "https://drive.usercontent.google.com/download?id=1Jl8sCVGnrzrYNvV9q92E6d4ey15gVNWl&confirm=xxx" -o onballevents_dataset.mat
```
Ensure that these files are placed in the same directory as the `SportVU_ControlField.py` file.

### Running the Code
1. To perform maximum likelihood estimation:
   ```bash
   python likelihood_estimation.py
   ```
   <span style="color:red">⚠️ Note: The current versions of `calculate_pbcf_pass()` and `calculate_pbcf_dribble()` have an issue where the same players are not consistently included in each loop. As a temporary workaround, please set `probability_to_control` to zero.</span>
2. To visualize the dataset:
   ```bash
   python Viz_sample.py
   ```
3. To compare the expected score with actual score.:
   ```bash
   python compare_expected_actual_score.py
   ```

## Citation
If you use this code in academic work, we would appreciate it if you cite our paper:

R. Kono and K. Fujii, "Mathematical Models for Off-Ball Scoring Prediction in Basketball", in *Machine Learning and Data Mining for Sports Analytics (MLSA 2024)*, CCIS vol. 2460, pp. 41-54, Springer, 2025. [doi:10.1007/978-3-031-86692-0_4](https://doi.org/10.1007/978-3-031-86692-0_4), [arXiv:2406.08749](https://arxiv.org/abs/2406.08749)

## License
The original code in this repository, including the model files in `groundwork/`, is released under the [MIT License](LICENSE). Parts adapted from third-party software are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The NBA tracking and event data (STATS SportVU) and the other files linked above are not part of this repository and are not covered by the MIT License; no licence is granted for them.
