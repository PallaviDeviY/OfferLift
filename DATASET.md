# Dataset source, citation, and licence

OfferLift is designed for Criteo AI Lab's corrected ("unbiased") release of its uplift prediction dataset. The project downloads the corrected file `criteo-research-uplift-v2.1.csv.gz`; it does not bundle or redistribute the dataset.

- Source and terms: [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
- Download mirror: Criteo's verified [criteo/criteo-uplift dataset on Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift). The downloader checks the corrected v2.1 archive SHA-256 (`2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`) before analysis.
- Licence stated by Criteo: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a non-commercial licence. Review the terms before sharing adapted dataset material or using it commercially.
- Corrected release reference figures on Criteo's page: 13,979,592 rows, average conversion rate 0.00292, treatment ratio 0.85. The earlier 25,309,483-row release is the version with the documented leakage issue and is rejected by the analysis.

Please cite the accompanying paper:

> Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018). “A Large Scale Benchmark for Uplift Modeling.” Proceedings of the AdKDD and TargetAd Workshop, KDD 2018.

```bibtex
@inproceedings{Diemert2018,
  author = {Diemert, Eustache and Betlei, Artem and Renaudin, Christophe and Amini, Massih-Reza},
  title = {A Large Scale Benchmark for Uplift Modeling},
  publisher = {ACM},
  booktitle = {Proceedings of the AdKDD and TargetAd Workshop, KDD},
  year = {2018}
}
```

The feature columns are anonymized and randomly projected. OfferLift treats them only as numeric predictors and does not assign them human or behavioral meanings. Treatment is the randomized campaign assignment; `exposure` is not used as a predictor because it occurs after assignment. The estimated effect is the intention-to-treat effect of assignment.
