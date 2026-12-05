# Historical reproduction

The supplied environment manifest is retained as `legacy/environment.yml`. It specifies Python 3.7, Keras 2.3.1, TensorFlow 2.2.0, NumPy 1.20.3, h5py 2.10.0, scikit-learn 0.20.4, MDAnalysis 1.1.1 and MDTraj 1.9.5. The original README lists additional, partly conflicting versions. The environment is archival and has not been resolved or tested; use an isolated environment on an appropriate platform and record actual working versions. Do not install unsupported software into a shared production environment.

1. Obtain topology and trajectories from the original study data source. For the Fs example, notebooks reference `fspeptide.pdb` and `trajectory1.xtc` through `trajectory6.xtc`. Put them in `legacy/1_preprocessing/data/`.
2. Create `legacy/1_preprocessing/results/`. Run preprocessing notebooks with their working directory set to `legacy/1_preprocessing/`. Inspect dataset-specific system IDs, reference filename, atom selection, frame stride, matrix dimensions, and labels. Multiple-system aggregation assumes all required system outputs exist; edit it to match the actual study.
3. From `legacy/2_cvae/codes/`, use the historical commands below **only when the corresponding inputs exist and the row count is correct**. The 50-row example is from the original README, not necessarily the 21-residue Fs example.

```bash
python 1-vae-conv-train_py37.py ../../1_preprocessing/results/data_sys_all.h5 0.2 N 1 100 3 '[64,64,64]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 0 4 1 50 ../
python 2-vae-conv-load_py37.py ../../1_preprocessing/results/data_sys_all.h5 ../../1_preprocessing/results/stack_native_contact_sys_all.txt 0.2 N 1 100 3 '[64,64,64]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 1 4 1 50 ../
```

4. Create `legacy/3_postprocessing/postprocessing_results/`, open `postprocessing_visualization.ipynb` from that directory's parent (`legacy/3_postprocessing/`) and adjust epoch, matrix dimensions, frame counts and t-SNE parameters. Confirm label alignment.

The modern CLI is a separate implementation; it does not load original weights. For exact reproducibility, record input checksums, selection and frame ranges, environment, architecture, seeds, split indices, and figure-to-command mapping. See METHOD_CHANGES.md before interpreting results.
