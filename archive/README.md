# Archive

These notebooks are kept **unchanged** as the record of how the method developed. Each one has its
own copy of the code and does not use `src/specgen`. To run one, open it as is. The current code is
in `src/specgen` and `experiments/`.

The full pre-refactor layout is also preserved at the git tag `pre-refactor`.

## `mnist-early/`: MNIST / mixed MNIST (before October)

| Notebook | What it tried |
|---|---|
| `mnist_specialists_to_generalist.ipynb` | First version: 10 ResNet-18 digit specialists → ResNet-50 generalist on stacked digits |
| `mnist_specialists_to_generalist1.ipynb` | Same as above, longer run |
| `mnist-with-without-teacher.ipynb` | Generalist trained with vs without teacher soft labels (`mnist_specialists_to_generalist_done.ipynb` was an identical copy and was removed) |
| `mnist_okt.ipynb` | Specialist → generalist with first Pareto steps (HVP) |
| `mnist_pareto_expand_double.ipynb` | Pareto expansion, "double" variant |
| `mnist_pareto_astra.ipynb` | Local Pareto exploration with MINRES |
| `mnist_after_frank_pareto.ipynb` | Continuous Pareto exploration after Frank-Wolfe MGDA |
| `mixed_mnist_threshold.ipynb` | MNIST + Fashion-MNIST, 20 specialists, threshold study, FAMO |
| `pareto_exploration.py` | Paste-in helpers: Frank-Wolfe MGDA / PCGrad / FAMO for specialist and generalist |

## `okt-22/`: Multi-MNIST and Multi-Fashion-MNIST (October–early November)

| Notebook | What it tried |
|---|---|
| `multimnist_spec_gen_pareto.ipynb` | Multi-digit MNIST: specialist → soft labels → generalist, Pareto exploration/expansion |
| `multimnist_spec_gen_ci_expand.ipynb` | Multi-MNIST binary specialists → 10-head generalist, 95% CI + expand |
| `hamdalah_digit.ipynb` | Same CI + expand flow on Multi-MNIST (commented version) |
| `hamdalah_fashion.ipynb` | Same CI + expand flow on Multi-Fashion-MNIST (commented version) |
| `fashionmnist_specialist_multifashion_generalist_pareto.ipynb` | Fashion-MNIST specialists → stacked Multi-Fashion generalist, LS/PCGrad/MGDA/FAMO |
| `bismillah.ipynb`, `iniapabang.ipynb` | Binary specialists and multi-task generalist with Pareto optimisation (KD), `K_MAX=4` fixes |
| `bismillahbang.ipynb` | Multi-Fashion MTLNet with 4 heads (`K_MAX=4`) |
| `bismillahbang_fixed.ipynb`, `astagfirullah.ipynb` | CI 95% + expand variants (fixes) |

## `nov-original/`: Fashion-MNIST Pareto pipeline (November)

The numbers count **down** over time: `99` was first (uploaded as `01mnistfashion`, Nov 16) and `84` is
the newest (Nov 26). `84` is the reference implementation that `src/specgen` was extracted from.
The other notebooks are rebuilt as presets of it in `experiments/`.

| Notebook | What it tried | Rebuilt as |
|---|---|---|
| `99_mnistfashion.ipynb` | Binary specialists → MTLNet, CI 95% + expand | `experiments/09_fashion_mtl-ci-expand` |
| `97_mnistfashion.ipynb`, `95_mnistfashion.ipynb` | One specialist (Sandal), two heads / two losses, MINRES vs midpoint (`98` was a duplicate of `97`) | `08_fashion_cnn_single-specialist` |
| `96_mnistfashion.ipynb`, `94_mnistfashion.ipynb` | Same study, then plain teachers → generalist | `07_fashion_cnn_single-pareto-class-to-generalist` |
| `92_…`, `91_lama_10_menit_per_spec_…` | All 10 ResNet-18 specialists, PCGrad/MGDA/FAMO + MINRES | `06_fashion_resnet18_minres-midpoint` |
| `90_cnn_lengkap_…` | All CNN specialists + generalist | `05_fashion_cnn_minres-midpoint` |
| `89_fashion_mnist_midpoint_refinement_MGDA_FAMO` | Midpoint + MGDA/FAMO refinement | `04_fashion_cnn_midpoint-refinement` |
| `88_FashionMNIST_ResNet18_Specialist_ResNet50_Generalist_Pareto` | ResNet-18 specialists, ResNet-50 generalist | `03_fashion_resnet18-resnet50` |
| `87_eval_akurasi_bobot_efektif_…` | Effective-alpha FAMO–MGDA pair on the front, full metrics | `02_fashion_cnn_pair-famo-mgda-front` |
| `86_ganti_choose_pair_min_loss_both_side` | Pair = min L1 / min L2 extremes | merged into `01` |
| `85_minres_diperbaiki` | Fixed MINRES (one MGDA checkpoint, no pair needed) | merged into `01` |
| `84_run_pareto_refinement_evaluasi_lengkap` | **Reference**: full pipeline + generalist refinement + HV/IGD+ | `01_fashion_cnn_full-pipeline` |

Rebuilt notebooks run 84's algorithm with each original's settings, so their numbers differ from the
originals. Notebook 84 and `experiments/01` give the same results for the same seed (checked on a
reduced config).
