# References

## Experiments

- Liu, Michaud, Tegmark. [Omnigrok: Grokking Beyond Algorithmic Data](https://arxiv.org/abs/2210.01117) (2022).
- Butakov et al. [Information Bottleneck Analysis of Deep Neural Networks via Lossy Compression](https://arxiv.org/abs/2305.08013) (2023).
- Power et al. [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177) (2022).
- Nanda, Chan, Lieberum, Smith, Steinhardt. [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) (ICLR 2023). Modular addition: Section 3, Figure 20.
- Merrill, Tsilivis, Shukla. [A Tale of Two Circuits: Grokking as Competition of Sparse and Dense Subnetworks](https://arxiv.org/abs/2303.11873) (2023). Sparse parity: Section 2.
- Sakamoto, Sato. [Explaining Grokking and Information Bottleneck through Neural Collapse Emergence](https://arxiv.org/abs/2509.20829) (ICLR 2026). MNIST and Fashion-MNIST: Figures 4, 6, 13 and Appendix C.
- [Pqlet: original notebook](https://github.com/Pqlet/Grokking-InformationPlane/blob/6307a54819d1a1e900778c0cb901b552a54a0676/plot.ipynb). Training steps encoded by color and [shared axes across layers](https://github.com/Pqlet/Grokking-InformationPlane#information-planes-with-same-limits).

## Information estimates

The default SciPy implementation finds the kth neighbor within each class, then counts all examples strictly inside that radius using the maximum norm. It clips negative estimates to zero. The optional `mutinfo` backend instead runs KSG on the joint sample with labels spaced four units apart. Both use the same scaled code and seeded jitter. The two backends handle points on the radius boundary differently, so estimates can differ for nearly tied distances.

- Kraskov, Stögbauer, Grassberger. [Estimating Mutual Information](https://arxiv.org/abs/cond-mat/0305641). Optional [KSG implementation in mutinfo, c2ab3bf](https://github.com/VanessB/mutinfo/blob/c2ab3bf8c5cc78986f2d520858895d588ee78b81/source/python/mutinfo/estimators/knn.py) under [GPLv3](https://github.com/VanessB/mutinfo/blob/c2ab3bf8c5cc78986f2d520858895d588ee78b81/LICENSE).
- Ross. [Mutual Information between Discrete and Continuous Data Sets](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0087357). Within-class neighbors for discrete labels.
- [cFMMI in pytorch-fmmi, f62e3a9](https://github.com/VanessB/pytorch-fmmi/blob/f62e3a9314dd71892876d303a0cfa401623d2e7b/source/python/fmmi/estimator/mi.py) under [GPLv3](https://github.com/VanessB/pytorch-fmmi/blob/f62e3a9314dd71892876d303a0cfa401623d2e7b/LICENSE). Conditional flow for activations given the class label.
- [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html), [UMAP](https://umap-learn.readthedocs.io/en/latest/api.html).
