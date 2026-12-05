"""DACG + GAT dropper-detection pipeline (defensive).

Modules:
  parse_reports : CAPEv2/Cuckoo JSON -> per-process API sequences (intermediate)
  graphs        : sequences -> Directed API Call Graphs (PyG Data) + features
  splits        : family-disjoint and temporal train/test splits
  models        : GAT (edge-aware) and GCN graph classifiers
  baselines     : Random Forest / LSTM baselines
  metrics       : evaluation metrics (F1, PR-AUC, precision@FPR, ...)
  train_gnn     : CLI to train/evaluate the GNN models
  interpret     : extract attention chains from a trained GAT
"""
__all__ = []
