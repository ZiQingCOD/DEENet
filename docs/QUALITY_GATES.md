# Quality gates

A release is complete only when all items below pass.

1. `python -m py_compile` succeeds for all Python source files.
2. `python -m pytest -q tests` passes.
3. Synthetic training creates validation-only `best.pth`.
4. Strict checkpoint loading accepts the saved model.
5. Resumed training restores model, optimizer, scheduler, scaler and RNG state.
6. Predicted masks can be reloaded and independently scored.
7. The train and validation name sets are disjoint.
8. Test data are absent from training and model-selection calls.
9. The constant and permuted gate controls have the same parameter count as
   the complete GIT.
10. No private dataset or checkpoint is committed to Git.
