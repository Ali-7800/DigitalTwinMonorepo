from rodscam.support_import import assert_with_package

assert_with_package(
    ["torch"],
    "torch (PyTorch) is required for neural network classifiers. "
    "Install it with: pip install .[nn] or pip install torch",
)
