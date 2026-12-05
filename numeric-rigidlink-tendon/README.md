# Routed-tendon XPBD simulation

Install the dependencies with `python -m pip install -r requirements.txt`. Run from this directory.

- `python run.py --interactive` starts the browser viewer on port 8080. Adjust the commanded pull for each tendon in millimeters or reset the arm. Use `--port` to select another port.
- `python run.py --duration 2 --output output` records a USD animation, CSV, configuration and plots. The existing batch command scale is preserved.
- `python -m unittest discover -s tests` exercises the batch runner and material updates.

The tapered link visuals follow the [ElasticaSCAM interactive example](https://github.com/GazzolaLab/ElasticaSCAM/blob/66ce76c39fb3ccec98fb92e4397fa56c9f2bc360/examples/interactive/spirob_3d.py). Their dimensions come from the shared arm geometry CSV. Each link retains its cylindrical collision shape. The curved fixture uses an indexed text OBJ in meters and simulation axes, converted from the original contact surface.

XPBD runs at 64 substeps per frame with 24 solver iterations. Tendon forces, soft-limit targets and bending history updates operate on Warp arrays. Frame-level input, recording and visual geometry construction use NumPy.
