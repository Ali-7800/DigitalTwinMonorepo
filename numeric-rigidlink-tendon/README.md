# Routed-tendon XPBD simulation

Install the dependencies with `python -m pip install -r requirements.txt`. Run from this directory.

- `python run.py --interactive` starts the browser viewer on port 8080. Adjust the commanded pull for each tendon in millimeters or reset the arm. Use `--port` to select another port.
- `python run.py --duration 2 --output output` records a USD animation, CSV, configuration and plots. The existing batch command scale is preserved.
- `python -m unittest discover -s tests` exercises the batch runner and material updates.

The visual mesh revolves each printed link’s outer and central-bore profiles from `link_profiles.csv`. Profiles are normalized to the link radius and half-length in the shared geometry CSV. They approximate the axisymmetric envelope and omit off-axis tendon holes. Each link retains its cylindrical collision shape. The curved fixture uses an indexed text OBJ in meters and simulation axes, converted from the original contact surface.

XPBD runs at 64 substeps per frame with 24 solver iterations. Angular joint relaxation is 0.2 to stabilize the tapered chain during a sustained tendon pull. Tendon forces, soft-limit targets and bending history updates operate on Warp arrays. Frame-level input, recording and visual geometry construction use NumPy.
