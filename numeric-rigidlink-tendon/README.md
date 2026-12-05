# Routed-tendon XPBD simulation

Install the dependencies with `python -m pip install -r requirements.txt`. Run from this directory.

- `python run.py --interactive` starts the browser viewer on port 8080. Adjust the commanded pull for each tendon in millimeters or reset the arm. Use `--port` to select another port.
- `python run.py --duration 2 --output output` records a USD animation, CSV, configuration and plots. The existing batch command scale is preserved.
- `python -m unittest discover -s tests` exercises the batch runner and material updates.

The renderer revolves one asymmetric shoulder-and-bore profile scaled to each link’s outer radius in the shared arm geometry CSV. It approximates the printed silhouette, including the tip. Cylinders provide link collision geometry.

Runs default to free bending. Add `--fixture post` to either batch or interactive runs for a frictionless cylindrical obstacle (15 mm radius, 100 mm long, axis along Y, centered at x = 36 mm, y = 0, z = −230 mm). This is an idealized contact experiment. Replaying the original curved fixture would require its geometry.

XPBD runs at 64 substeps per frame with 24 solver iterations. Angular joint relaxation is 0.2 to stabilize the tapered chain during a sustained tendon pull. Tendon forces, soft-limit targets and bending history updates operate on Warp arrays. Frame-level input, recording and visual geometry construction use NumPy.
