<p align="center"><img src="assets/logo-wordmark.svg" alt="GreenBox" width="280"></p>

<h3 align="center">Models that are accurate and cheap to run.</h3>

<p align="center">
  <a href="https://thalitanazare.github.io/GreenBox/dist/GreenBox.html?v=2"><b>▶ Run in the browser</b></a> &nbsp;·&nbsp;
  <a href="https://thalitanazare.github.io/GreenBox/docs.html"><b>📖 Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/thalitanazare/GreenBox/releases/latest"><b>⬇ Download for Windows and Linux</b></a>
</p>

<p align="center"><img src="assets/demo.gif" alt="GreenBox in action: load the DC motor example, run the identification and inspect the Green models on the Pareto front" width="860"></p>

GreenBox learns dynamic models of a system from measured input and output data. Besides the most accurate model, it finds **Green** models that need far fewer arithmetic operations at every sample, saving computation, energy and CO₂e.

## Why GreenBox

- **Six model families**: NARX, NARMAX, ARX, ARMAX, FIR and truncated Volterra.
- **Cost you can trust**: every model is measured in additions and multiplications per sample, weighted by theory or calibrated on your own processor.
- **A menu, not a single answer**: six decision methods on the Pareto front of accuracy and cost each pick a model, from the cheapest to the most accurate.
- **Private and easy**: runs entirely in your browser, nothing to install, and your data never leave your computer.

## Quick start

- **Browser**: [open the app](https://thalitanazare.github.io/GreenBox/dist/GreenBox.html?v=2), load the *DC motor* example and press *Run identification*.
- **Windows**: download `GreenBox-Setup.exe` from the [latest release](https://github.com/thalitanazare/GreenBox/releases/latest). It runs offline.
- **Linux**: download `GreenBox-x86_64.AppImage` from the same page, make it executable (`chmod +x`) and run it. It runs offline.
- **Python**: `pip install git+https://github.com/thalitanazare/GreenBox`

```python
from greenbox import run

result = run({"family": "NARX", "degree": 2, "lag_y": 2, "lag_u": 2}, u_train, y_train, u_val, y_val)
```

## Learn more

The [documentation](https://thalitanazare.github.io/GreenBox/docs.html) explains the five steps of the app, the data file format, the method behind the Green models, complexity and calibration, the Python package and development. The experiment material of the GreenBox paper is in [`paper/`](paper/).

## Citation and license

Please cite GreenBox as described in [`CITATION.cff`](CITATION.cff) (*Cite this repository* on GitHub), giving the release you used. GreenBox is released under the [MIT licence](LICENSE).
