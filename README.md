# Thermal Majorana Bilinears

Numerical data and code for *Thermality, Majorana Fields and Majorana Bilinears: Bell–CHSH Setup*. The script evaluates the normalized Gaussian modular modes, the thermal corrections to their vacuum covariances, and the Bell–CHSH values for the fields and the bilinears.

Install the Python dependencies and run:

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The script regenerates the four table CSVs, the two figure CSVs, two standalone plots, and a CSV with the critical widths and other numerical checks. The temperature parameter throughout is the dimensionless product beta times m. A blank crossing means no finite crossing for the chosen width. The figure CSVs each contain 46 points per seed width.

The bilinear correlations use the Pauli-axis signs specified in the manuscript. The generated tables and 460 figure points were compared with the V2 manuscript and agree to the precision shown there.
