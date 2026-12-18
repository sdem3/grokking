Installation
============

Run these commands from the repository root in a Python 3.12 environment:

.. code-block:: bash

   python -m pip install -r code/requirements.txt
   python -m ipykernel install --sys-prefix --name grokking --display-name Grokking
   jupyter lab

Open ``code/main.ipynb`` with the Grokking kernel. The default runs 20 CPU steps.
For UMAP, ``mutinfo`` or cFMMI, replace the first command with
``python -m pip install -e "./src[notebook,estimators]"``.
For the library alone, use ``python -m pip install -e ./src``.

Arithmetic and parity need no downloads. For MNIST, Fashion-MNIST and IMDb,
run ``python src/grokking/tasks.py --data data`` once.

Slurm
-----

To run the full addition experiment, submit the same notebook from the
repository root with the environment active:

.. code-block:: bash

   sbatch --gres=gpu:1 code/slurm.sh code/main.ipynb -p device cuda -p steps 40000

Both modes save plots, tables and ``params.json`` in a new directory under
``runs/``. Save the notebook before running it so its recorded hash matches
the file on disk.
