# Introduction to Homogeneous Transformations & Robot Kinematics

Jennifer S. Kay, Rowan University Computer Science Department, kay@rowan.edu

An interactive version of the [2020 tutorial](originals/jennifer-kay-kinematics-2020.pdf), written as Jupyter notebooks. **This is a work in progress.**

## Read and run the notebooks

| Section | Status | Run it |
|---|---|---|
| [1. Working with 3 Dimensional Frames in 2 Dimensions](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_01_3D_Frames.ipynb) | In review | [Open in Colab](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_01_3D_Frames.ipynb) |
| [2. Working with Multiple Coordinate Frames](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_02_Multiple_Frames.ipynb) | In review | [Open in Colab](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_02_Multiple_Frames.ipynb) |
| [9 to 11. Rotations and combining multiple transformations](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_09_to_11_Rotations.ipynb) | Draft | [Open in Colab](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_09_to_11_Rotations.ipynb) |

## What's in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | The new interactive sections, and `kay_transforms.py`, the Python code behind their figures |
| `originals/` | The material the new version is based on |
| [`originals/jennifer-kay-kinematics-2020.pdf`](originals/jennifer-kay-kinematics-2020.pdf) | The [2020 tutorial](originals/jennifer-kay-kinematics-2020.pdf) (version 2.0) |
| [`originals/kinematics2020.docx`](originals/kinematics2020.docx) | The Word version of the [2020 tutorial](originals/jennifer-kay-kinematics-2020.pdf) |
| [`originals/jennifer-kay-kinematics-2005.pdf`](originals/jennifer-kay-kinematics-2005.pdf) | The 2005 paper (version 1.0). Its link to the newer version now goes to the [2020 tutorial](originals/jennifer-kay-kinematics-2020.pdf) here. |
| `originals/kinematics-problems-01/` | Homogeneous transforms problem set, demos, and Python files, from [kinematics-problems-01](https://github.com/jenniferskay/kinematics-problems-01) |
| `originals/kinematics-problems-02/` | Forward kinematics problem set, SymPy introduction, and Python file, from [kinematics-problems-02](https://github.com/jenniferskay/kinematics-problems-02) |

Each new notebook contains its own copy of `kay_transforms.py`, so you can run a notebook without downloading anything else.

## How this version was made

The words and most of the still pictures come from Jennifer Kay's [2005 paper](originals/jennifer-kay-kinematics-2005.pdf) and [2020 tutorial](originals/jennifer-kay-kinematics-2020.pdf), using [Al Kelly's tech report](https://www.ri.cmu.edu/publications/essential-kinematics-for-autonomous-vehicles/) (see below). She also wrote the original Python code for calculating with transforms and drawing 3-D coordinate frames. You can find it in [kinematics-problems-01](https://github.com/jenniferskay/kinematics-problems-01/tree/main/pythonFiles) and [kinematics-problems-02](https://github.com/jenniferskay/kinematics-problems-02/blob/main/kay_symbolic_transforms.py).

In December 2026, she worked with an AI, Claude, to turn the tutorial into interactive notebooks. Claude combined and reworked her code into `kay_transforms.py`, and added the live pictures and practice problems. She decides what goes in, and reviews each section before it is marked "Ready".

The drawings are vintage on purpose. Many of them use clip art, and a computer could make neater ones today, but Dr. Kay likes them this way :-).

## Running the original notebooks

The original notebooks download their Python code and figures from the [kinematics-problems-01](https://github.com/jenniferskay/kinematics-problems-01) and [kinematics-problems-02](https://github.com/jenniferskay/kinematics-problems-02) repositories. Copies of all of those files are here too:

* `originals/kinematics-problems-01/pythonFiles/` and `graphics/`
* `originals/kinematics-problems-02/kay_symbolic_transforms.py` and `part2graphics/`

## License

Copyright © 2003, 2005, 2020, 2022, 2026 Jennifer S. Kay.

Unless a file says otherwise, everything in this repository, including the text, figures, notebooks, and Python code, is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). The full text is in the [LICENSE](LICENSE) file.

Because the license is NonCommercial, this work may not be shared on commercial websites that charge users for content.

Much of the tutorial is derived from ["Essential Kinematics for Autonomous Vehicles"](https://www.ri.cmu.edu/publications/essential-kinematics-for-autonomous-vehicles/) by Alonzo Kelly, Carnegie Mellon University Robotics Institute technical report CMU-RI-TR-94-14, May 1994.

If you intend to use this for a class, the author would appreciate you sending her an email letting her know at kay@rowan.edu.
