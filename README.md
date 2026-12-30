# Introduction to Homogeneous Transformations & Robot Kinematics

Jennifer S. Kay, Rowan University Computer Science Department, kay@rowan.edu

An interactive version of the [claude: add hyperlink to 2020 tutorial within github whenever you mention it, like here:] 2020 tutorial, written as Jupyter notebooks. **This is a work in progress.**

## Read and run the notebooks

| Section | Status | Run it |
|---|---|---|
| 1. Working with 3 Dimensional Frames in 2 Dimensions | Ready | [Open in Colab](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_01_3D_Frames.ipynb) |
| 2. Working with Multiple Coordinate Frames | In review | [Open in Colab](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_02_Multiple_Frames.ipynb) |
| 9 to 11. Rotations and combining multiple transformations | Draft | [Open in Colab](https://colab.research.google.com/github/jenniferskay/Robotics_Intro_to_Homogeneous_Transforms_and_robot_kinematics/blob/main/notebooks/Section_09_to_11_Rotations.ipynb) |

## What's in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | The new interactive sections, and `kay_transforms.py`, the Python code behind their figures |
| `originals/` | The material the new version is based on, kept unchanged |
| `originals/jennifer-kay-kinematics-2020.pdf` | The 2020 tutorial |
| `originals/kinematics-problems-01/` | Homogeneous transforms problem set, demos, and Python files, from [kinematics-problems-01](https://github.com/jenniferskay/kinematics-problems-01) |
| `originals/kinematics-problems-02/` | Forward kinematics problem set, SymPy introduction, and Python file, from [kinematics-problems-02](https://github.com/jenniferskay/kinematics-problems-02) |

Each new notebook contains its own copy of `kay_transforms.py`, so you can run a notebook without downloading anything else.

## Running the original notebooks

The original notebooks download their Python code and figures from the [kinematics-problems-01](https://github.com/jenniferskay/kinematics-problems-01) and [kinematics-problems-02](https://github.com/jenniferskay/kinematics-problems-02) repositories. Copies of all of those files are here too:

* `originals/kinematics-problems-01/pythonFiles/` and `graphics/`
* `originals/kinematics-problems-02/kay_symbolic_transforms.py` and `part2graphics/`

## License

Copyright © 2003, 2005, 2020, 2022, 2026 Jennifer S. Kay.

Unless a file says otherwise, everything in this repository, including the text, figures, notebooks, and Python code, is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). The full text is in the [LICENSE](LICENSE) file.

Because the license is NonCommercial, this work may not be shared on commercial websites that charge users for content.

Much of the tutorial is derived from "Essential Kinematics for Autonomous Vehicles" by Alonzo Kelly, Carnegie Mellon University Robotics Institute technical report CMU-RI-TR-94-14, May 1994.

If you intend to use this for a class, the author would appreciate you sending her an email letting her know at kay@rowan.edu.
