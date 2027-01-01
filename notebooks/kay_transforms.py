"""
kay_transforms.py -- homogeneous transforms and 3-D pictures of them

Jennifer S. Kay, kay@rowan.edu
Combines kayHomogeneousTransformations.py, kayHomogeneousTransformGraphics.py,
kayColorPalette.py and kay_symbolic_transforms.py in one file.

This work is licensed under a Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License.
http://creativecommons.org/licenses/by-nc-sa/4.0/
**** THIS CODE MAY *NOT* BE SHARED ON COMMERCIAL WEBSITES THAT CHARGE USERS FOR CONTENT ****

WHAT'S IN THIS FILE
  1. Building transforms   makePoint, makeTransform, doTrans, degreesRotX, ...
  2. Symbolic versions     makeSpPoint, spTrans, degreesSpRotX, ...
  3. Comparing             isCloseToEqual, roundExpr
  4. Drawing               createNewBlank3DFigure, draw3DFrame, plot3DPoint, ...
  5. Live figures          spinFrame, walkThrough, showTwoFrames, showCube, ...
                           showTakeoff, showSamePoint, showArm
  6. Practice checkers     showAttempt, checkRightHanded, checkDrawing, ...
                           checkLocation, checkWidget

THINGS TO KNOW BEFORE YOU READ THE CODE
  * A frame and a transform are both 4x4 matrices. Columns 0, 1, and 2 are the
    directions of the x, y, and z axes, and column 3 is the origin.
  * If you pass in numbers you get a numpy array back. If you pass in sympy
    symbols you get a sympy Matrix back.
  * A @ B is Python's matrix multiplication. For numpy arrays, it does the same
    thing as np.matmul(A, B).
  * Functions whose names start with an underscore, like _build, are helpers
    for the other functions in this file. You shouldn't need to call them.
"""

import math
import numbers

import numpy as np
import plotly.graph_objects as go
import sympy as sp

np.set_printoptions(formatter={"float": lambda x: f"{x:0.3f}"})

# Color-blind friendly palette: Paul Tol's "Vibrant" scheme.
# Each color has a number name (one, two, ...) and a descriptive name.
one = vsBlue = "#0077BB"
two = vsRed = "#CC3311"
three = vsCyan = "#33BBEE"
four = vsMagenta = "#EE3377"
five = vsTeal = "#009988"
six = vsOrange = "#EE7733"
seven = vsGrey = vsGray = "#BBBBBB"


# =========================== Building transforms ===========================

def _isSymbolic(*values):
    """
    Purpose:  Decide whether we should build a numpy array or a sympy Matrix.
    Inputs:   values - any number of numbers or sympy expressions
    Returns:  True if at least one of them contains a symbol, such as theta or L1
    How:      Every sympy object is an instance of sp.Basic. Some of those, like
              sp.pi, are really just numbers, so we don't count those as symbolic.
    """
    return any(isinstance(v, sp.Basic) and not v.is_number for v in values)


def _checkNumbers(functionName, *values):
    """
    Purpose:  Give a helpful error message when someone passes in the wrong thing.
    Inputs:   functionName - the name to show in the error message
              values       - the values to check
    Returns:  Nothing. Raises a TypeError if any value isn't a number or a symbol.
    How:      numbers.Real covers ints, floats, and numpy numbers. sp.Expr covers
              sympy symbols and formulas. True and False count as ints in Python,
              so we have to reject them separately.
    """
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (numbers.Real, sp.Expr)):
            raise TypeError(f"{functionName} needs numbers or sympy symbols, "
                            f"but got {v!r} ({type(v).__name__})")


def _build(rows, symbolic):
    """
    Purpose:  Turn a list of rows into a matrix of the right kind.
    Inputs:   rows     - a list of lists, one for each row
              symbolic - True for a sympy Matrix, False for a numpy array
    Returns:  The matrix
    """
    return sp.Matrix(rows) if symbolic else np.array(rows, dtype=float)


def identityTransform():
    """
    Purpose:  A quick way to make a 4x4 identity matrix, which is the frame
              transformation that doesn't move anything.
    Inputs:   None
    Returns:  A 4x4 numpy array
    """
    return np.identity(4)


def makePoint(a, b, c):
    """
    Purpose:  Represent the point (a, b, c) as a vector we can multiply by a transform.
    Inputs:   a, b, c - the x, y, and z values, as numbers or sympy symbols
    Returns:  A vertical 4x1 vector, with 1 (the weighting factor) at the bottom
    Example:  makePoint(1, 2, 3)
    """
    _checkNumbers("makePoint", a, b, c)
    return _build([[a], [b], [c], [1]], _isSymbolic(a, b, c))


def makeTransform(xDirection, yDirection, zDirection, originLocation):
    """
    Purpose:  Create a 4x4 homogeneous transform when you already know which way
              each axis points and where the origin is.
    Inputs:   xDirection, yDirection, zDirection - 3 numbers each, such as (0, 0, 1)
              originLocation                     - 3 numbers, the origin's location
    Returns:  A 4x4 matrix
    How:      Each input becomes one column of the matrix, and then we add
              0, 0, 0, 1 as the bottom row.
    Example:  makeTransform((1, 0, 0), (0, 1, 0), (0, 0, 1), (5, 0, 0))
              is the same as doTrans(5, 0, 0)
    """
    columns = [xDirection, yDirection, zDirection, originLocation]
    for c in columns:
        if len(c) != 3:
            raise ValueError("makeTransform needs four groups of 3 numbers each")
        _checkNumbers("makeTransform", *c)
    symbolic = _isSymbolic(*[v for c in columns for v in c])
    # Row i is made up of item i from each of the four columns
    rows = [[c[i] for c in columns] for i in range(3)] + [[0, 0, 0, 1]]
    return _build(rows, symbolic)


def doTrans(a, b, c):
    """
    Purpose:  Trans(a, b, c), the transform that moves a frame without turning it.
    Inputs:   a, b, c - how far to move along the x, y, and z axes
    Returns:  A 4x4 matrix
    How:      The axes keep their usual directions, and (a, b, c) becomes the origin.
    Example:  doTrans(0, -3, 0)
    """
    _checkNumbers("doTrans", a, b, c)
    return makeTransform((1, 0, 0), (0, 1, 0), (0, 0, 1), (a, b, c))


def _rotation(axis, c, s, symbolic):
    """
    Purpose:  Fill in the 4x4 rotation matrix for the x, y, or z axis.
    Inputs:   axis     - "x", "y", or "z"
              c, s     - the cosine and sine of the angle, already computed
              symbolic - True for a sympy Matrix, False for a numpy array
    Returns:  A 4x4 matrix
    How:      These are the Rot x, Rot y, and Rot z matrices from the summary
              table in the tutorial. We look up the one for this axis.
    """
    rows = {"x": [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]],
            "y": [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]],
            "z": [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
    return _build(rows[axis], symbolic)


def _radians(axis, rad, forceSymbolic=False):
    """
    Purpose:  Do the work for all of the rotation functions that take radians.
    Inputs:   axis          - "x", "y", or "z"
              rad           - the angle in radians, as a number or a sympy symbol
              forceSymbolic - True to get a sympy Matrix even if rad is a number
    Returns:  A 4x4 rotation matrix
    How:      Use sympy's sine and cosine for symbols and Python's for numbers.
    """
    _checkNumbers(f"radiansRot{axis.upper()}", rad)
    if forceSymbolic or _isSymbolic(rad):
        return _rotation(axis, sp.cos(rad), sp.sin(rad), True)
    return _rotation(axis, math.cos(rad), math.sin(rad), False)


def _degrees(axis, deg, forceSymbolic=False):
    """
    Purpose:  Do the work for all of the rotation functions that take degrees.
    Inputs:   axis          - "x", "y", or "z"
              deg           - the angle in degrees, as a number or a sympy symbol
              forceSymbolic - True to get a sympy Matrix even if deg is a number
    Returns:  A 4x4 rotation matrix
    How:      Convert to radians, then find the sine and cosine. Computers can't
              store pi exactly, so the cosine of 90 degrees usually comes out as
              0.00000000000000006 instead of 0. To avoid that, we look up the
              exact answers for 0, 90, 180, and 270 degrees.
    """
    _checkNumbers(f"degreesRot{axis.upper()}", deg)
    if forceSymbolic or _isSymbolic(deg):
        # sp.pi is exact, so cos(90 degrees) is exactly 0, not 6.1e-17
        return _radians(axis, deg * sp.pi / 180, True)
    # Exact (cosine, sine) pairs for the quarter turns. The % 360 turns -90 into 270.
    quarter = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}
    c, s = quarter.get(float(deg) % 360, (math.cos(math.radians(deg)), math.sin(math.radians(deg))))
    return _rotation(axis, c, s, False)


def degreesRotX(deg):
    """
    Purpose:  Rot x, a rotation about the x axis.
    Inputs:   deg - the angle in degrees. Use the right-hand rule to find the
                    positive direction.
    Returns:  A 4x4 rotation matrix
    Example:  degreesRotX(-90)
    """
    return _degrees("x", deg)


def degreesRotY(deg):
    """
    Purpose:  Rot y, a rotation about the y axis.
    Inputs:   deg - the angle in degrees. Use the right-hand rule to find the
                    positive direction.
    Returns:  A 4x4 rotation matrix
    Example:  degreesRotY(-90)
    """
    return _degrees("y", deg)


def degreesRotZ(deg):
    """
    Purpose:  Rot z, a rotation about the z axis.
    Inputs:   deg - the angle in degrees. Use the right-hand rule to find the
                    positive direction.
    Returns:  A 4x4 rotation matrix
    Example:  degreesRotZ(-90)
    """
    return _degrees("z", deg)


def radiansRotX(rad):
    """
    Purpose:  Rot x, a rotation about the x axis.
    Inputs:   rad - the angle in radians. Use the right-hand rule to find the
                    positive direction.
    Returns:  A 4x4 rotation matrix
    Example:  radiansRotX(math.pi / 2)
    """
    return _radians("x", rad)


def radiansRotY(rad):
    """
    Purpose:  Rot y, a rotation about the y axis.
    Inputs:   rad - the angle in radians. Use the right-hand rule to find the
                    positive direction.
    Returns:  A 4x4 rotation matrix
    Example:  radiansRotY(math.pi / 2)
    """
    return _radians("y", rad)


def radiansRotZ(rad):
    """
    Purpose:  Rot z, a rotation about the z axis.
    Inputs:   rad - the angle in radians. Use the right-hand rule to find the
                    positive direction.
    Returns:  A 4x4 rotation matrix
    Example:  radiansRotZ(math.pi / 2)
    """
    return _radians("z", rad)


# =========================== Symbolic versions ============================
# These are the function names from kay_symbolic_transforms.py. They always give
# you a sympy Matrix, even if you pass in ordinary numbers. That keeps answers
# exact and lets you multiply with either * or @.

def makeSpPoint(a, b, c):
    """
    Purpose:  The symbolic version of makePoint.
    Inputs:   a, b, c - the x, y, and z values, as numbers or sympy symbols
    Returns:  A vertical 4x1 sympy Matrix, with 1 at the bottom
    """
    return sp.Matrix([a, b, c, 1])


def spTrans(a, b, c):
    """
    Purpose:  The symbolic version of doTrans.
    Inputs:   a, b, c - how far to move along the x, y, and z axes
    Returns:  A 4x4 sympy Matrix
    Example:  spTrans(0, L1, 0), where L1 is a sympy symbol
    """
    return sp.Matrix([[1, 0, 0, a], [0, 1, 0, b], [0, 0, 1, c], [0, 0, 0, 1]])


def makeSpTransform(x, y, z, origin):
    """
    Purpose:  The symbolic version of makeTransform.
    Inputs:   x, y, z - the direction of each axis, 3 values each
              origin  - the origin's location, 3 values
    Returns:  A 4x4 sympy Matrix
    """
    return sp.Matrix(makeTransform(x, y, z, origin))


def makeSpIdentityTransform():
    """
    Purpose:  The symbolic version of identityTransform.
    Inputs:   None
    Returns:  A 4x4 sympy identity Matrix
    """
    return sp.eye(4)


def degreesSpRotX(deg):
    """
    Purpose:  The symbolic version of degreesRotX, a rotation about the x axis.
    Inputs:   deg - the angle in degrees, as a number or a sympy symbol
    Returns:  A 4x4 sympy Matrix
    """
    return _degrees("x", deg, True)


def degreesSpRotY(deg):
    """
    Purpose:  The symbolic version of degreesRotY, a rotation about the y axis.
    Inputs:   deg - the angle in degrees, as a number or a sympy symbol
    Returns:  A 4x4 sympy Matrix
    """
    return _degrees("y", deg, True)


def degreesSpRotZ(deg):
    """
    Purpose:  The symbolic version of degreesRotZ, a rotation about the z axis.
    Inputs:   deg - the angle in degrees, as a number or a sympy symbol
    Returns:  A 4x4 sympy Matrix
    """
    return _degrees("z", deg, True)


def radiansSpRotX(rad):
    """
    Purpose:  The symbolic version of radiansRotX, a rotation about the x axis.
    Inputs:   rad - the angle in radians, as a number or a sympy symbol
    Returns:  A 4x4 sympy Matrix
    """
    return _radians("x", rad, True)


def radiansSpRotY(rad):
    """
    Purpose:  The symbolic version of radiansRotY, a rotation about the y axis.
    Inputs:   rad - the angle in radians, as a number or a sympy symbol
    Returns:  A 4x4 sympy Matrix
    """
    return _radians("y", rad, True)


def radiansSpRotZ(rad):
    """
    Purpose:  The symbolic version of radiansRotZ, a rotation about the z axis.
    Inputs:   rad - the angle in radians, as a number or a sympy symbol
    Returns:  A 4x4 sympy Matrix
    """
    return _radians("z", rad, True)


# =============================== Comparing ================================

def roundExpr(expr, num_decimal_places=3):
    """
    Purpose:  Make a sympy answer easier to read by rounding its decimals.
              Only use this for printing! Keep the unrounded version for math.
    Inputs:   expr               - a sympy expression or Matrix
              num_decimal_places - how many decimal places to keep
    Returns:  A rounded copy. The original doesn't change.
    How:      Find every decimal number (sp.Float) in the expression and swap it
              for a rounded one. Whole numbers and symbols are left alone.
    """
    return expr.xreplace({n: round(n, num_decimal_places) for n in expr.atoms(sp.Float)})


def isCloseToEqual(thingOne, thingTwo, num_decimal_places=3):
    """
    Purpose:  Check whether two matrices or points are the same, while allowing
              for the tiny errors that computers make with decimals.
    Inputs:   thingOne, thingTwo - numpy arrays or sympy Matrices, in any mix
              num_decimal_places - how closely they have to agree
    Returns:  True or False
    How:      Subtract one from the other. If they're equal, everything that's
              left should be zero, or very close to it. With symbols, a leftover
              might look like 0.0000001*L1, so we check the number in front of
              each term.
    """
    a, b = sp.Matrix(thingOne), sp.Matrix(thingTwo)
    if a.shape != b.shape:
        return False
    # For 3 decimal places, the difference must be less than 0.0005
    tolerance = 0.5 * 10 ** -num_decimal_places
    for difference in (a - b):
        difference = sp.expand(sp.simplify(difference))
        if any(abs(c) >= tolerance for c in difference.as_coefficients_dict().values()):
            return False
    return True


# ================================= Drawing =================================
# These have the same names as in kayHomogeneousTransformGraphics.py, but they
# draw with plotly instead of matplotlib. You can turn a plotly picture with your
# mouse in Colab, in Jupyter, and on a web page.
#
# To make your own picture:
#     fig, ax = createNewBlank3DFigure(xLim=(-2, 2), yLim=(-2, 2), zLim=(-2, 2))
#     draw3DFrame(ax, identityTransform(), labelExtra="-w")
#     plot3DPoint(ax, makePoint(1, 1, 1))
#     fig.show()

# Where the viewer is standing. This makes frames look like the drawings in the
# tutorial: x points out of the screen and towards you, y points right, and z points up.
# "orthographic" means that things don't look smaller when they're farther away.
_CAMERA = dict(eye=dict(x=2.0, y=0.85, z=0.8), projection=dict(type="orthographic"))


def createNewBlank3DFigure(title="", xLabel="", yLabel="", zLabel="",
                           xLim=(-1, 1), yLim=(-1, 1), zLim=(-1, 1), height=480):
    """
    Purpose:  Create an empty 3-D figure for the other functions to draw on.
    Inputs:   title                  - words to put above the picture
              xLabel, yLabel, zLabel - labels for the background grid
              xLim, yLim, zLim       - the (smallest, largest) values to show
              height                 - the height of the picture in pixels
    Returns:  (fig, ax). Pass ax to the drawing functions, and call fig.show()
              when you're ready to see it. In plotly these are the same object.
              We return both so that code written for matplotlib still works.
    """
    def axis(label, limits):
        """Settings for one side of the background: a light grid with no numbers."""
        return dict(title=label, range=list(limits), showbackground=False, showticklabels=False,
                    gridcolor="#E4E4E4", zeroline=False, showspikes=False)
    # Keep one unit the same length on every axis, and keep the box from changing as things move
    spans = [high - low for low, high in (xLim, yLim, zLim)]
    scale = 2.3 / math.sqrt(sum(span ** 2 for span in spans) / 3) / 1.2
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16)), height=height, showlegend=False,
        margin=dict(l=0, r=0, t=50 if title else 10, b=0), paper_bgcolor="white",
        modebar=dict(remove=["toImage", "zoom3d", "pan3d", "orbitRotation", "tableRotation",
                             "resetCameraLastSave3d", "hoverClosest3d"]),
        scene=dict(xaxis=axis(xLabel, xLim), yaxis=axis(yLabel, yLim), zaxis=axis(zLabel, zLim),
                   aspectmode="manual", camera=_CAMERA,
                   aspectratio=dict(zip("xyz", [span * scale for span in spans]))))
    return fig, fig


def _frameTraces(frame, color=one, axisLength=1.0, dashed=False, headSize=None):
    """
    Purpose:  Make the plotly pieces for one coordinate frame.
    Inputs:   frame      - a 4x4 transform
              color      - the color of all three arrows
              axisLength - how long the arrows are: one number, or three for x, y, and z
              dashed     - True for dashed lines
              headSize   - how long the arrowheads are, or None to work it out
    Returns:  A list of two plotly objects: the lines and the arrowheads
    How:      For each axis, draw a line from the origin toward the tip. Plotly
              has no 3-D arrowheads, so we build a small cone out of triangles.
              The base of the cone is a ring of 10 points, and each triangle
              joins the tip to two neighboring points on the ring.
    """
    frame = np.array(frame, dtype=float)
    origin, R = frame[:3, 3], frame[:3, :3]
    lines, vertices, faces = [], [], []
    lengths = [float(v) for v in np.broadcast_to(axisLength, 3)]
    # Don't let long axes have giant arrowheads
    head = headSize or min(0.16 * max(lengths), 0.55)
    radius, sides = 0.31 * head, 10
    for i in range(3):
        d = R[:, i]                       # the direction of this axis
        tip = origin + lengths[i] * d
        base = tip - head * d
        lines += [origin, base, [None] * 3]    # None lifts the pen between lines
        # The other two axes are perpendicular to d, so we can use them to make the ring
        u, v = R[:, (i + 1) % 3], R[:, (i + 2) % 3]
        start = len(vertices)
        vertices.append(tip)
        vertices += [base + radius * (math.cos(t) * u + math.sin(t) * v)
                     for t in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
        # Triangles around the side of the cone, then triangles to close the bottom
        faces += [(start, start + 1 + k, start + 1 + (k + 1) % sides) for k in range(sides)]
        faces += [(start + 1, start + 1 + k, start + 1 + (k + 1) % sides) for k in range(1, sides - 1)]
    # Plotly wants separate lists of x, y, and z values, and zip(*...) splits them up
    lx, ly, lz = zip(*lines)
    vx, vy, vz = zip(*vertices)
    fi, fj, fk = zip(*faces)
    return [
        go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", hoverinfo="skip",
                     line=dict(color=color, width=6, dash="dash" if dashed else "solid")),
        go.Mesh3d(x=vx, y=vy, z=vz, i=fi, j=fj, k=fk, color=color, hoverinfo="skip",
                  lighting=dict(ambient=1, diffuse=0))]


def _frameLabels(frame, name="", color=one, axisLength=1.0, labelOffset=1.15, nudge=(0, 0)):
    """
    Purpose:  Make the x, y, and z labels for a frame.
    Inputs:   frame       - a 4x4 transform
              name        - the subscript, so "w" gives x_w, y_w, z_w
              color       - the color of the labels
              axisLength  - how long the arrows are: one number, or three for x, y, and z
              labelOffset - where the label goes. 1 is at the tip, and 1.15 is
                            a little past it.
              nudge       - (right, down), an extra shift in pixels
    Returns:  A list of three plotly labels
    """
    frame = np.array(frame, dtype=float)
    sub = f"<sub>{name}</sub>" if name else ""
    lengths = np.broadcast_to(axisLength, 3)
    spots = [frame[:3, 3] + lengths[i] * labelOffset * frame[:3, i] for i in range(3)]
    return [dict(x=x, y=y, z=z, text=f"<b>{letter}{sub}</b>", showarrow=False,
                 xshift=nudge[0], yshift=-nudge[1], font=dict(color=color, size=16))
            for letter, (x, y, z) in zip("xyz", spots)]


def _addLabels(fig, labels):
    """
    Purpose:  Add labels to a figure without losing the ones it already has.
    Inputs:   fig    - the figure
              labels - a list of labels from _frameLabels
    Returns:  Nothing. It changes fig.
    """
    fig.layout.scene.annotations = list(fig.layout.scene.annotations) + labels


def draw3DFrame(ax, operatorAsFrame, labelOffset=1.15, originLabel="", labelExtra="",
                colorChoice=one, axisLength=1, plotOrigin=True, blobSize=60, dashed=False,
                labelNudge=(0, 0)):
    """
    Purpose:  Draw a coordinate frame.
    Inputs:   ax              - what createNewBlank3DFigure gave you
              operatorAsFrame - the frame to draw, as a 4x4 transform
              labelOffset     - where to put the labels. 1 is at the arrow's tip.
              originLabel     - words to put next to the origin
              labelExtra      - added to the labels, so "-w" gives x_w, y_w, z_w
              colorChoice     - a color from the palette above, or one like "red"
              axisLength      - how long each arrow is
              plotOrigin      - True to draw a dot at the origin
              blobSize        - how big that dot is
              dashed          - True for dashed lines
              labelNudge      - (right, down), an extra label shift in pixels
    Returns:  Nothing. It draws on ax.
    How:      Column 3 of the matrix says where the frame is, and columns 0, 1,
              and 2 say which way its arrows point.
    Example:  draw3DFrame(ax, doTrans(0, 5, 0), labelExtra="-r")
    """
    ax.add_traces(_frameTraces(operatorAsFrame, colorChoice, axisLength, dashed))
    _addLabels(ax, _frameLabels(operatorAsFrame, labelExtra.lstrip("-"), colorChoice,
                                axisLength, labelOffset, labelNudge))
    if plotOrigin:
        x, y, z = np.array(operatorAsFrame, dtype=float)[:3, 3]
        ax.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], mode="markers+text", text=[originLabel],
                                  textposition="bottom center", hoverinfo="skip",
                                  textfont=dict(color=colorChoice),
                                  marker=dict(size=math.sqrt(blobSize) / 1.6, color=colorChoice)))


def plot3DPoint(ax, point, labelOffset=0, blobSize=60, xyzLabel=True, labelExtra="", colorChoice=two):
    """
    Purpose:  Draw a point.
    Inputs:   ax          - what createNewBlank3DFigure gave you
              point       - a point from makePoint
              labelOffset - not used any more. It's here so older code still runs.
              blobSize    - how big the dot is
              xyzLabel    - True to show the point's coordinates
              labelExtra  - more words to add to the label
              colorChoice - the color of the dot and its label
    Returns:  Nothing. It draws on ax.
    Example:  plot3DPoint(ax, makePoint(2, 3, 4), labelExtra=" p1")
    """
    x, y, z = np.array(point, dtype=float).ravel()[:3]
    label = (f"({x:g}, {y:g}, {z:g})" if xyzLabel else "") + labelExtra
    ax.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], mode="markers+text", text=[label],
                              textposition="top center", textfont=dict(color=colorChoice, size=14),
                              hovertemplate=f"({x:g}, {y:g}, {z:g})<extra></extra>",
                              marker=dict(size=math.sqrt(blobSize) / 1.4, color=colorChoice)))


def drawDottedLine(ax, startPoint, endPoint, numDots=20, colorChoice=four, label="", **ignored):
    """
    Purpose:  Draw a dotted line between two points, for example to show a distance.
    Inputs:   ax                   - what createNewBlank3DFigure gave you
              startPoint, endPoint - points from makePoint
              colorChoice          - the color of the line and its label
              label                - words to put at the middle of the line
              numDots, **ignored   - not used any more. They're here so older
                                     code still runs.
    Returns:  Nothing. It draws on ax.
    """
    a, b = (np.array(p, dtype=float).ravel()[:3] for p in (startPoint, endPoint))
    m = (a + b) / 2
    ax.add_trace(go.Scatter3d(x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]], mode="lines",
                              hoverinfo="skip", line=dict(color=colorChoice, width=4, dash="dot")))
    if label:
        ax.add_trace(go.Scatter3d(x=[m[0]], y=[m[1]], z=[m[2]], mode="text", text=[label],
                                  hoverinfo="skip", textfont=dict(color=colorChoice, size=14)))


# =============================== Live figures ==============================
# These return a finished figure, so you just add .show(), like this:
#     spinFrame("z").show()
#
# HOW THE SLIDERS WORK: we work out every position of the slider ahead of time and
# store them all in the figure. Moving the slider just switches between them. That's
# why the sliders keep working on a web page, where no Python is running.

def _matrixText(m):
    """
    Purpose:  Write out a 4x4 matrix as text for the corner of a figure.
    Inputs:   m - a 4x4 matrix
    Returns:  A string with <br> between the rows
    How:      Change anything that would print as -0.00 to 0. Then pad every
              number to the same width so that the columns line up.
    """
    m = np.array(m, dtype=float) + 0.0
    m[np.abs(m) < 0.0005] = 0
    return "<br>".join(" ".join(f"{v:6.2f}".replace(" ", "&nbsp;") for v in row) for row in m)


def _note(text, matrix=None, hint=None):
    """
    Purpose:  Make the words in the top left of a figure and, if we want one, the
              matrix in the top right.
    Inputs:   text   - the words
              matrix - a 4x4 matrix, or None to leave it out
              hint   - red words at the bottom that tell the reader what to do,
                       or None to leave them out
    Returns:  A list of plotly labels
    """
    notes = [dict(text=text, x=0.02, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top",
                  align="left", showarrow=False, font=dict(size=15))]
    if matrix is not None:
        notes.append(dict(text=_matrixText(matrix), x=0.98, y=0.93, xref="paper", yref="paper",
                          xanchor="right", yanchor="top", align="left", showarrow=False,
                          bgcolor="rgba(255,255,255,0.85)", bordercolor=seven, borderpad=6,
                          font=dict(size=13, family="Courier New, monospace")))
    if hint:
        notes.append(dict(text=f"<b>{hint}</b>", x=0.5, y=0, xref="paper", yref="paper", xanchor="center",
                          yanchor="bottom", showarrow=False, font=dict(size=16, color=two)))
    return notes


def _addSlider(fig, states, active, axisLength, prefix=None, hint="Drag the slider"):
    """
    Purpose:  Add a moving frame to a figure, and a slider to control it.
    Inputs:   fig        - a figure that already has everything that stays still
              states     - one (label, frame, name, words, matrix) for each slider
                           position. label goes under the slider, frame is where the
                           moving frame is, name is its subscript, words go in the
                           top left, and matrix (or None) goes in the top right.
              active     - which position to start at
              axisLength - how long the moving frame's arrows are
              prefix     - words to show before the current label, or None
              hint       - red words above the slider that say what to do
    Returns:  The same figure, with the slider added
    How:      See "HOW THE SLIDERS WORK" above. Each slider position stores the
              new arrow locations, labels, and words.
    """
    stillLabels = [a.to_plotly_json() for a in fig.layout.scene.annotations]
    first = len(fig.data)
    fig.add_traces(_frameTraces(states[active][1], one, axisLength))
    moving = list(range(first, len(fig.data)))

    def labels(frame, name):
        """The labels that stay still, plus the ones for the moving frame."""
        return stillLabels + _frameLabels(frame, name, one, axisLength)

    def step(label, frame, name, text, matrix):
        """Everything that has to change when the slider gets to this position."""
        traces = _frameTraces(frame, one, axisLength)
        changes = {key: [getattr(t, key) for t in traces] for key in ("x", "y", "z")}
        return dict(label=label, method="update",
                    args=[changes, {"annotations": _note(text, matrix, hint),
                                    "scene.annotations": labels(frame, name)}, moving])

    fig.layout.scene.annotations = labels(*states[active][1:3])
    fig.layout.scene.domain.y = [0.08, 1]       # leave room at the bottom for the hint
    fig.update_layout(
        annotations=_note(states[active][3], states[active][4], hint),
        margin=dict(l=0, r=0, t=10, b=0),
        sliders=[dict(active=active, x=0.05, len=0.9, pad=dict(t=10, b=10),
                      currentvalue=dict(visible=prefix is not None, prefix=prefix or "", font=dict(size=18)),
                      font=dict(size=16),
                      steps=[step(*state) for state in states])])
    return fig


def showTwoFrames(nameOne, frameOne, nameTwo, frameTwo, height=480):
    """
    Purpose:  Draw two frames that share an origin, with buttons to see both of
              them or just one.
    Inputs:   nameOne, frameOne - the first frame's subscript and 4x4 transform
              nameTwo, frameTwo - the second frame's subscript and 4x4 transform
              height            - the height of the picture in pixels
    Returns:  A figure
    How:      Draw both frames, then have each button show or hide one of them.
              The second frame is drawn shorter so that you can still see both
              when two axes point the same way.
    Example:  showTwoFrames("j", identityTransform(), "k", degreesRotZ(90)).show()
    """
    fig, ax = createNewBlank3DFigure(xLim=(-1.3, 1.3), yLim=(-1.3, 1.3), zLim=(-0.3, 1.3), height=height)
    draw3DFrame(ax, frameOne, labelExtra=nameOne, colorChoice=one)
    countOne = len(fig.data)
    draw3DFrame(ax, frameTwo, labelExtra=nameTwo, colorChoice=two, axisLength=0.7, labelNudge=(12, 12))
    labels = [a.to_plotly_json() for a in fig.layout.scene.annotations]

    def button(text, showOne, showTwo):
        """One button. showOne and showTwo say which frames it makes visible."""
        visible = [showOne if i < countOne else showTwo for i in range(len(fig.data))]
        return dict(label=text, method="update",
                    args=[{"visible": visible},
                          {"scene.annotations": (labels[:3] if showOne else []) + (labels[3:] if showTwo else [])}])

    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="right", x=0.02, y=0.99, xanchor="left", yanchor="top", showactive=True,
        buttons=[button(f"(a) {nameOne} and {nameTwo}", True, True),
                 button(f"(b) {nameOne} only", True, False), button(f"(c) {nameTwo} only", False, True)])])
    return fig


def spinFrame(axis="z", startName="k", start=0, startFrame=None, showMatrix=True):
    """
    Purpose:  Show a rotation about one axis, with a slider for the angle.
    Inputs:   axis       - "x", "y", or "z"
              startName  - the subscript for the gray frame, which stays still
              start      - the angle to begin at. Use a multiple of 15.
              startFrame - which way the gray frame points, as a 4x4 transform.
                           If you leave it out, x is out, y is right, and z is up.
              showMatrix - True to show the rotation matrix in the corner
    Returns:  A figure
    How:      Draw the gray frame, then work out where the blue frame would be
              every 15 degrees from -180 to 180.
    Example:  spinFrame("x").show()
    """
    startFrame = identityTransform() if startFrame is None else np.array(startFrame, dtype=float)
    fig, ax = createNewBlank3DFigure(xLim=(-1.3, 1.3), yLim=(-1.3, 1.3), zLim=(-1.3, 1.3), height=460)
    draw3DFrame(ax, startFrame, labelExtra=startName, colorChoice=seven, axisLength=1)
    angles = list(range(-180, 181, 15))
    states = []
    for a in angles:
        rotation = _degrees(axis, a)
        states.append((f"{a}°", startFrame @ rotation, "", f"Rot {axis} ({a}°)" if showMatrix else f"Rotated {a}° about {axis}",
                       rotation if showMatrix else None))
    _addSlider(fig, states, angles.index(start), 0.85, f"Rotation about {axis}: ",
               f"Drag the slider below to see the rotation about {axis}<br>"
               "Modify and rerun the code to try a different axis")
    fig.layout.scene.domain.y = [0.14, 1]       # leave room for two lines of words
    return fig


def walkThrough(steps, axes="moving", start=None, startName="w", endName="g", about=None):
    """
    Purpose:  Step through a sequence of moves with a slider, using either the
              moving axes or the fixed axes approach.
    Inputs:   steps     - a list of moves. ("x", -90) is a rotation of -90 degrees
                          about x, and (0, 0, 5) is a translation.
              axes      - "moving" or "fixed"
              start     - where the frame starts. If you leave it out, it starts
                          at the world frame.
              startName - the subscript for the frame at the start
              endName   - the subscript for the frame at the end
              about     - only for "fixed": use this frame's axes instead of the
                          world's. This is for the IMPORTANT WARNING example.
    Returns:  A figure
    How:      Keep track of where the frame is now (current) and multiply by one
              move at a time. The side we multiply on is the whole difference
              between the two approaches:
                  moving axes:  current @ move   (new moves go on the right)
                  fixed axes:   move @ current   (new moves go on the left)
              Each move is split into 6 small ones so you can watch it happen.
    Example:  walkThrough([("x", -90), ("z", -90), (0, 0, 5)], axes="moving").show()
    """
    if axes not in ("moving", "fixed"):
        raise ValueError('axes must be "moving" or "fixed"')
    whose = "its current" if axes == "moving" else "the fixed" if about is None else f"{endName}'s"
    start = identityTransform() if start is None else np.array(start, dtype=float)
    about = identityTransform() if about is None else np.array(about, dtype=float)
    tweens = 6      # how many small moves to split each step into
    current, states = start, [("start", start, startName, "Start", start)]
    for n, step in enumerate(steps, 1):
        rotating = isinstance(step[0], str)
        words = (f"Step {n}: Rot {step[0]} ({step[1]}°)<br>about {whose} {step[0]} axis".replace("(-", "(−") if rotating
                 else f"Step {n}: Trans {tuple(step)}<br>along {whose} axes")
        for t in range(1, tweens + 1):
            part = t / tweens
            move = _degrees(step[0], step[1] * part) if rotating else doTrans(*[v * part for v in step])
            if axes == "moving":
                frame = current @ move
            else:
                # Switch to the coordinates of the frame we're rotating about, do the
                # move there, and switch back. If that's the world frame, about and its
                # inverse are both the identity, and this is just move @ current.
                frame = about @ move @ np.linalg.inv(about) @ current
            done = t == tweens
            label = f"after step {n}" if done else ""
            name = endName if done and n == len(steps) else ""
            states.append((label, frame, name, words, frame))
        current = frame
    # Find everywhere the frame goes, so that the picture is big enough to show it all
    reach = np.array([s[1][:3, 3] for s in states] + [about[:3, 3]])
    low, high = reach.min(axis=0) - 2.0, reach.max(axis=0) + 2.0
    fig, ax = createNewBlank3DFigure(xLim=(low[0], high[0]), yLim=(low[1], high[1]),
                                     zLim=(low[2], high[2]), height=450)
    draw3DFrame(ax, start, labelExtra=startName, colorChoice=seven, axisLength=1.6, dashed=True)
    if not np.allclose(about, start):
        draw3DFrame(ax, about, labelExtra=endName, colorChoice=five, axisLength=1.6)
        for i, s in enumerate(states):
            states[i] = (s[0], s[1], startName, s[3], s[4])
    return _addSlider(fig, states, 0, 1.6, hint="Drag the slider to watch each step")


# Which way each word points. Here "out" is along x, "right" is along y, and "up"
# is along z.
_DIRECTIONS = {"out": (1, 0, 0), "into": (-1, 0, 0), "right": (0, 1, 0),
               "left": (0, -1, 0), "up": (0, 0, 1), "down": (0, 0, -1)}


def frameFromWords(x, y, z):
    """
    Purpose:  Describe which way a frame's axes point using words, not numbers.
    Inputs:   x, y, z - each one is "out", "into", "right", "left", "up", or "down".
                        "out" is out of the screen and towards you, and "into" is
                        into the screen and away from you.
    Returns:  A 4x4 transform with its origin at (0, 0, 0)
    How:      Look up the direction for each word and use them as the columns.
    Example:  frameFromWords(x="right", y="out", z="down")
    """
    for word in (x, y, z):
        if word not in _DIRECTIONS:
            raise ValueError(f"{word!r} isn't one of the directions: " + ", ".join(_DIRECTIONS))
    return makeTransform(_DIRECTIONS[x], _DIRECTIONS[y], _DIRECTIONS[z], (0, 0, 0))


def _cubeFace(corner, sideOne, sideTwo, color, dotColor=None):
    """
    Purpose:  Make one side of the cube, with polka dots if we want them.
    Inputs:   corner           - the location of one corner, 3 numbers
              sideOne, sideTwo - the directions of the two edges from that corner
              color            - the color of the face
              dotColor         - the color of the dots, or None for no dots
    Returns:  A list of plotly objects
    How:      A face is two triangles. Each dot is a small 8-sided shape made of
              triangles. We put dots just above and just below the face so that
              you can see them from both sides.
    """
    corner, sideOne, sideTwo = (np.array(v, dtype=float) for v in (corner, sideOne, sideTwo))
    flat = dict(hoverinfo="skip", lighting=dict(ambient=1, diffuse=0, specular=0))
    x, y, z = zip(corner, corner + sideOne, corner + sideOne + sideTwo, corner + sideTwo)
    pieces = [go.Mesh3d(x=x, y=y, z=z, i=[0, 0], j=[1, 2], k=[2, 3], color=color, **flat)]
    if dotColor:
        vertices, faces, across = [], [], 6
        for side in (0.006, -0.006):
            for m in range(across):
                for n in range(across):
                    center = (corner + sideOne * (m + 0.5) / across + sideTwo * (n + 0.5) / across
                              + side * np.cross(sideOne, sideTwo))
                    first = len(vertices)
                    for t in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                        vertices.append(center + 0.045 * (math.cos(t) * sideOne + math.sin(t) * sideTwo))
                    faces += [(first, first + p, first + p + 1) for p in range(1, 7)]
        x, y, z = zip(*vertices)
        i, j, k = zip(*faces)
        pieces.append(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=dotColor, **flat))
    return pieces


def showCube(height=400):
    """
    Purpose:  Show that one flat drawing of three axes can mean two different
              3-D frames. These are Figures 1.5 and 1.6, the live views of Figures 1.3 and 1.4.
    Inputs:   height - the height of the picture in pixels
    Returns:  A figure with two cubes, side by side. Each one turns separately.
    How:      Both cubes are the same. On the left, the viewer is below the cube, the
              origin is at the front, and x goes in, away from you. On the right, the
              viewer is above the cube, the origin is at the back, and x comes out
              towards you. We chose the two viewing positions so that both sets of
              axes look the same on the screen until you turn them.
    """
    pink, yellow, purple, blue = "#FA80B4", "#FFE080", "#8B1A8B", "#1010F0"
    # The front (at x = 1) is missing so that we can see inside
    faces = (_cubeFace((0, 0, 0), (0, 1, 0), (0, 0, 1), "black")                      # back
             + _cubeFace((0, 0, 0), (1, 0, 0), (0, 0, 1), pink)                       # left side
             + _cubeFace((0, 1, 0), (1, 0, 0), (0, 0, 1), pink)                       # right side
             + _cubeFace((0, 0, 1), (1, 0, 0), (0, 1, 0), yellow, "#A8641E")          # top
             + _cubeFace((0, 0, 0), (1, 0, 0), (0, 1, 0), purple, "#F0C8F0"))         # bottom
    fromBelow = makeTransform((-1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    fromAbove = makeTransform((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0))

    # Plotly calls each 3-D picture a "scene". Ours are named scene and scene2.
    fig = go.Figure()
    titles = []
    for name, frame, up, sides, title in (
            ("scene", fromBelow, -1, [0, 0.48],
             "<b>Figure 1.5: live view of Figure 1.3</b><br>x points towards the back of the cube"),
            ("scene2", fromAbove, 1, [0.52, 1],
             "<b>Figure 1.6: live view of Figure 1.4</b><br>x points towards the front of the cube")):
        for piece in faces + _frameTraces(frame, blue, 1.55):
            piece = go.Figure(piece).data[0]        # a copy, so that each scene has its own
            piece.scene = name
            fig.add_trace(piece)
        # Hide the background grid, because it would give away the answer
        hidden = dict(visible=False)
        fig.update_layout({name: dict(
            domain=dict(x=sides, y=[0.08, 0.86]), aspectmode="manual", aspectratio=dict(x=2.25, y=2.25, z=2.25),
            xaxis=dict(range=[-1.05, 2.05], **hidden), yaxis=dict(range=[-1.05, 2.05], **hidden),
            zaxis=dict(range=[-0.8, 2.3], **hidden),
            camera=dict(eye=dict(x=2.0, y=0.85 * up, z=0.8 * up), projection=dict(type="orthographic")),
            annotations=_frameLabels(frame, "", blue, 1.55, 1.12))})
        titles.append(dict(text=title, x=sum(sides) / 2, y=1, xref="paper", yref="paper", xanchor="center",
                           yanchor="top", showarrow=False, font=dict(size=16)))
    hint = dict(text="<b>Click and drag each cube to turn it</b>", x=0.5, y=0, xref="paper", yref="paper",
                xanchor="center", yanchor="bottom", showarrow=False, font=dict(size=22, color=two))
    fig.update_layout(height=height, showlegend=False, paper_bgcolor="white", annotations=titles + [hint],
                      margin=dict(l=0, r=0, t=10, b=5),
                      modebar=dict(remove=["toImage", "zoom3d", "pan3d", "orbitRotation", "tableRotation",
                                           "resetCameraLastSave3d", "hoverClosest3d"]))
    return fig


def showPointOnAxes(point=(2, 3, 4), frame=None, ground=None, height=540):
    """
    Purpose:  Show how to plot a point on 3-D axes, one step at a time.
    Inputs:   point  - the three coordinates. They can be negative.
              frame  - which way the axes point. Use frameFromWords to make one.
                       If you leave it out, x is out, y is right, and z is up.
              ground - the two axes that make up the groundplane, such as "xy". If you
                       leave it out, we use the two that don't point up or down.
              height - the height of the picture in pixels
    Returns:  A figure with a slider
    How:      This follows the steps in the tutorial. Steps 1 and 2 add tick marks to
              the two axes on the groundplane, and label the point's coordinates.
              Step 3 draws lines to show the point's projection on the groundplane.
              Step 4 draws a line through it, parallel to the axis that's left, and adds
              tick marks. Step 5 plots the point. Everything is drawn at the beginning,
              and the slider controls what you can see.
              If a coordinate is negative, we also draw the other side of that axis when
              we get to its step. If a coordinate is large, we put the tick marks farther apart.
    Example:  showPointOnAxes((2, 3, 4), frameFromWords("up", "right", "into")).show()
    """
    frame = identityTransform() if frame is None else np.array(frame, dtype=float)
    try:
        point = [float(v) for v in point]
    except (TypeError, ValueError):
        point = []
    if len(point) != 3:
        raise ValueError("A point needs three numbers in parentheses, such as (2, 3, 4)")
    if ground is None:
        vertical = int(np.argmax(np.abs(frame[2, :3])))
        ground = "xyz".replace("xyz"[vertical], "")
    g1, g2 = ("xyz".index(letter) for letter in ground)
    other = 3 - g1 - g2                     # 0 + 1 + 2 is 3, so this is the axis that's left
    n1, n2, n3 = ("xyz"[i] for i in (g1, g2, other))
    v1, v2, v3 = (point[i] for i in (g1, g2, other))

    # Use the smallest spacing that gives us at most 12 tick marks: 1, 2, 5, 10, 20, 50, ...
    biggest, spacing = max(abs(v) for v in point), 1
    while biggest / spacing > 12:
        spacing *= 2.5 if str(spacing).startswith("2") else 2
        spacing = int(spacing)
    unit = max(5 * spacing, biggest) / 5    # so that everything else can grow with the picture
    above = [max(5 * spacing, v) + 1.3 * unit for v in point]
    below = [-min(0, v) + (0.6 * unit if v < 0 else 0) for v in point]

    def place(**moves):
        """The spot you get to by moving along the named axes, as in place(x=2, y=3)."""
        return (frame @ makePoint(*[moves.get(letter, 0) for letter in "xyz"])).ravel()[:3]

    def lines(points, color, width):
        """A plotly line through a list of points."""
        x, y, z = zip(*(points or [[None] * 3]))
        return go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip", line=dict(color=color, width=width))

    def ticks(axis, along, low, high, startAt=(0, 0, 0)):
        """Tick marks on one axis, from low to high, parallel to the axis called along."""
        # Ticks that point in and out of the screen look short, so make those longer
        size = (0.42 if abs(frame[0, along]) > 0.5 else 0.17) * unit
        points = []
        for n in range(math.ceil(low / spacing), math.floor(high / spacing) + 1):
            if n == 0:
                continue
            for end in (-size, size):
                p = np.array(startAt, dtype=float)
                p[axis] += n * spacing
                p[along] += end
                points.append((frame @ makePoint(*p)).ravel()[:3])
            points.append([None] * 3)
        return points

    # Make a box that's big enough for the axes, in both directions
    ends = [[0, 0, 0]]
    for i in range(3):
        ends += [1.12 * above[i] * frame[:3, i], -1.05 * below[i] * frame[:3, i]]
    corners = [place(**{n1: a, n2: b}) for a in (-below[g1], above[g1]) for b in (-below[g2], above[g2])]
    box = np.array(ends + corners)
    low, high = box.min(axis=0) - 0.5 * unit, box.max(axis=0) + 0.5 * unit
    fig, ax = createNewBlank3DFigure(xLim=(low[0], high[0]), yLim=(low[1], high[1]),
                                     zLim=(low[2], high[2]), height=height)
    ratio = fig.layout.scene.aspectratio
    fig.update_layout(scene_aspectratio=dict(x=ratio.x * 0.84, y=ratio.y * 0.84, z=ratio.z * 0.84))
    # A light sheet for the groundplane, in place of the background grid. You can see through it.
    fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
    # It has three pieces, because it grows when one of its axes does
    def sheet(from1, to1, from2, to2):
        """One piece of the groundplane, between these values on its two axes."""
        x, y, z = zip(*[place(**{n1: a, n2: b}) for a in (from1, to1) for b in (from2, to2)])
        return go.Mesh3d(x=x, y=y, z=z, i=[0, 1], j=[1, 2], k=[2, 3], color="#C9D6B8", opacity=0.28,
                         hoverinfo="skip", lighting=dict(ambient=1, diffuse=0))

    def otherSide(axis):
        """The part of an axis on the other side of the origin. It's blank if we don't need it."""
        return lines([[0, 0, 0], -below[axis] * frame[:3, axis]] if below[axis] else [], "#333333", 6)

    fig.add_trace(sheet(0, above[g1], 0, above[g2]))
    fig.add_traces(_frameTraces(frame, "#333333", above, headSize=0.5 * unit))
    _addLabels(fig, _frameLabels(frame, "", "#333333", above, labelOffset=1.08))
    always = len(fig.data)

    # Ticks on the axis that's left should go sideways on the screen, so use whichever
    # groundplane axis points more to the left or right
    sideways = max((g1, g2), key=lambda i: abs(frame[1, i]))
    shadow = [0, 0, 0]
    shadow[g1], shadow[g2] = v1, v2
    corner, end = place(**{n1: v1, n2: v2}), (frame @ makePoint(*point)).ravel()[:3]
    edge = 0.9 * unit                       # don't put ticks under the arrowheads

    def spot(where, color, size=5):
        """A dot at one location."""
        return go.Scatter3d(x=[where[0]], y=[where[1]], z=[where[2]], mode="markers", hoverinfo="skip",
                            marker=dict(size=size, color=color))

    # Steps 1 and 2: tick marks on the groundplane axes, and a dot at each coordinate. If a
    # coordinate is negative, this is also when we draw the other side of its axis.
    fig.add_trace(otherSide(g1))
    fig.add_trace(sheet(-below[g1], 0, 0, above[g2]))
    fig.add_trace(lines(ticks(g1, g2, -below[g1], above[g1] - edge), "#333333", 4))
    fig.add_trace(spot(place(**{n1: v1}), one))
    fig.add_trace(otherSide(g2))
    fig.add_trace(sheet(-below[g1], above[g1], -below[g2], 0))
    fig.add_trace(lines(ticks(g2, g1, -below[g2], above[g2] - edge), "#333333", 4))
    fig.add_trace(spot(place(**{n2: v2}), one))
    # Step 3: from each groundplane axis over to the projection
    fig.add_trace(lines([place(**{n1: v1}), corner, place(**{n2: v2})], one, 7))
    # Step 4: from the projection, parallel to the axis that's left
    fig.add_trace(otherSide(other))
    fig.add_trace(lines([corner, end], two, 7))
    fig.add_trace(lines(ticks(other, sideways, min(0, v3), max(0, v3), shadow), two, 4))
    fig.add_trace(lines(ticks(other, sideways, -below[other], above[other] - edge), "#333333", 4))
    # Step 5: the point
    fig.add_trace(spot(end, two, 9))

    def label(where, text, color, **shift):
        """Words next to one location."""
        return dict(x=where[0], y=where[1], z=where[2], text=f"<b>{text}</b>", showarrow=False,
                    bgcolor="rgba(255,255,255,0.75)", font=dict(color=color, size=16), **shift)

    depth = g1 if sideways == g2 else g2
    lineGoesRight = point[sideways] * frame[1, sideways] > 0
    lineGoesDown = point[depth] * frame[0, depth] > 0

    def beside(axis):
        """Put a number on the side of its axis that the blue lines aren't on."""
        return (dict(yshift=20 if lineGoesDown else -20) if axis == sideways
                else dict(xshift=-24 if lineGoesRight else 24, yshift=4))

    axisLabels = [a.to_plotly_json() for a in fig.layout.scene.annotations]
    first, second = (label(place(**{n: v}), f"{v:g}", one, **beside(axis))
                     for n, v, axis in ((n1, v1, g1), (n2, v2, g2)))
    third = label((corner + end) / 2, f"{v3:g}", two, xshift=22)
    final = label(end, f"({point[0]:g}, {point[1]:g}, {point[2]:g})", two, xshift=48, yshift=16)
    where = "(" + ", ".join(f"{v:g}" for v in shadow) + ")"
    apart = "one unit" if spacing == 1 else f"{spacing} units"
    words = [("The axes", []),
             (f"Step 1: add tick marks to the {n1} axis, and label {v1:g}<br>(The tick marks are {apart} apart)", [first]),
             (f"Step 2: add tick marks to the {n2} axis, and label {v2:g}", [first, second]),
             (f"Step 3: draw lines to show where {where} is<br>on the {n1}{n2} groundplane", [first, second]),
             (f"Step 4: draw a line through {where}<br>parallel to the {n3} axis, and add tick marks", [first, second, third]),
             (f"Step 5: go {v3:g} along that line and plot the point", [first, second, third, final])]
    shownAfter = [0, 4, 8, 9, 13, 14]         # how many of the extra pieces each position shows
    # The words that go under the slider. There isn't much room, so these are short.
    under = ["axes", f"<b>step 1</b><br>{n1} tick marks,<br>label {v1:g}", f"<b>step 2</b><br>{n2} tick marks,<br>label {v2:g}",
             f"<b>step 3</b><br>lines to<br>{where}", f"<b>step 4</b><br>line parallel<br>to {n3}, with ticks",
             "<b>step 5</b><br>plot the<br>point"]
    hint = "Drag the slider to plot the point one step at a time"

    def top(text):
        """The words at the top left, in big bold letters, and the red hint."""
        notes = _note(f"<b>{text}</b>", hint=hint)
        notes[0]["font"] = dict(size=20)
        return notes

    steps = []
    for n, (text, extra) in enumerate(words):
        visible = [i < always + shownAfter[n] for i in range(len(fig.data))]
        steps.append(dict(label=under[n], method="update",
                          args=[{"visible": visible},
                                {"annotations": top(text), "scene.annotations": axisLabels + extra}]))
    fig.layout.scene.domain.y = [0.08, 0.95]       # leave room at the bottom for the hint
    # Start with just the axes
    for i, trace in enumerate(fig.data):
        trace.visible = i < always
    fig.update_layout(annotations=top(words[0][0]), margin=dict(l=0, r=0, t=10, b=0),
                      sliders=[dict(active=0, x=0.07, len=0.86, pad=dict(t=10, b=50),
                                    currentvalue=dict(visible=False), font=dict(size=15), steps=steps)])
    return fig


# ---------------------- The airport and the robot arm ----------------------

def _placed(frame, points):
    """
    Purpose:  Convert a list of points from one frame's coordinates to tower (or world)
              coordinates, so that we can draw them.
    Inputs:   frame  - a 4x4 transform
              points - a list of (x, y, z) points in that frame's coordinates
    Returns:  Three arrays: all of the x values, all of the y values, and all of the z values
    How:      Put the points in the columns of one big matrix, and multiply once.
    """
    return (np.array(frame, dtype=float) @ np.array([[*p, 1] for p in points], dtype=float).T)[:3]


def _box(low, high, color, frame=None):
    """
    Purpose:  Make a solid box with sides parallel to the axes of a frame.
    Inputs:   low, high - opposite corners of the box, 3 numbers each
              color     - the color of the box
              frame     - the frame that low and high are measured in. If you leave it
                          out, we don't convert them.
    Returns:  A list with one plotly object
    How:      List the 8 corners, and then make two triangles for each of the 6 sides.
    """
    corners = [[(low, high)[a][0], (low, high)[b][1], (low, high)[c][2]]
               for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    x, y, z = _placed(identityTransform() if frame is None else frame, corners)
    i, j, k = zip((0, 1, 3), (0, 3, 2), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
                  (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 3, 7), (1, 7, 5))
    return [go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=color, hoverinfo="skip", flatshading=True)]


def _planeTraces(frame):
    """
    Purpose:  Draw a simple airplane.
    Inputs:   frame - the plane coordinate frame, as a 4x4 transform
    Returns:  A list with two plotly objects: the body, and the wings and tail
    How:      First we describe the plane in plane coordinates, where the nose is at
              (0, 0, 0), x points towards the top of the plane, y points to the
              captain's right, and z points out the front. Then we multiply every
              point by the frame to find out where to draw it.
    """
    # The body: rings of 12 points, each with a (distance from the nose, radius, height)
    rings, sides = [(0, 0.05, 0), (-2, 1.1, 0), (-5, 1.6, 0), (-15, 1.6, 0), (-21, 0.3, 0.9)], 12
    points = [(height + radius * math.cos(t), radius * math.sin(t), z) for z, radius, height in rings
              for t in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
    faces = []
    for ring in range(len(rings) - 1):
        for n in range(sides):
            a, b = ring * sides + n, ring * sides + (n + 1) % sides
            faces += [(a, b, a + sides), (b, b + sides, a + sides)]
    x, y, z = _placed(frame, points)
    i, j, k = zip(*faces)
    body = go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color="#DCE6F2", hoverinfo="skip")
    # Two wings, two small wings at the back, and the tail. Each one is a flat shape with 4 corners.
    shapes = [[(-0.4, side * 1, -8), (-0.4, side * 11, -13), (-0.4, side * 11, -14.5), (-0.4, side * 1, -12.5)]
              for side in (1, -1)]
    shapes += [[(1, side * 0.3, -18), (1, side * 4, -20.5), (1, side * 4, -21.5), (1, side * 0.3, -21)]
               for side in (1, -1)]
    shapes += [[(1.2, 0, -16.5), (6, 0, -20.5), (6, 0, -22), (1, 0, -21)]]
    x, y, z = _placed(frame, [p for shape in shapes for p in shape])
    faces = [(4 * n + a, 4 * n + b, 4 * n + c) for n in range(len(shapes)) for a, b, c in ((0, 1, 2), (0, 2, 3))]
    i, j, k = zip(*faces)
    wings = go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color="#8FA9C9", hoverinfo="skip",
                      lighting=dict(ambient=0.9, diffuse=0.2))
    return [body, wings]


def _truckTraces(frame):
    """
    Purpose:  Draw a simple fuel truck. It's bigger than it should be, so you can see it.
    Inputs:   frame - the truck coordinate frame, as a 4x4 transform. The origin is on the
                      ground at the front of the truck, x points out the front, y points
                      to the driver's left, and z points up.
    Returns:  A list of plotly objects
    How:      A box for the cab, a box for the tank, and dark boxes for the wheels.
    """
    parts = _box((-3, -1.7, 0.8), (0, 1.7, 4.2), "#E9A06B", frame) + _box((-11, -1.7, 1.3), (-3.4, 1.7, 4.6), "#D9DDE3", frame)
    for x in (-2.4, -6, -9.8):
        parts += _box((x, -1.9, 0), (x + 1.5, 1.9, 1.4), "#444444", frame)
    return parts


def _droneTraces(frame):
    """
    Purpose:  Draw a simple drone. It's bigger than it should be, so you can see it.
    Inputs:   frame - the drone coordinate frame, as a 4x4 transform. The origin is at the
                      middle of the drone, x points out the front, y points to its left,
                      and z points up.
    Returns:  A list of plotly objects
    How:      A box for the body, two thin boxes for the arms, and a flat box for each of
              the four propellers.
    """
    parts = _box((-1.2, -1, -0.8), (1.2, 1, 0.3), "#5E6B78", frame)
    for side in (-1, 1):
        parts += _box((side * 2.6 - 0.25, -3, -0.2), (side * 2.6 + 0.25, 3, 0.1), "#5E6B78", frame)
        for end in (-3, 3):
            parts += _box((side * 2.6 - 1.5, end - 1.5, 0.3), (side * 2.6 + 1.5, end + 1.5, 0.45), "#7FC4BA", frame)
    return parts + _box((-2.6, -0.25, -0.2), (2.6, 0.25, 0.1), "#5E6B78", frame)


def _mechanicTraces(location):
    """
    Purpose:  Draw a simple person. They're bigger than they should be, so you can see them.
    Inputs:   location - where the person is standing, in tower coordinates
    Returns:  A list of plotly objects
    How:      One box for the legs, one for the body, and one for the head.
    """
    frame = doTrans(*location)
    return (_box((-0.5, -0.7, 0), (0.5, 0.7, 2), "#3B4A5A", frame) + _box((-0.6, -1, 2), (0.6, 1, 4.2), "#E9A06B", frame)
            + _box((-0.5, -0.5, 4.4), (0.5, 0.5, 5.5), "#C99A78", frame))


# The plane frame when the plane is parked on the runway, relative to the tower. The
# plane's x axis points up, its y axis points West, and its z axis points South, back
# towards the tower. Its nose is at (50, 5, 0).
_PARKED = ((0, 0, 1), (0, 1, 0), (-1, 0, 0), (50, 5, 0))

# For each frame at the airport: the subscript for its axes, and the two axes on the
# groundplane when the plane is parked
_GROUND = {"tower": ("t", "xy"), "plane": ("p", "yz")}

_ARROWS = "#6A3D9A"  # purple, for the arrows that show distances, so they stand out from the dotted lines
_HEAD = 2.4       # how long the arrowheads are in the airport pictures
_WIDE = 1.9       # how much wider we draw distances along the tower's y axis

# How long the plane's axes are. The plane's y axis points along the tower's y axis.
_PLANE_AXES = (15, 9, 15)


def _unstretch(traces, middle):
    """
    Purpose:  Keep solid things from looking too wide. We draw distances along the tower's
              y axis wider than they really are, so that there's room for the numbers.
    Inputs:   traces - a list of plotly objects
              middle - the y value of the middle of the thing
    Returns:  The same list
    How:      Squeeze every y value towards the middle by the same amount that the
              picture stretches it.
    """
    for trace in traces:
        trace.y = [None if v is None else middle + (v - middle) / _WIDE for v in trace.y]
    return traces


def _airAxes(frame, color, lengths, head=_HEAD):
    """
    Purpose:  Make the axes for one frame at the airport.
    Inputs:   frame   - the frame, as a 4x4 transform
              color   - the color of the axes
              lengths - how long they are: one number, or three for x, y, and z
              head    - how long the arrowheads are
    Returns:  A list of two plotly objects: the lines and the arrowheads
    How:      Start with _frameTraces, and then squeeze each arrowhead towards its tip so
              that it doesn't look stretched. Each arrowhead has 11 points, and the tip is
              the first one. Each line has 3 points, and the second one is its end.
    """
    lines, heads = _frameTraces(frame, color, lengths, headSize=head)
    y, ends = list(heads.y), list(lines.y)
    for n in range(3):
        tip = y[11 * n]
        y[11 * n:11 * n + 11] = [tip + (v - tip) / _WIDE for v in y[11 * n:11 * n + 11]]
        ends[3 * n + 1] = tip + (ends[3 * n + 1] - tip) / _WIDE
    heads.y, lines.y = y, ends
    return [lines, heads]


def _distanceArrow(start, end, across):
    """
    Purpose:  Make a line with an arrowhead at both ends, like <--- 50 --->, to go next to
              a distance. This is how Figure 2.1 shows its distances.
    Inputs:   start, end - where the line starts and ends, in tower coordinates
              across     - a direction that is perpendicular to the line, which we use to
                           spread out the arrowheads
    Returns:  A list of points for plotly, with None between the pieces. It's empty if the
              distance is 0.
    """
    start, end, across = (np.array(v, dtype=float) for v in (start, end, across))
    length = np.linalg.norm(end - start)
    if length < 0.05:
        return []
    d = (end - start) / length
    size = min(1.6, 0.35 * length)
    points = [start, end, [None] * 3]
    for tip, way in ((start, 1), (end, -1)):
        for side in (-1, 1):
            points += [tip, tip + way * size * d + side * 0.45 * size * across, [None] * 3]
    return points


def _airport(height=470, longAxes=True, include=()):
    """
    Purpose:  Start a figure with the ground, the control tower, and the tower's axes.
    Inputs:   height   - the height of the picture in pixels
              longAxes - True to make the tower's axes long, with a tick mark every 5
                         meters and a number every 10 meters
              include  - points in tower coordinates that have to fit in the picture
    Returns:  (fig, ax), the same as createNewBlank3DFigure
    How:      This time the viewer stands so that the picture looks like the drawings of
              the airport: x points right, y points into the screen, and z points up.
    """
    limits = np.array([[-8, 76], [-7, 30], [-3, 33]], dtype=float)
    for p in include:
        limits[:, 0], limits[:, 1] = np.minimum(limits[:, 0], np.array(p) - 4), np.maximum(limits[:, 1], np.array(p) + 4)
    fig, ax = createNewBlank3DFigure(*[""] * 4, *limits, height=height)
    ratio = fig.layout.scene.aspectratio
    fig.update_layout(scene_aspectratio=dict(x=ratio.x * 1.12, y=ratio.y * 1.12 * _WIDE, z=ratio.z * 1.12))
    fig.layout.scene.camera.eye = dict(x=0.45, y=-2.15, z=0.7)
    fig.layout.scene.camera.center = dict(x=0, y=0, z=-0.17)
    for side in ("xaxis", "yaxis", "zaxis"):      # the background grid would look like tick marks
        fig.layout.scene[side].visible = False
    fig.add_traces([go.Mesh3d(x=[-8, 76, 76, -8], y=[-7, -7, 30, 30], z=[-1.7] * 4, i=[0, 0], j=[1, 2],
                              k=[2, 3], color="#EEF1E6", hoverinfo="skip", lighting=dict(ambient=1, diffuse=0))])
    # The base of the tower is at the origin, so the building stands right next to it
    fig.add_traces(_unstretch(_box((-7.5, -3, -1.7), (-0.5, 3, 7), "#B9BDC4") + _box((-5.2, -1.2, 7), (-2.8, 1.2, 12), "#9BA1AB")
                              + _box((-7, -2.6, 12), (-1, 2.6, 15), "#7F8793"), 0))
    if longAxes:
        traces, labels = _longAxes(identityTransform(), "tower", "#333333", (68, 26, 26))
    else:
        traces = _airAxes(identityTransform(), "#333333", 21)
        labels = _frameLabels(identityTransform(), "t", "#333333", 21)
    fig.add_traces(traces)
    _addLabels(fig, labels)
    return fig, ax


def _longAxes(frame, name, color, lengths, numbers=True):
    """
    Purpose:  Make long axes with tick marks every 5 meters, the way we did in Section 1.
    Inputs:   frame   - the frame, as a 4x4 transform
              name    - "tower" or "plane"
              color   - the color of the axes
              lengths - how long the x, y, and z axes are, as three numbers
              numbers - True to write a number every 10 meters
    Returns:  (traces, labels)
    How:      The tick marks on the two axes on the ground are each parallel to the other
              one. The ones on the axis that points up are parallel to the axis that
              points left or right.
    """
    short, ground = _GROUND[name]
    g1, g2 = ("xyz".index(letter) for letter in ground)
    up = 3 - g1 - g2
    sideways = max((g1, g2), key=lambda i: abs(np.array(frame, dtype=float)[0, i]))
    traces = _airAxes(frame, color, lengths)
    labels = _frameLabels(frame, short, color, lengths, labelOffset=1.06)
    points = []
    for axis, along in ((g1, g2), (g2, g1), (up, sideways)):
        size = 0.8 if along == sideways else 0.9    # ticks that point into the screen look shorter
        for n in range(5, int(lengths[axis]) - 3, 5):
            ends = np.zeros((2, 3))
            ends[:, axis], ends[:, along] = n, (-size, size)
            points += [list(p) for p in zip(*_placed(frame, ends))] + [[None] * 3]
            if numbers and n % 10 == 0:
                x, y, z = (np.array(frame, dtype=float) @ makePoint(*[n * (i == axis) for i in range(3)])).ravel()[:3]
                shift = dict(yshift=-13) if axis == sideways else dict(xshift=-15, yshift=3)
                labels.append(dict(x=x, y=y, z=z, text=str(n), showarrow=False, font=dict(color=color, size=12), **shift))
    x, y, z = zip(*points)
    traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip", line=dict(color=color, width=3)))
    return traces, labels


def _plotTraces(frame, name, point, color, ticks=True, dash="solid", beside=(-1.6, 3, 2),
                arrowColor=_ARROWS):
    """
    Purpose:  Plot a point the way we did in Section 1: first its projection on the
              groundplane, then a line from there to the point.
    Inputs:   frame  - the frame the point is measured in, as a 4x4 transform
              name   - "tower" or "plane"
              point  - the point, in that frame's coordinates
              color  - the color of the lines
              ticks  - True to put a tick mark every 5 meters on the line to the point
              dash   - "solid", or "dot" for dotted lines like the ones in Figure 2.2
              beside - how far to put the arrows from the lines they measure: how far into
                       the screen for the left or right distance, how far to the right
                       for the one that goes into the screen, and how far to the right for
                       the one that goes up. Different numbers keep arrows from overlapping.
              arrowColor - the color of the arrows and their numbers
    Returns:  (traces, labels). There are always three traces: the lines on the
              groundplane, the line to the point with its tick marks, and the arrows
              that show the distances.
    How:      This is the same recipe as showPointOnAxes. Each distance gets an arrow
              next to it, like <--- 50 --->. We skip any distance that is 0.
    """
    short, ground = _GROUND[name]
    g1, g2 = ("xyz".index(letter) for letter in ground)
    up = 3 - g1 - g2
    sideways = max((g1, g2), key=lambda i: abs(np.array(frame, dtype=float)[0, i]))

    def spot(**moves):
        """The spot you get to by moving along the named axes, as in spot(x=2, y=3)."""
        return (np.array(frame, dtype=float) @ makePoint(*[moves.get(letter, 0) for letter in "xyz"])).ravel()[:3]

    a, b, c = "xyz"[g1], "xyz"[g2], "xyz"[up]
    v = dict(zip("xyz", [float(value) for value in point]))
    footOne, footTwo, corner, end = spot(**{a: v[a]}), spot(**{b: v[b]}), spot(**{a: v[a], b: v[b]}), spot(**v)
    path = [footOne, corner, footTwo]
    climb = [corner, end]
    if ticks:
        for n in range(5, int(abs(v[c])) + 1, 5):
            tick = [dict(v), dict(v)]
            for t, size in zip(tick, (-0.8, 0.8)):
                t[c] = math.copysign(n, v[c])
                t["xyz"[sideways]] += size
            climb += [[None] * 3, spot(**tick[0]), spot(**tick[1])]
    traces = []
    for points, width in ((path, 6), (climb, 6)):
        x, y, z = zip(*points)
        traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip",
                                   line=dict(color=color, width=width, dash=dash)))
    # An arrow and a number for each distance, as in <--- 50 --->
    arrows, words = [], []
    origin = spot()
    depth = b if g1 == sideways else a              # the groundplane axis that goes into the screen
    flat = "xyz"[sideways]
    intoScreen, toTheRight = np.array([0, 1, 0]), np.array([1, 0, 0])
    for letter, start, stop, move, across in (
            (flat, spot(**{depth: v[depth]}), corner, beside[0] * intoScreen, intoScreen / _WIDE),
            (depth, origin, spot(**{depth: v[depth]}), beside[1] * toTheRight, toTheRight),
            (c, corner, end, beside[2] * toTheRight, toTheRight)):
        pieces = _distanceArrow(start + move, stop + move, across)
        if pieces:
            arrows += pieces
            x, y, z = (start + stop) / 2 + move
            # Arrows that go into the screen are short, so put the number next to them
            shift = dict(xshift=13 if beside[1] > 0 else -13) if letter == depth else {}
            words.append(dict(x=x, y=y, z=z, showarrow=False, bgcolor="rgba(255,255,255,0.9)", borderpad=1, **shift,
                              text=f"<b>{round(v[letter], 1) + 0:g}</b>",
                              font=dict(color=arrowColor, size=15)))
    x, y, z = zip(*(arrows or [[None] * 3]))
    traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip", line=dict(color=arrowColor, width=3)))
    return traces, words


def _format(point):
    """
    Purpose:  Write a point as text, such as (50, 5, 0).
    Inputs:   point - a point from makePoint
    Returns:  A string, with whole numbers written without a decimal point
    How:      Round to one decimal place. Adding 0 turns -0 into 0.
    """
    return "(" + ", ".join(f"{round(float(v), 1) + 0:g}" for v in np.array(point, dtype=float).ravel()[:3]) + ")"


def _addPictureSlider(fig, pictures, hint, active=0, top=1, wordsAt=1):
    """
    Purpose:  Add a slider that switches between pictures.
    Inputs:   fig      - a figure that already has everything that stays still
              pictures - one (label, traces, labels, words) for each slider position.
                         traces is a list of plotly objects, and labels comes from
                         _frameLabels. Every picture needs the same number of each.
              hint     - red words above the slider that say what to do
              active   - which position to start at
              top      - how high up the 3-D picture goes, from 0 to 1
              wordsAt  - how high up the words start, from 0 to 1
    Returns:  The same figure, with the slider added
    How:      See "HOW THE SLIDERS WORK" above.
    """
    def note(words):
        """Make the words and the red hint for one picture."""
        notes = _note(words, hint=hint)
        notes[0]["y"] = wordsAt
        return notes

    still = [a.to_plotly_json() for a in fig.layout.scene.annotations]
    first = len(fig.data)
    fig.add_traces(pictures[active][1])
    moving = list(range(first, len(fig.data)))
    steps = [dict(label=label, method="update",
                  args=[{key: [getattr(t, key) for t in traces] for key in ("x", "y", "z")},
                        {"annotations": note(words), "scene.annotations": still + labels}, moving])
             for label, traces, labels, words in pictures]
    fig.layout.scene.annotations = still + pictures[active][2]
    fig.layout.scene.domain.y = [0.08, top]
    fig.update_layout(annotations=note(pictures[active][3]), margin=dict(l=0, r=0, t=10, b=0),
                      sliders=[dict(active=active, x=0.05, len=0.9, pad=dict(t=10, b=10), steps=steps,
                                    currentvalue=dict(visible=False), font=dict(size=16))])
    return fig


def showTakeoff(height=530):
    """
    Purpose:  Show that the nose of the plane is always at (0, 0, 0) in plane
              coordinates, but that its location in tower coordinates changes.
    Inputs:   height - the height of the picture in pixels
    Returns:  A figure with a slider
    How:      The plane goes from (50, 5, 0) to (30, 15, 10) in 10 small moves, tilting
              its nose up as it climbs. For each one we work out the plane frame, F.
              F converts plane coordinates to tower coordinates, and its inverse
              converts tower coordinates to plane coordinates. The dotted lines show
              where the nose is in tower coordinates, as in Figure 2.2.
    """
    fig, ax = _airport(height)
    pictures = []
    moves = 10
    for n in range(moves + 1):
        part = n / moves
        climb = max(0, (part - 0.2) / 0.8)              # stay on the ground for the first 2 moves
        location = doTrans(50 - 20 * part, 5 + 10 * part, 10 * climb)
        F = location @ makeTransform(*_PARKED[:3], (0, 0, 0)) @ degreesRotY(20 * min(1, 2 * climb))
        nose, base = F @ makePoint(0, 0, 0), np.linalg.inv(F) @ makePoint(0, 0, 0)
        lines, distances = _plotTraces(identityTransform(), "tower", nose.ravel()[:3], two, ticks=False, dash="dot")
        # Every picture needs the same number of labels, so add blank ones if we have to
        distances += [dict(x=0, y=0, z=0, text="", showarrow=False)] * (3 - len(distances))
        words = (f"<b>The nose of the plane</b> is at {_format(np.linalg.inv(F) @ nose)} in plane coordinates<br>"
                 f"and at <b>{_format(nose)}</b> in tower coordinates.<br>"
                 "<b>The base of the tower</b> is at (0, 0, 0) in tower coordinates<br>"
                 f"and at <b>{_format(base)}</b> in plane coordinates.")
        label = {0: "Figure 2.1", moves: "Figure 2.2"}.get(n, "")
        pictures.append((label, _unstretch(_planeTraces(F), F[1, 3]) + _airAxes(F, one, _PLANE_AXES) + lines,
                         _frameLabels(F, "p", one, _PLANE_AXES, labelOffset=1.14) + distances, words))
    return _addPictureSlider(fig, pictures, "Drag the slider to make the plane take off", top=0.86)


def showSamePoint(point=(25, 20, 8), height=510):
    """
    Purpose:  Show that converting a point doesn't move it. We just plot the same place
              using a different origin and different axes.
    Inputs:   point  - the location of the bird, in tower coordinates
              height - the height of the picture in pixels
    Returns:  A figure with a button for each coordinate frame
    How:      Plot the bird the way we did in Section 1, once for each frame: draw lines
              on the groundplane, then a line up to the bird with tick marks. The buttons
              choose which one you can see. The bird is always there.
    """
    fig, ax = _airport(height, longAxes=False)
    # Take the tower's short axes back off, because each button draws its own axes
    fig.data, fig.layout.scene.annotations = fig.data[:-2], []
    F, W = makeTransform(*_PARKED), identityTransform()
    fig.add_traces(_unstretch(_planeTraces(F), F[1, 3]))
    bird = makePoint(*point)
    x, y, z = bird.ravel()[:3]
    fig.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], mode="markers", hoverinfo="skip",
                               marker=dict(size=9, color=two)))
    birdLabel = dict(x=x, y=y, z=z, text="<b>bird</b>", showarrow=False, yshift=18, font=dict(color=two, size=16))
    always, groups = len(fig.data), []
    for name in ("tower", "plane"):
        frame = W if name == "tower" else F
        if name == "tower":
            traces, labels = _longAxes(W, "tower", "#333333", (68, 26, 26))
            traces += _airAxes(F, one, _PLANE_AXES)
            labels += _frameLabels(F, "p", one, _PLANE_AXES, labelOffset=1.14)
        else:
            traces, labels = _longAxes(F, "plane", one, (26, 21, 38))
            traces += _airAxes(W, "#333333", 12)
            labels += _frameLabels(W, "t", "#333333", 12)
        there = np.linalg.inv(frame) @ bird
        lines, distances = _plotTraces(frame, name, there.ravel()[:3], two,
                                      beside=(-1.6, 3 if name == "tower" else -3, 2))
        words = f"The bird is at <b>{_format(there)}</b> in <b>{name} coordinates</b>. Each tick mark is 5 meters."
        groups.append((name, traces + lines, labels + distances + [birdLabel], words))
    buttons = []
    for n, (name, traces, labels, words) in enumerate(groups):
        fig.add_traces(traces)
        visible = [True] * always
        for m, group in enumerate(groups):
            visible += [m == n] * len(group[1])
        notes = _note(words, hint="Click each button, and watch the bird")
        notes[0]["y"] = 0.88
        buttons.append(dict(label=f"Use {name} coordinates", method="update",
                            args=[{"visible": visible}, {"scene.annotations": labels, "annotations": notes}]))
    for trace, seen in zip(fig.data, buttons[0]["args"][0]["visible"]):
        trace.visible = seen
    fig.layout.scene.annotations = groups[0][2]
    fig.layout.scene.domain.y = [0.06, 0.88]
    fig.update_layout(annotations=buttons[0]["args"][1]["annotations"], updatemenus=[dict(
        type="buttons", direction="right", x=0.02, y=1, xanchor="left", yanchor="top", showactive=True,
        font=dict(size=16), buttons=buttons)])
    return fig


# The arm: where the joint is, how long the second part of the arm is, and where the
# widget is, all in world coordinates or units
_JOINT_X, _GRIPPER_X, _WIDGET = 9, 9, (17, -4, 0)


def _outline(frame, corners, color, edge="#7C8794"):
    """
    Purpose:  Make a flat shape with an outline, like the parts of the arm in Figure 2.3.
    Inputs:   frame   - the frame that the corners are measured in, as a 4x4 transform
              corners - a list of (x, y) corners, in order around the shape
              color   - the color inside
              edge    - the color of the outline
    Returns:  A list of two plotly objects: the inside and the outline
    How:      Put the shape a little behind the axes, so that it doesn't hide them. Fill it
              with triangles that all share the middle of the shape.
    """
    middle = np.mean(corners, axis=0)
    x, y, z = _placed(frame, [(*middle, -0.5)] + [(*c, -0.5) for c in corners])
    n = len(corners)
    inside = go.Mesh3d(x=x, y=y, z=z, i=[0] * n, j=list(range(1, n + 1)), k=[1 + (m + 1) % n for m in range(n)],
                       color=color, hoverinfo="skip", lighting=dict(ambient=1, diffuse=0))
    x, y, z = _placed(frame, [(*c, -0.45) for c in list(corners) + [corners[0]]])
    return [inside, go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip", line=dict(color=edge, width=4))]


def showArm(start=30, height=500):
    """
    Purpose:  Turn the joint of a simple robot arm, and see which coordinates of the
              widget change.
    Inputs:   start  - the angle of the joint to start with. Use a multiple of 15.
              height - the height of the picture in pixels
    Returns:  A figure with a slider
    How:      World coordinates have x to the right, y up, and z out of the screen. We
              find each frame relative to the world, and use its inverse to convert the
              widget from world coordinates to that frame:
                  joint:    Trans(9, 0, 0), then Rot z(angle)
                  gripper:  the joint frame, then Trans(9, 0, 0)
              The camera is bolted down, so its frame never changes.
    """
    # Our pictures have x out, y right, and z up, so turn the whole world to match the drawing
    view = frameFromWords(x="right", y="up", z="out")
    widget = makePoint(*_WIDGET)
    tilt = math.radians(35)
    camera = makeTransform((math.sin(tilt), math.cos(tilt), 0), (0, 0, 1), (math.cos(tilt), -math.sin(tilt), 0),
                           (-3, 8, 0))
    fig, ax = createNewBlank3DFigure(xLim=(-7, 7), yLim=(-7, 23), zLim=(-9, 15), height=height)
    ratio = fig.layout.scene.aspectratio
    fig.update_layout(scene_aspectratio=dict(x=ratio.x * 1.2, y=ratio.y * 1.2, z=ratio.z * 1.2))
    fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
    fig.layout.scene.camera.eye = dict(x=2.2, y=0.5, z=0.55)
    fig.layout.scene.camera.center = dict(x=0, y=0, z=0)

    light, wide = "#D9DEE4", 1.25                       # the arm's color, and half of its width
    circle = [(2 * math.cos(t), 2 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 30, endpoint=False)]
    # The first part of the arm never moves. It stops at the edge of the joint's circle.
    edge = math.sqrt(4 - wide ** 2)
    fig.add_traces(_outline(view, [(0, -wide), (_JOINT_X - edge, -wide), (_JOINT_X - edge, wide), (0, wide)], light))
    fig.add_traces(_outline(view @ doTrans(_JOINT_X, 0, 0), circle, light))
    draw3DFrame(ax, view, labelExtra="-w", colorChoice="#333333", axisLength=4, blobSize=30)
    draw3DFrame(ax, view @ camera, labelExtra="-c", colorChoice=five, axisLength=3.5, blobSize=30)
    x, y, z = (view @ widget).ravel()[:3]
    fig.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], mode="markers", hoverinfo="skip",
                               marker=dict(size=11, color=two, symbol="square")))
    words3D = [("widget", widget, two, 0, -22), ("camera", camera @ makePoint(0, 0, 0), five, -42, 8)]
    for text, where, color, right, up in words3D:
        x, y, z = (view @ where).ravel()[:3]
        _addLabels(fig, [dict(x=x, y=y, z=z, text=f"<b>{text}</b>", showarrow=False, xshift=right, yshift=up,
                              font=dict(color=color, size=15))])
    pictures = []
    angles = list(range(-45, 91, 15))
    for angle in angles:
        joint = doTrans(_JOINT_X, 0, 0) @ degreesRotZ(angle)
        gripper = joint @ doTrans(_GRIPPER_X, 0, 0)
        # The second part of the arm, and then the gripper, which is shaped like a square bracket
        traces = _outline(view @ joint, [(edge, -wide), (_GRIPPER_X - 0.5, -wide), (_GRIPPER_X - 0.5, wide),
                                         (edge, wide)], light)
        for corners in ([(-0.5, -2.2), (0.3, -2.2), (0.3, 2.2), (-0.5, 2.2)], [(0.3, 1.3), (1.9, 1.3), (1.9, 2.2), (0.3, 2.2)],
                        [(0.3, -2.2), (1.9, -2.2), (1.9, -1.3), (0.3, -1.3)]):
            traces += _outline(view @ gripper, corners, "#B4BCC6")
        traces += _frameTraces(view @ joint, one, 3.5) + _frameTraces(view @ gripper, six, 3.5)
        labels = _frameLabels(view @ joint, "j", one, 3.5) + _frameLabels(view @ gripper, "g", six, 3.5)
        words = "<b>The widget's location</b>" + "".join(
            f"<br>in {name} coordinates: {_format(np.linalg.inv(frame) @ widget)}"
            for name, frame in (("world", identityTransform()), ("camera", camera), ("joint", joint),
                                ("gripper", gripper)))
        pictures.append((f"{angle}°", traces, labels, words))
    return _addPictureSlider(fig, pictures, "Drag the slider to turn the joint", angles.index(start),
                             wordsAt=0.36)


# ============================ Practice checkers ============================

def _say(message):
    """
    Purpose:  Print a message to the student in big, bold, colored letters.
    Inputs:   message - what to say
    Returns:  Nothing
    How:      Work out the color from the words: red if something is incorrect, blue if
              it's correct, and purple if the student still has something to do. Not
              everyone can tell those colors apart, so add an X or a check mark too. In a
              notebook we can use HTML to get the color. Anywhere else, just print it.
    """
    low = message.lower()
    color, mark = ((two, "✗ ") if "incorrect" in low else (one, "✓ ") if "correct" in low or "yay" in low
                   else ("#AA3377", ""))
    message = mark + message
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        inNotebook = get_ipython() is not None
    except ImportError:
        inNotebook = False
    if inNotebook:
        safe = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        display(HTML(f'<div style="color:{color}; background:white; font:bold 17px/1.5 sans-serif; '
                     f'padding:1px 6px">{safe}</div>'))
    else:
        print(message)


# For the airport practice: a name, the frame the question uses, and the location in that
# frame's coordinates
_AIRPORT_THINGS = {"truck": ("fuel truck", "tower", (30, 5, 0)), "drone": ("drone", "tower", (35, 15, 20)),
                   "tail": ("tail of the plane", "plane", (0, 0, -20)), "mechanic": ("mechanic", "plane", (0, 8, 12))}


def checkLocation(thing, answer):
    """
    Purpose:  Check your answer about where something at the airport is, and plot it.
    Inputs:   thing  - "truck", "drone", "tail", or "mechanic"
              answer - the location in the other coordinate frame, as three numbers in
                       parentheses. Use "?" for any you haven't answered yet.
    Returns:  A figure. Dotted lines show the location from the question. If you've
              answered, solid lines show your answer: blue with a check mark if it's right,
              and red with an X if it isn't. It also prints a message.
    How:      F converts plane coordinates to tower coordinates, and its inverse converts
              tower coordinates to plane coordinates. We use the right one to find the
              correct answer, and then compare one number at a time.
    Example:  checkLocation("truck", (1, 2, 3)).show()
    """
    if thing not in _AIRPORT_THINGS:
        raise ValueError("Choose one of these: " + ", ".join(_AIRPORT_THINGS))
    name, given, location = _AIRPORT_THINGS[thing]
    F, W = makeTransform(*_PARKED), identityTransform()
    frames = {"tower": W, "plane": F}
    asked = "plane" if given == "tower" else "tower"
    where = (frames[given] @ makePoint(*location)).ravel()[:3]          # in tower coordinates
    correct = (np.linalg.inv(frames[asked]) @ makePoint(*where)).ravel()[:3]
    mine = None
    try:
        mine = [float(v) for v in answer]
    except (TypeError, ValueError):
        pass                                    # at least one of them isn't a number yet
    if mine is None or len(mine) != 3:
        mine = None
        _say('Replace each "?" with a number, and then run this cell again.')
    else:
        wrong = [f"{letter}{_GROUND[asked][0]}" for letter, m, right in zip("xyz", mine, correct)
                 if abs(m - right) > 0.001]
        if wrong:
            _say(f"This is incorrect. The red lines show where your answer is. Take another look at: {', '.join(wrong)}")
        else:
            _say(f"Yay! That's correct. The {name} is at {_format(correct)} in {asked} coordinates.")
    spot = None if mine is None else (frames[asked] @ makePoint(*mine)).ravel()[:3]
    if spot is not None and abs(spot).max() > 100:
        _say("Your answer is too far away to fit in the picture.")
        spot = None

    fig, ax = _airport(470, include=[] if spot is None else [spot])
    fig.add_traces(_unstretch(_planeTraces(F), F[1, 3]) + _airAxes(F, one, _PLANE_AXES))
    labels = _frameLabels(F, "p", one, _PLANE_AXES, labelOffset=1.14)
    gray = "#666666"
    # Dotted lines to the plane's nose, to remind us where it is
    lines, distances = _plotTraces(W, "tower", _PARKED[3], gray, ticks=False, dash="dot")
    fig.add_traces(lines)
    labels += distances
    # The thing we're asking about. The truck and the drone have their own coordinate frames.
    there = doTrans(*where)
    color = {"truck": six}.get(thing, five)
    if thing in ("truck", "drone"):
        fig.add_traces(_unstretch(_truckTraces(there) if thing == "truck" else _droneTraces(there), where[1]))
        fig.add_traces(_airAxes(there, color, (8, 5, 8), _HEAD * 0.75))
        labels += _frameLabels(there, {"truck": "f", "drone": "d"}[thing], color, (8, 5, 8), labelOffset=1.25)
    else:
        if thing == "mechanic":
            fig.add_traces(_unstretch(_mechanicTraces(where), where[1]))
        x, y, z = where
        fig.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], mode="markers", hoverinfo="skip",
                                   marker=dict(size=7, color=color)))
    lines, distances = _plotTraces(frames[given], given, location, color, ticks=False, dash="dot",
                                    beside=(4.5 if thing == "tail" else 1.8, 7 if given == "tower" else -3, 2))
    fig.add_traces(lines)
    labels += distances
    if spot is not None:
        good = not wrong
        shade = one if good else two
        lines, distances = _plotTraces(frames[asked], asked, mine, shade, arrowColor=shade,
                                        beside=(-1.6 if thing == "drone" else -3.4, 7 if asked == "tower" else -3, -2))
        x, y, z = spot
        fig.add_traces(lines + [go.Scatter3d(x=[x], y=[y], z=[z], mode="markers", hoverinfo="skip",
                                             marker=dict(size=9 if good else 7, color=shade, symbol="circle" if good else "x"))])
        labels += distances + [dict(x=x, y=y, z=z, text=f"<b>your answer {'✓' if good else '✗'}</b>", showarrow=False, yshift=20,
                                    bgcolor="rgba(255,255,255,0.8)", font=dict(color=shade, size=15))]
    _addLabels(fig, labels)
    words = (f"The nose of the plane is at <b>{_format(_PARKED[3])}</b> in tower coordinates.<br>"
             f"The {name} is at <b>{_format(location)}</b> in {given} coordinates.<br>"
             "Each tick mark is 5 meters.")
    fig.layout.scene.domain.y = [0, 0.9]
    fig.update_layout(annotations=_note(words))
    return fig


def checkWidget(world, camera, joint, gripper):
    """
    Purpose:  Check your answers about which of the widget's coordinates change when
              the joint turns.
    Inputs:   world, camera, joint, gripper - "changes" or "stays the same" for each
              coordinate frame. Use "?" for one you haven't answered yet.
    Returns:  Nothing. It prints a message for each frame.
    How:      The widget doesn't move, so its coordinates only change in a frame that
              does move. The joint and gripper frames turn with the arm.
    Example:  checkWidget(world="changes", camera="?", joint="?", gripper="?")
    """
    right = 0
    for name, answer in (("world", world), ("camera", camera), ("joint", joint), ("gripper", gripper)):
        moves = name in ("joint", "gripper")
        if answer == "?":
            _say(f'{name} coordinates: replace the "?" with your answer, and then run this cell again.')
        elif answer not in ("changes", "stays the same"):
            _say(f'{name} coordinates: "{answer}" isn\'t one of the choices. Use "changes" or "stays the same".')
        elif (answer == "changes") == moves:
            right += 1
            _say(f"{name} coordinates: correct.")
        else:
            _say(f"{name} coordinates: this is incorrect. Does the {name} frame move when the joint turns?")
    if right == 4:
        _say("Yay! You got them all. The widget's coordinates only change in the frames that move.")


def _handedness(x, y, z):
    """
    Purpose:  Work out whether a frame is right-handed or left-handed.
    Inputs:   x, y, z - which way each axis points, in words
    Returns:  "right-handed", "left-handed", or "not perpendicular"
    How:      The cross product of x and y always follows the right-hand rule. So
              the frame is right-handed if x cross y points the same way as z.
              Before that, we use dot products to check that the axes are
              perpendicular. For our directions, the dot product is 0 if they are.
    """
    frame = frameFromWords(x, y, z)
    xWay, yWay, zWay = (frame[:3, i] for i in range(3))
    if xWay @ yWay or yWay @ zWay or xWay @ zWay:
        return "not perpendicular"
    return "right-handed" if np.array_equal(np.cross(xWay, yWay), zWay) else "left-handed"


def _drawWords(**axes):
    """
    Purpose:  Draw the axes whose directions we know.
    Inputs:   axes - the direction of each axis in words, such as x="up". An axis that
                     is "?" isn't drawn.
    Returns:  A figure
    How:      Draw a whole frame, but give the unknown axes a length of zero and
              take away their labels.
    """
    fig, ax = createNewBlank3DFigure(xLim=(-1.3, 1.3), yLim=(-1.3, 1.3), zLim=(-1.3, 1.3), height=330)
    ways = [_DIRECTIONS.get(axes[letter], (0, 0, 0)) for letter in "xyz"]
    draw3DFrame(ax, makeTransform(*ways, (0, 0, 0)))
    fig.layout.scene.annotations = [label for label, letter in zip(fig.layout.scene.annotations, "xyz")
                                    if axes[letter] in _DIRECTIONS]
    return fig


def checkRightHanded(x, y, z):
    """
    Purpose:  Check your answer to a right-hand rule question, and draw the frame.
    Inputs:   x, y, z - which way each axis points: "out", "into", "right", "left",
                        "up", or "down". Use "?" for one you haven't answered yet.
    Returns:  A figure. It also prints a message.
    How:      Let _handedness do the work, then print a message that fits.
    Example:  checkRightHanded(x="left", y="out", z="up").show()
    """
    if "?" in (x, y, z):
        _say('Replace the "?" with your answer, and then run this cell again.')
    else:
        result = _handedness(x, y, z)
        if result == "right-handed":
            _say("Yay! That's correct. This is a right-handed coordinate frame.")
        elif result == "left-handed":
            _say("This is incorrect - it's a left-handed coordinate frame, not a right-handed one.")
        else:
            _say("This is incorrect - the three axes aren't all perpendicular to each other.")
    return _drawWords(x=x, y=y, z=z)


def checkHandedness(answer, x, y, z):
    """
    Purpose:  Check your answer to "is this frame right-handed or left-handed?"
    Inputs:   answer  - "right-handed" or "left-handed" ("?" if you haven't answered)
              x, y, z - which way each axis points, in words
    Returns:  A figure. It also prints a message.
    Example:  checkHandedness("right-handed", x="left", y="out", z="up").show()
    """
    result = _handedness(x, y, z)
    if answer == "?":
        _say('Replace the "?" with "right-handed" or "left-handed", and then run this cell again.')
    elif answer == result:
        _say(f"Yay! That's correct. This is a {result} coordinate frame.")
    else:
        _say("This is incorrect. Try it again with your right hand.")
    return _drawWords(x=x, y=y, z=z)


# The answers for the drawings in the first practice section: which way x, y, and z point
_DRAWINGS = {"A": ("left", "up", "into"), "B": ("down", "right", "out"), "C": ("into", "up", "right"),
             "D": ("left", "down", "out"), "E": ("into", "down", "left"), "F": ("down", "out", "left")}


def checkDrawing(drawing, x, y, z):
    """
    Purpose:  Check your answers about which way the axes point in one of the
              practice drawings.
    Inputs:   drawing - the letter of the drawing, "A" to "F"
              x, y, z - which way each axis points: "out", "into", "right", "left",
                        "up", or "down". Use "?" for one you haven't answered yet.
    Returns:  Nothing. It prints a message for each axis.
    Example:  checkDrawing("A", x="right", y="up", z="out")
    """
    if drawing not in _DRAWINGS:
        _say("Choose one of these drawings: " + ", ".join(_DRAWINGS))
        return
    right = 0
    for letter, answer, correct in zip("xyz", (x, y, z), _DRAWINGS[drawing]):
        if answer == "?":
            _say(f'{letter}: replace the "?" with your answer, and then run this cell again.')
        elif answer not in _DIRECTIONS:
            _say(f'{letter}: "{answer}" isn\'t one of the choices. Use one of these: ' + ", ".join(_DIRECTIONS))
        elif answer == correct:
            right += 1
            _say(f'{letter}: "{answer}" is correct.')
        else:
            _say(f'{letter}: "{answer}" is incorrect. Look at the drawing again.')
    if right == 3:
        _say(f"Yay! You got all of drawing {drawing} right. Now try another one.")


# What to say about each of the four drawings in the tick mark practice
_TICK_DRAWINGS = {
    1: "This is incorrect. These tick marks were drawn at right angles to each line on the screen. "
       "The x tick marks aren't parallel to any of the axes, and the y tick marks should be parallel to x.",
    2: "Yay! That's correct. The x tick marks are parallel to y, the y tick marks are parallel to x, "
       "and the z tick marks are parallel to y.",
    3: "This is incorrect. The x and y tick marks are both parallel to z, so they stick up out of the ground. "
       "They should lie flat on it.",
    4: "This is incorrect, but it's close! The x and z tick marks are right. The y tick marks are parallel to z, "
       "so they stick up out of the ground. They should be parallel to x."}


def checkTickDrawing(number):
    """
    Purpose:  Check your answer to "which drawing has the right tick marks?"
    Inputs:   number - the number of the drawing, 1 to 4
    Returns:  Nothing. It prints a message.
    Example:  checkTickDrawing(1)
    """
    number = str(number).strip()                # so that 2 and "2" both work
    if number in ("1", "2", "3", "4"):
        _say(_TICK_DRAWINGS[int(number)])
    else:
        _say(f"There is no drawing {number}. Change my_drawing to 1, 2, 3, or 4, and then run this cell again.")


# Where each direction goes in a flat drawing, as in the drawings in Section 1
_FLAT = {"up": (0, 1), "down": (0, -1), "right": (1, 0), "left": (-1, 0), "out": (-0.78, -0.62), "into": (0.78, 0.62)}


def _flatDrawing(words, title, height=380):
    """
    Purpose:  Make a flat drawing of three axes that looks just like the ones in Practice 1.
              You can't turn it.
    Inputs:   words  - a dictionary that says which way each axis points, such as
                       {"x": "left", "y": "up", "z": "into"}
              title  - words for the top left
              height - the height and width of the picture in pixels
    Returns:  A figure
    How:      A 3-D picture can't match those drawings exactly. In a real 3-D view, if one
              axis goes straight across and another goes straight up, then the third one
              points right at you, and all you see is a dot. So this is a 2-D picture, and
              we draw that axis on a diagonal.
    """
    fig = go.Figure()
    for axis, word in words.items():
        across, up = _FLAT[word]
        fig.add_annotation(x=across, y=up, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowsize=1.3, arrowwidth=2.5, arrowcolor="black")
        fig.add_annotation(x=across * 1.2, y=up * 1.2, xref="x", yref="y", text=f"<b>{axis}</b>", showarrow=False,
                           font=dict(size=22, color="black"))
    fig.add_annotation(x=0, y=1, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       text=f"<b>{title}</b>", font=dict(size=22, color=one))
    # fixedrange and dragmode turn off zooming and dragging
    fig.update_xaxes(range=[-1.5, 1.5], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-1.5, 1.5], visible=False, fixedrange=True)
    fig.update_layout(width=height, height=height, margin=dict(l=5, r=5, t=5, b=5), plot_bgcolor="white",
                      paper_bgcolor="white", showlegend=False, dragmode=False)
    return fig


def checkTicks(drawing, x, y, z):
    """
    Purpose:  Check your answers about the direction of the tick marks, and draw them.
    Inputs:   drawing - the letter of one of the drawings from Practice 1, "A" to "F"
              x       - which axis the tick marks on the x axis are parallel to: "x",
                        "y", or "z" ("?" if you haven't answered yet)
              y, z    - the same thing for the tick marks on the y and z axes
    Returns:  A figure with your tick marks. The right ones are thick and blue, and
              the wrong ones are thin and red. Each axis also gets a check mark or an X,
              and a message.
    How:      Find the axis that points up or down, and the one that points left or
              right. Tick marks on the up/down axis should be parallel to the
              left/right axis. The other two axes are on the ground, and the tick
              marks on each one should be parallel to the other one.
    Example:  checkTicks("A", x="y", y="z", z="x").show()
    """
    if drawing not in _DRAWINGS:
        raise ValueError("Choose one of these drawings: " + ", ".join(_DRAWINGS))
    words = dict(zip("xyz", _DRAWINGS[drawing]))
    vertical = next(a for a in "xyz" if words[a] in ("up", "down"))
    sideways = next(a for a in "xyz" if words[a] in ("left", "right"))
    depth = next(a for a in "xyz" if a not in (vertical, sideways))
    correct = {vertical: sideways, sideways: depth, depth: sideways}
    fig = _flatDrawing(words, f"Drawing {drawing}")
    right = 0
    for axis, answer in (("x", x), ("y", y), ("z", z)):
        if answer == "?":
            _say(f'{axis} axis: replace the "?" with your answer, and then run this cell again.')
            continue
        if answer not in ("x", "y", "z"):
            _say(f'{axis} axis: "{answer}" isn\'t one of the choices. Use "x", "y", or "z".')
            continue
        if answer == correct[axis]:
            right += 1
            _say(f"{axis} axis: correct. Its tick marks are parallel to {answer}.")
        elif answer == axis:
            _say(f"{axis} axis: this is incorrect. Tick marks that are parallel to {axis} would lie right on "
                  f"top of the {axis} axis!")
        elif axis == vertical:
            _say(f"{axis} axis: this is incorrect. The {axis} axis points {words[axis]}, so its tick marks should "
                  "be parallel to the axis that points left or right.")
        else:
            _say(f"{axis} axis: this is incorrect. The {axis} axis is on the ground, so its tick marks should be "
                  "parallel to the other axis on the ground.")
        # Five tick marks along this axis, each one parallel to the axis in the answer
        px, py = [], []
        for n in range(1, 6):
            middle = [0.15 * n * v for v in _FLAT[words[axis]]]
            for end in (-0.07, 0.07):
                px.append(middle[0] + end * _FLAT[words[answer]][0])
                py.append(middle[1] + end * _FLAT[words[answer]][1])
            px.append(None)
            py.append(None)
        good = answer == correct[axis]
        fig.add_trace(go.Scatter(x=px, y=py, mode="lines", hoverinfo="skip",
                                 line=dict(color=one if good else two, width=5 if good else 2)))
        for label in fig.layout.annotations:            # add a mark to the letter at the end of this axis
            if label.text == f"<b>{axis}</b>":
                label.update(text=f"<b>{axis} {'✓' if good else '✗'}</b>", font_color=one if good else two)
    if right == 3:
        _say(f"Yay! You got all of the tick marks right for drawing {drawing}. Now try another one.")
    return fig


def showAttempt(attempt, target, targetName="t"):
    """
    Purpose:  Check your answer to a "find the transform" question.
    Inputs:   attempt    - your answer, as a 4x4 transform
              target     - the frame you're trying to reach, as a 4x4 transform
              targetName - the subscript for the target's axes
    Returns:  A figure. It also prints which parts don't match yet.
    How:      Draw your frame in blue, the target in dashed orange, and the starting
              frame in gray. Then compare the matrices one column at a time, since
              the columns are the x axis, y axis, z axis, and origin.
    Example:  showAttempt(degreesRotX(90), target).show()
    """
    attempt, target = np.array(attempt, dtype=float), np.array(target, dtype=float)
    points = np.vstack([attempt[:3, 3], target[:3, 3], [0, 0, 0]])
    low, high = points.min(axis=0) - 1.7, points.max(axis=0) + 1.7
    fig, ax = createNewBlank3DFigure(xLim=(low[0], high[0]), yLim=(low[1], high[1]), zLim=(low[2], high[2]))
    draw3DFrame(ax, identityTransform(), colorChoice=seven, axisLength=0.6)
    draw3DFrame(ax, target, labelExtra=targetName, colorChoice=six, axisLength=1.25, dashed=True)
    draw3DFrame(ax, attempt, labelExtra="you", colorChoice=one, axisLength=0.85)
    parts = ["x axis", "y axis", "z axis", "origin"]
    wrong = [p for i, p in enumerate(parts) if not np.allclose(attempt[:3, i], target[:3, i], atol=1e-6)]
    if wrong:
        _say("This is incorrect - your frame isn't lined up yet. Look at your: " + ", ".join(wrong))
    else:
        _say("Yay! That's correct. Your frame lines up with the target.")
    return fig
