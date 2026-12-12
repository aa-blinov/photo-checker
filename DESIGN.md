---
name: photo-checker
description: The marks a rejected photograph carries, and the dark site that presents them (docs/index.html).
colors:
  landmark: "#FF0000"
  eye-line: "#00FF00"
  nose: "#00FFFF"
  centre-cross: "#FFFF00"
  frame: "#000000"
  ground: "#0A0A0C"
  panel: "#121218"
  panel-2: "#17171F"
  ink: "#F2F2F0"
  muted: "#B9B9C2"
  faint: "#8E8E99"
  line: "#26262E"
  terminal-ground: "#0D0D11"
  terminal-ink: "#D7D7DE"
  accent-red: "#FF5A5A"
  accent-green: "#34E07C"
  accent-cyan: "#2FD4EE"
  accent-yellow: "#F5C518"
typography:
  verdict:
    fontFamily: "not set by the code"
    fontSize: "not set by the code"
    indent: "2 spaces"
  site:
    fontFamily: "Archivo, system-ui, sans-serif"
    codeFamily: "ui-monospace, Cascadia Code, Consolas, monospace"
    monoFamily: "ui-monospace, Cascadia Code, Consolas, monospace"
    fontSize: "17px body"
rounded:
  landmark: "8px"
  nose: "10px"
  site: "14px"
spacing:
  cross-arm: "40px"
  eye-line-width: "3px"
  cross-width: "2px"
---

# Design system: photo-checker

## Overview

**Creative North Star: "The marked photograph"**

photo-checker has no interface of its own. There is no window, no page, no
menu and no type on a screen. What the product puts in front of a person is
a JSON object on stdout and, when a rule fails, one picture written into
`outputs/`.

That picture is the whole visual output, and the code draws it with a fixed
set of marks: five red dots with white outlines for the landmarks, a green
line between the eyes, a cyan ring around the nose, a white box around the
face, a yellow cross at the centre with the centering tolerance rectangle
around it, and a dark banner across the top carrying the failure code and
message. The photograph itself is the ground, letterboxed onto a dark
canvas when the frame proportions differ — never stretched.

Every decision in this document concerns one diagram. They are written down so
that a change to the marks is a deliberate change rather than a drift.

Key characteristics:

- One picture, drawn in one place, `DebugVisualizer.create_debug_image`.
- Four colours, one for each mark, and no colour for anything else.
- The geometry lives in the code: radius 8 for a landmark, radius 10 for the
  nose, a 3px eye line, a 2px cross with 40px arms.
- No type, no spacing scale and no radius ladder. The output is a
  photograph with marks on it.

## Colors

Four colours, one for each mark, and the black of the frame underneath.

### Primary

- **Landmark** (`#FF0000`): the five points of the face, drawn as filled
  ellipses of radius 8. The right eye, the left eye, the nose tip and the
  two corners of the mouth.
- **Eye line** (`#00FF00`): the segment between the two eye landmarks, 3px
  wide. It is the roll, drawn, so a tilted head is visible at a glance.
- **Nose** (`#00FFFF`): the third landmark, drawn as a filled ellipse of
  radius 10, so it reads over the red dot underneath it.
- **Centre cross** (`#FFFF00`): two strokes of 2px and 40px each, one
  horizontal and one vertical, at the centre of the frame. It is the target
  the nose is measured against.

### Neutral

- **Frame** (`#000000`): the 1000 by 1000 fallback picture when
  `faces/img/border_black.png` is missing, and the ground the photograph is
  composited onto. The reference frame in a full checkout is a black
  picture with a border, so the photograph sits inside it.

### Named rules

**The One Photograph Rule.** The photograph is the picture. Every mark is
drawn over it at half opacity, never over an opaque panel, so the person
looks at their own face and not at a diagram of it.

**The Shape Carries Meaning Rule.** The marks differ in shape as well as in
colour: a dot for a point, a line for a line, a cross for a target. Colour
is the second signal.

## Typography

**Display Font:** none
**Body Font:** none

The product sets no font and no size. The only typographic decision in the
code is the two-space indent of the result, `model_dump_json(indent=2)`. The
JSON goes to stdout and whatever renders it decides the rest.

The `text` field of a failure is a Russian sentence inside that JSON. It
carries no weight, no size and no language of its own; it inherits the
terminal's.

## Layout

One picture, drawn at the photograph's size (capped at 1600 px on the long
side). When `faces/img/border_black.png` exists, its size is the canvas and
the photograph is fitted inside it; otherwise the photograph is the canvas.

The photograph is fitted, not stretched: it keeps its aspect ratio and is
letterboxed onto the dark canvas, so a 1152 by 560 photograph stays 1152 by
560 with dark fields if the canvas is squarer. The landmarks are scaled by
the single fit factor, so they stay on top of the face they came from.

## Elevation & Depth

There is no depth in the product. The frame is a flat black ground, the
photograph sits on it at 50% opacity, and the marks are drawn on top at full
opacity.

The opacity is the only layering there is. It lets the border of the
reference frame show through the photograph, so the person can see where the
frame ends.

## Shapes

The marks are the shapes. Two ellipses and three lines:

| Mark | Shape | Size |
| --- | --- | --- |
| Landmark | filled ellipse | radius 8 |
| Nose | filled ellipse | radius 10 |
| Eye line | stroke | 3px |
| Centre cross | two strokes | 2px each, 40px arms |

Nothing has a corner and nothing is clipped. The frame is a rectangle
because a picture is a rectangle.

## Components

### The debug image

- **Shape:** the canvas rectangle, with the photograph fitted inside at its
  own aspect ratio.
- **Ground:** dark neutral, or the reference picture when it is in the checkout.
- **Photograph:** opaque, at full quality (JPEG 92). The marks must read
  against the face itself, not through a veil.
- **Marks:** the face box in white, the five landmarks with white outlines,
  the eye line, the nose ring, the centre cross, the centering tolerance
  rectangle in the cross colour, and a top banner with the failure code and
  message in a system font (degrading to the ASCII code alone when no
  Cyrillic font is found).
- **File:** a JPEG, written to `outputs/cn_<original name>` with the
  original extension. The result carries the path in `debug_image_path`.

### The result

- **Shape:** JSON, printed with `indent=2` and `exclude_unset=True`.
- **Fields:** `success`, then `code` and `text` when a rule failed, then
  `metadata` with the numbers, then `debug_image_path` when a picture was
  written.
- **Order:** the keys keep the order the model declares them in, so a reader
  of the raw output sees the verdict before the measurements.

### The site (`docs/index.html`, GitHub Pages)

- **Ground:** the frame black of the debug image, extended to a page: near-black
  `#0A0A0C` with hairline rules and panels one step lighter.
- **Accents:** the four mark colours, softened for screen text (red, green,
  cyan, yellow), reserved for the legend dots, codes and focus — never body copy.
- **Type:** Archivo (self-hosted variable font) for display and body; the
  system monospace stack only for commands, codes and measurements.
- **Evidence first:** the hero is the marked photograph itself beside the
  install command; a terminal demo plays the real verdict shapes next.

## Do's and Don'ts

### Do:

- **Do** keep the four marks in the four colours: red for the landmarks,
  green for the eye line, cyan for the nose and yellow for the cross.
- **Do** keep the geometry as it is: radius 8, radius 10, 3px, 2px, 40px.
- **Do** write the debug image as a JPEG into `outputs/`, with the `cn_`
  prefix and the original extension.

### Don't:

- **Don't** add a colour, a font or a shape to the debug image that does not
  name a measured thing: the box is the detected face, the rectangle is the
  centering tolerance, the banner is the verdict.
- **Don't** stretch the photograph to fit a canvas. Distortion moves the
  landmarks off the features they describe.
- **Don't** draw the photograph translucent over a frame. The face under
  the marks is the evidence; keep it legible.
- **Don't** rely on the colour alone. Red against green is the pair that a
  reader with deuteranopia tells apart least well, and the picture carries
  no legend.
