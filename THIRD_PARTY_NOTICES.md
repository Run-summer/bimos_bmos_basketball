# Third-Party Notices

The original code in this repository is released under the MIT License (see [LICENSE](LICENSE)).
Some parts are adapted from the third-party software listed below, which remains under its own licence notice.

## LaurieOnTracking

- Source: https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking
- Author of the code: Laurie Shaw
- License: MIT

Files in this repository that contain adapted material:

| File | Adapted from | What is adapted |
|---|---|---|
| `SportVU_ControlField.py` | `Metrica_PitchControl.py` | The structure of the player class and of the pitch control functions, and parts of the numerical integration. The code was modified and extended for basketball (PPCF/PBCF, passes and dribbles, player acceleration). |
| `SportVU_Viz.py` | `Metrica_Viz.py` | Some parameter names and docstring conventions of the plotting functions. |

The licence notice of LaurieOnTracking is reproduced in full:

```text
MIT License

Copyright (c) 2021 Friends-of-Tracking-Data-FoTD

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Data

The MIT License of this repository covers the code and the model files in `groundwork/` (`scoremodel.csv`,
`transitionmodel.csv`), which were created by the author. It does not cover the NBA tracking, event and box score data
(STATS SportVU) or the court images that the code reads, whether they are downloaded through the links in the README or
appear in earlier revisions of this repository (`onballevents_dataset.mat`). No licence is granted for those materials;
they remain subject to the rights and terms of their respective owners.
