# Logos

The overview page shows four organiser marks in one row: the three IEEE Tunisia
chapter society marks and the ISSATM Student Branch logo. All four are black
artwork on a transparent background.

| File | Logo | Size |
| --- | --- | --- |
| `sps.png` | IEEE Signal Processing Society — Tunisia Chapter | 1437×1304 |
| `cis.png` | IEEE Computational Intelligence Society — Tunisia Chapter | 1509×789 |
| `grss.png` | IEEE Geoscience and Remote Sensing Society — Tunisia Section Chapter | 1522×1276 |
| `ieee-issatm-sb.png` | IEEE ISSATM Student Branch | 1499×268 |

## How they were prepared

The supplied files were flat black artwork on white. Each one was converted by
mapping darkness to alpha (dark → opaque black, light → transparent) and then
cropped to its content box. This matters because the strip sits on the paper
background: an opaque white PNG would render as a black rectangle under the
monochrome filter, and uncropped margins would make the marks render tiny at a
fixed height.

If you replace one of these files, save it as PNG or SVG with transparency and
trim the surrounding whitespace.

## Sizing

Heights are set per mark in `components/LogoStrip.tsx`, because the aspect
ratios differ a lot: 48 px for the SPS lockup, 40 px for CIS, 56 px for the
squat GRSS badge, 32 px for the long student branch lockup. A single shared
height made the badge and the branch mark look half the size of the wordmarks.
Below roughly 32 px the chapter captions stop being readable.

The strip applies `filter: brightness(0)` to every logo, so coloured artwork
dropped in later still renders black.
