# Third-party models, code and data

The MIT license in `LICENSE` covers the code in this repository. The following is not included in it.

## Models (downloaded on first run, not redistributed here)

| Model | Use | License |
|---|---|---|
| [DINOv2](https://github.com/facebookresearch/dinov2) (`facebook/dinov2-base`) | image descriptors | Apache-2.0, code and weights |
| [DISK](https://github.com/cvlab-epfl/disk) (`depth`) | keypoints | Apache-2.0 |
| [LightGlue](https://github.com/cvg/LightGlue) (`disk`) | keypoint matching | Apache-2.0, code and weights |

DISK and LightGlue are used through [Kornia](https://github.com/kornia/kornia) (Apache-2.0).
SuperPoint, which has a restrictive license, is not used. The web page loads
[Leaflet](https://github.com/Leaflet/Leaflet) (BSD-2-Clause) from a CDN.

## Data: Estonian Land and Spatial Development Board (Maa- ja Ruumiamet)

Orthophotos and addresses are open data of the Board under its
[open data licence](https://geoportaal.maaruum.ee/opendata-licence) (equivalent to CC BY 4.0).
Name the source and the date when you publish results, for example
"Ortofoto: Maa- ja Ruumiamet 2026".

* `web/naited/*.jpg`: crops of the 2020 orthophoto, Maa- ja Ruumiamet.
* `docs/*.jpg`, `docs/*.png`: figures; all aerial imagery in them is the Maa- ja Ruumiamet orthophoto (2020 and 2026).
* `pca/*.npz`: statistics computed with DINOv2 from the 2026 orthophoto, Maa- ja Ruumiamet.

The [map service terms](https://geoportaal.maaamet.ee/est/teenused/wms-wfs-wcs-teenused/maa-ja-ruumiameti-kaarditeenuste-kasutustingimused-p24.html)
(points 12 and 13) allow bulk tile downloads outside working hours and say that addresses whose
requests disturb other users are blocked. `ehita.py` therefore limits the request rate and downloads
only in the evening, at night and at weekends (Estonian time). Please keep it that way.

The base maps in the page come from Maa- ja Ruumiamet, Esri World Imagery and OpenStreetMap, each under
its own terms.
