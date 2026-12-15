# Third-Party Notices

BondHopp is released under the MIT licence (`LICENSE`). Portions of this codebase derive from third-party MIT-licensed
projects, whose copyright notices are reproduced below, along with small utility functions adapted from BSD-licensed projects.

## DiffHopp

`diffusion_hopping/` (the model and data backbone, together with dataset, featurization, and evaluation utilities) derives from
[DiffHopp](https://github.com/jostorge/diffusion-hopping).

```
MIT License

Copyright (c) 2022 Jos Torge, Charles Harris, Simon Mathis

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

## TurboHopp

The consistency-model backbone derives from [TurboHopp](https://github.com/orgw/TurboHopp) (Yoo et al., NeurIPS 2024,
arXiv:2410.20660): `consistency/models_consistency.py`, `utils/_util_consistency.py`,
`diffusion_hopping/model/consistency_lightning.py`, `diffusion_hopping/model/consistency_estimator.py`, and the consistency
datamodules under `diffusion_hopping/data/dataset/`. BondHopp extends these modules with its joint atom–bond head, improved
consistency training, and the workflows under `pipelines/`.

```
MIT License

Copyright (c) 2024 Kiwoong Yoo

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

## Adapted functions

- `get_grad_norm` in `consistency/models_consistency.py` and `diffusion_hopping/model/consistency_lightning.py` is adapted from
  `torch.nn.utils.clip_grad_norm_` in PyTorch (BSD-style licence, https://github.com/pytorch/pytorch/blob/main/LICENSE).
- `slugify` in `diffusion_hopping/data/util.py` is adapted from `django.utils.text` in Django (BSD 3-clause licence,
  https://github.com/django/django/blob/main/LICENSE).

## Data, weights, and documents

The released weights (`weights/`, CC BY-SA 4.0), figures and documents (`documents/`, CC BY 4.0), and external datasets carry
their own licences, detailed in [ARCHIVE.md](ARCHIVE.md) and [weights/LICENSES.md](weights/LICENSES.md). PDBbind,
CrossDocked2020, ChEMBL, and the Protein Data Bank are attributed there.
