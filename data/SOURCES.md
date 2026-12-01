# Data sources

- 3DSRBench, Hugging Face `ccvl/3DSRBench`, revision `5c90e422b68d0484d50a3ff06b3096ea7d288026` (card licence CC BY 4.0; images from MS-COCO under their own terms).
  - `3dsrbench_v1-00000-of-00001.parquet`: 134,906 B, SHA-256 `e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c`.
  - `3dsrbench_v1.csv`: 257,267 B, SHA-256 `bb6028c7c88e8d4c9bbdc9cdb4b989c53f32d230f60d40ad18c95622e12c3039` (raw annotations; not used by the pipeline).
  - `coco_images.zip`: 303,448,788 B (GPU stage only).
- Orientation slice: 1,036 rows in the three orientation categories, of which 511 are `-flip` twins; 525 base items (175 per category).
- `split.csv`: columns `index, category, split`; 525 rows; dev 125 (42 / 42 / 41), test 400 (133 / 133 / 134); SHA-256 `5bb39c574b93474c614e42161e6f44c2dd3236d28ead627c3dcbbb5394a54ac5`. Built as described in `PREREG.md` section 2.

No dataset file other than the id list is stored in this repository.
