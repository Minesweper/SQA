#

## Usage

```
python train.py --data_dir data --out_dir submission --eval_train --clip_sim --blip_sim --device cuda
```

```
python test.py --data_dir data --out_dir submission --clip_sim --blip_sim --device cuda
```

Train with GPU, using blip. Extra data and pretrained clip/blip can improve performance. If use in the training pipeline, please also use in the test pipeline.

+ Extra data: with ```--extra_dir etc```, constructed in directory ```data/etc```, like ```data/train```. 

+ Pretrained clip/blip: with ```--clip_ckpt``` and ```--blip_ckpt```, load clip/blip checkpoint, for extraction from image to embedding. With ```--clip_head``` and ```--blip_head```, from ref/dist embedding to score.


## Data directory structure

The project expects the following directory layout under `data/`:

```
data/
  train/
    Ref/
      000001.png
      ...
    Dist/
      000001.png
      ...
    train_scores.txt
  val/
    Ref/
      000001.png
      ...
    Dist/
      000001.png
      ...
  test/
    Ref/
      000001.png
      ...
    Dist/
      000001.png
      ...
  etc/
    ...
```

Notes:
- Image filenames match between `Ref/` and `Dist/` within the same split.
- `train_scores.txt` is tab-separated with header `train final`, followed by `filename score` lines.
