# StaMo: Unsupervised Learning of Generalizable Robot Motion from Compact State Representation

## Install

```bash
conda create -n stamo python=3.10 -y
conda activate stamo

cd StaMo && pip install -e .
```

## Run

### Renderer

#### 1. Change Format

You should download the required robotic data in advance and extract them into image format. Then use the script we provide to create JSON formatted data.

```bash
python scripts/create_jsons.py
```

#### 2. Start training

If necessary, please modify the configuration file according to your VRAM and other requirements. Then start training.


```bash
bash scripts/train_libero.sh
```

Using TensorBoard to View Training Status

```bash
tensorboard --logdir .
```

#### 3. Validate

You can check the training effect or explore the next step by running the following script.

```bash
python validate_renderer.py
```
