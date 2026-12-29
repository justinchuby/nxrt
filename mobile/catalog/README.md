# Playground catalog

The JSON files pin public ONNX Model Zoo artifacts by commit, size and SHA-256.
The apps download weights only on request. Model cards and preprocessing
instructions are available for [MNIST](https://huggingface.co/onnxmodelzoo/mnist-12)
and [MobileNetV2](https://huggingface.co/onnxmodelzoo/mobilenetv2-12).

Both apps bundle the following unmodified files for the MobileNetV2 example.

- [synset.txt](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt)
  from ONNX Models, distributed with [Apache 2.0](ONNX-Models-LICENSE.txt).
  Each line corresponds to one output index. Keep the ordering intact.
- [chelsea.png](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/chelsea.png)
  by Stefan van der Walt, [CC0](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea).
